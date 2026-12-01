"""Seeded, resumable reading of a local split across all of its circuits.

The parquet shards of a dataset split are written circuit by circuit, so
reading them in file order trains on one circuit after another.
:class:`ShardPermutation` instead visits every row of the split in a seeded
random order (one permutation per pass over the split), reading a block of
positions at a time and only the shards that block touches.

:class:`RollingPromptBuffer` turns that order into the map-style dataset
GRPOTrainer needs. It holds ``chunk_size`` prompts at a time and loads the
next chunk when training reaches it. A ledger records where each chunk starts
in the permutation and a digest of its rows, so an interrupted run rebuilds
the exact chunk it stopped in and continues from there. An optional
``keep_probability`` thins the order row by row (for example, to sample harder
faults more often) with a draw that is also fixed by seed, pass and position.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np

LEDGER_NAME = "grpo_stream_ledger.json"
# The v4 ``difficulty`` labels, from p = chance that one uniform random vector
# detects the fault: easy p >= 1/4, medium >= 1/16, hard >= 1/256, very_hard > 0,
# random_never_detects when no random vector detected it.
DIFFICULTY_LEVELS = ("easy", "medium", "hard", "very_hard", "random_never_detects")


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def parse_difficulty_weights(spec: str) -> dict:
    """``"easy=1,medium=2,..."`` -> ``{level: weight}``, one positive weight per v4 level."""
    weights = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        level, _, value = item.partition("=")
        level = level.strip()
        if level not in DIFFICULTY_LEVELS or level in weights:
            raise ValueError(f"Unknown or repeated difficulty level {level!r} in {spec!r}")
        weights[level] = float(value)
        if not weights[level] > 0:
            raise ValueError(f"Difficulty weight for {level} must be positive: {value!r}")
    missing = [level for level in DIFFICULTY_LEVELS if level not in weights]
    if missing:
        raise ValueError(f"Difficulty weights need every level; missing {', '.join(missing)}")
    return weights


def difficulty_keep_probability(weights: dict) -> Callable[[dict], float]:
    """Keep probability per row: its level's weight over the largest weight."""
    top = max(weights.values())

    def keep(row):
        level = row.get("difficulty")
        if level not in weights:
            raise ValueError(f"Row difficulty {level!r} has no sampling weight")
        return weights[level] / top

    return keep


def read_rows(path, offsets) -> list[dict]:
    """Rows at ``offsets`` of one parquet shard, in the order given.

    Reads only the row groups that hold them, and picks each row by a
    zero-copy slice: ``Table.take`` concatenates a column's chunks, which
    overflows 32-bit string offsets past 2 GB (v5 sequential shards repeat
    the netlist in every row, up to 6 GB in one row group).
    """
    import pyarrow.parquet as pq
    offsets = np.asarray(offsets, dtype=np.int64)
    pf = pq.ParquetFile(path)
    sizes = [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    group = np.searchsorted(starts, offsets, side="right") - 1
    out: list = [None] * len(offsets)
    for g in np.unique(group):
        where = np.flatnonzero(group == g)
        table = pf.read_row_group(int(g))
        for i in where.tolist():
            out[i] = table.slice(int(offsets[i] - starts[g]), 1).to_pylist()[0]
        del table
    return out


class ShardPermutation:
    """Every row of ``<directory>/<split>/*.parquet``, in a seeded order per pass.

    Row counts come from ``split_manifest.json`` when it lists the shards, so
    no shard is opened to build the order; otherwise from parquet metadata.

    When the shards hold more than one ``circuit_kind`` (v5), each pass is the
    seeded permutation with the kinds merged by even spacing
    (:func:`atpgllm.training.kinds.even_spacing_order`): every window of
    consecutive rows holds both kinds in their split proportions, and each
    kind keeps its random order. One-kind splits (v4) keep the plain permutation.
    """

    def __init__(self, directory, split: str = "train", seed: int = 0, block_size: int = 20000,
                 stratify_kinds: bool = True):
        import pyarrow.parquet as pq

        self.directory = Path(directory)
        self.split = split
        self.seed = int(seed)
        self.block_size = int(block_size)
        manifest_path = self.directory / "split_manifest.json"
        shards, listed = [], {}
        if manifest_path.is_file():
            listed = json.loads(manifest_path.read_text()).get("shards", {})
            shards = sorted((name, int(info["rows"])) for name, info in listed.items()
                            if name.startswith(split + "/"))
        if not shards:
            shards = [(str(path.relative_to(self.directory)), pq.ParquetFile(path).metadata.num_rows)
                      for path in sorted((self.directory / split).glob("*.parquet"))]
        if not shards:
            raise ValueError(f"No parquet shards for split {split!r} under {self.directory}")
        self.paths = [self.directory / name for name, _ in shards]
        counts = np.array([rows for _, rows in shards], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(counts)])
        self.total = int(self.starts[-1])
        self._order = (None, None)
        self._uniform = (None, None)
        self.kind_names, self.row_kinds = (), None
        if stratify_kinds:
            from .kinds import shard_kinds
            # The manifest's kind per shard when it lists one for every shard (v5 since
            # patch shard-kinds); otherwise parquet footers, which take minutes over NFS.
            names = [name for name, _ in shards]
            kinds = ([listed[n]["kind"] for n in names] if names and all("kind" in listed.get(n, {}) for n in names)
                     else shard_kinds(self.paths))
            if kinds and len(set(kinds)) > 1:
                self.kind_names = tuple(sorted(set(kinds)))
                code = {k: i for i, k in enumerate(self.kind_names)}
                self.row_kinds = np.repeat(np.array([code[k] for k in kinds], dtype=np.int8), counts)

    def order(self, pass_index: int) -> np.ndarray:
        if self._order[0] != pass_index:
            rng = np.random.default_rng([self.seed, int(pass_index)])
            order = rng.permutation(self.total)
            if self.row_kinds is not None:
                from .kinds import even_spacing_order
                order = order[even_spacing_order(self.row_kinds[order])]
            self._order = (pass_index, order)
        return self._order[1]

    def uniform(self, pass_index: int) -> np.ndarray:
        """One U[0, 1) draw per permutation position of a pass, independent of the order."""
        if self._uniform[0] != pass_index:
            rng = np.random.default_rng([self.seed, int(pass_index), 0x5EED])
            self._uniform = (pass_index, rng.random(self.total))
        return self._uniform[1]

    def rows(self, pass_index: int, start: int, stop: int) -> Iterator[tuple[int, dict]]:
        """``(position, row)`` for permutation positions ``start <= p < stop`` of one pass."""
        import pyarrow.parquet as pq

        order = self.order(pass_index)
        for block_start in range(start, min(stop, self.total), self.block_size):
            block_stop = min(block_start + self.block_size, stop, self.total)
            ids = order[block_start:block_stop]
            shard = np.searchsorted(self.starts, ids, side="right") - 1
            local = ids - self.starts[shard]
            rows: dict[int, dict] = {}
            for s in np.unique(shard):
                mask = shard == s
                for gid, row in zip(ids[mask].tolist(), read_rows(self.paths[s], local[mask])):
                    rows[gid] = row
            for offset, gid in enumerate(ids.tolist()):
                yield block_start + offset, rows[gid]

    def stream(self, pass_index: int = 0) -> Iterator[dict]:
        """Rows forever: pass ``pass_index`` from its start, then the next pass."""
        while True:
            for _, row in self.rows(pass_index, 0, self.total):
                yield row
            pass_index += 1


def streaming_split(directory, split: str = "train", seed: int = 0):
    """The split as a HuggingFace ``IterableDataset`` in :class:`ShardPermutation` order.

    The order is a pure function of the shards and ``seed``, so counting
    consumed rows (``AUTO_SKIP_FROM_RESUME``) resumes at the same place.
    """
    from datasets import IterableDataset

    def generate(directory, split, seed):
        yield from ShardPermutation(directory, split, seed).stream()

    return IterableDataset.from_generator(
        generate, gen_kwargs={"directory": str(directory), "split": split, "seed": seed})


class RollingPromptBuffer:
    """A map-style GRPO dataset that holds one chunk of prompts at a time.

    Index ``i`` lies in chunk ``i // chunk_size``. GRPOTrainer reads indices in
    order (``shuffle_dataset=False``), so chunk ``k + 1`` is built from the
    permutation, continuing where chunk ``k`` ended, when training first
    reaches it, and the previous chunk is kept for indices that straddle the
    boundary. ``prepare`` turns a block of raw rows into training rows (format,
    filters, holdout), returning ``None`` for each row it drops; prompts
    repeated within a chunk are dropped too. Each chunk is reordered for netlist diversity.
    With ``keep_probability``, the row at a position is read only when that
    position's draw (:meth:`ShardPermutation.uniform`) is below the row's keep
    probability, so relative sampling weights hold and the chunk stays a pure
    function of its start.

    The ledger (``<output_dir>/grpo_stream_ledger.json``, also copied into
    every checkpoint) records each chunk's start and end positions and the
    digest of its rows. On resume the chunk the run stopped in is rebuilt from
    its recorded start; a different digest means the data or the filters
    changed, and the run stops instead of training on other rows.
    """

    def __init__(self, source: ShardPermutation, prepare: Callable[[list], list], *,
                 chunk_size: int, length: int, ledger_path, settings: dict,
                 reorder: Optional[Callable[[list, int], list]] = None,
                 unique_by: str = "prompt", writer: bool = True, resume_ledger=None,
                 read_block: int = 4096,
                 keep_probability: Optional[Callable[[dict], float]] = None):
        if chunk_size < 1 or length < chunk_size:
            raise ValueError("RollingPromptBuffer needs chunk_size >= 1 and length >= chunk_size")
        self.source = source
        self.prepare = prepare
        self.chunk_size = int(chunk_size)
        self.length = int(length)
        self.ledger_path = Path(ledger_path)
        self.reorder = reorder
        self.unique_by = unique_by
        self.writer = writer
        self.read_block = int(read_block)
        self.keep_probability = keep_probability
        self.settings = dict(settings, chunk_size=self.chunk_size, seed=source.seed,
                             rows_in_split=source.total)
        self.ledger = {"settings": self.settings, "chunks": {}}
        self._cache: OrderedDict[int, list] = OrderedDict()
        for path in (resume_ledger, self.ledger_path):
            if path and Path(path).is_file():
                self._load(Path(path))
                break

    def _load(self, path: Path):
        ledger = json.loads(path.read_text())
        if ledger.get("settings") != self.settings:
            changed = sorted(k for k in set(ledger.get("settings", {})) | set(self.settings)
                             if ledger.get("settings", {}).get(k) != self.settings.get(k))
            raise ValueError(
                f"GRPO stream ledger {path} was written with different data settings "
                f"({', '.join(changed)}). Resuming would train on different prompts than the "
                "checkpoint saw: restore those settings or start a new OUTPUT_DIR.")
        self.ledger = ledger
        print(f"[GRPO buffer] Resuming with {len(ledger['chunks'])} recorded chunk(s) from {path}")

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        chunk, offset = divmod(int(index), self.chunk_size)
        return self.chunk(chunk)[offset]

    def chunk(self, k: int) -> list:
        if k not in self._cache:
            self._cache[k] = self._build(k)
            while len(self._cache) > 2:
                self._cache.popitem(last=False)
        return self._cache[k]

    def _start(self, k: int):
        recorded = self.ledger["chunks"].get(str(k))
        if recorded:
            return tuple(recorded["start"])
        if k == 0:
            return (0, 0)
        previous = self.ledger["chunks"].get(str(k - 1))
        if previous is None:
            self.chunk(k - 1)
            previous = self.ledger["chunks"][str(k - 1)]
        return tuple(previous["end"])

    def _build(self, k: int) -> list:
        pass_index, position = start = self._start(k)
        rows, seen = [], set()
        seen_at_last_pass = None
        while len(rows) < self.chunk_size:
            if position >= self.source.total:
                if pass_index > start[0] and not rows:
                    raise ValueError("A full pass over the split produced no training prompt: "
                                     "every row was filtered out (prompt length, gate filter or holdout)")
                # Rows are unique within a chunk, so a split with fewer distinct prompts than
                # the chunk size would loop over passes forever (gdpo_p2 on juno, 11-24).
                if seen_at_last_pass is not None and len(seen) == seen_at_last_pass:
                    raise ValueError(
                        f"A full pass over the split added no new prompt: it holds only {len(seen)} "
                        f"distinct prompts (unique by {self.unique_by!r}) after filters, fewer than "
                        f"the chunk size {self.chunk_size}. Lower BUFFER_SIZE or use a larger split.")
                seen_at_last_pass = len(seen)
                pass_index, position = pass_index + 1, 0
                print(f"[GRPO buffer] Split exhausted; starting pass {pass_index} in a new order")
            block = list(self.source.rows(pass_index, position, position + self.read_block))
            position = block[-1][0] + 1
            if self.keep_probability is not None:
                draws = self.source.uniform(pass_index)
                block = [(p, row) for p, row in block if draws[p] < self.keep_probability(row)]
            prepared = self.prepare([row for _, row in block])
            if len(prepared) != len(block):
                raise ValueError("prepare must return one entry (or None) per raw row")
            for (p, _), row in zip(block, prepared):
                if row is None:
                    continue
                key = _digest(row.get(self.unique_by))
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
                if len(rows) == self.chunk_size:
                    position = p + 1
                    break
        if self.reorder is not None:
            rows = self.reorder(rows, k)
        entry = {"start": list(start), "end": [pass_index, position], "rows": len(rows),
                 "rows_sha256": _digest([[r.get("prompt"), r.get("fault")] for r in rows]),
                 "circuits": len({str(r.get("circuit_id") or r.get("module_name")) for r in rows})}
        recorded = self.ledger["chunks"].get(str(k))
        if recorded and recorded["rows_sha256"] != entry["rows_sha256"]:
            raise ValueError(
                f"GRPO buffer chunk {k} differs from the one this run trained on "
                f"(recorded {recorded['rows_sha256'][:12]}, rebuilt {entry['rows_sha256'][:12]}). "
                "The dataset, tokenizer, prompt filters or evaluation holdout changed since the "
                "checkpoint; restore them or start a new OUTPUT_DIR.")
        self.ledger["chunks"][str(k)] = entry
        if self.writer:
            self.save()
        print(f"[GRPO buffer] chunk {k}: {len(rows)} prompts from pass {start[0]} positions "
              f"[{start[1]}, {position}) of {self.source.total}, {entry['circuits']} circuits", flush=True)
        return rows

    def save(self, path=None):
        path = Path(path or self.ledger_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f".tmp{os.getpid()}")
        temporary.write_text(json.dumps(self.ledger, indent=1, sort_keys=True))
        temporary.replace(path)


def ledger_checkpoint_callback(buffer: RollingPromptBuffer):
    """Copy the buffer ledger into each checkpoint, so a resume from that
    checkpoint finds the chunk positions even if OUTPUT_DIR moves."""
    from transformers import TrainerCallback

    class LedgerCheckpointCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                if checkpoint.is_dir():
                    buffer.save(checkpoint / LEDGER_NAME)
            return control

    return LedgerCheckpointCallback()
