"""Track 2, Design I2: Pure Neural Coverage-Memory Generator (Fault-List-Free / Analog Path).

Identical to Design I1 (``prog_hybrid.py``), EXCEPT the simulator's uncovered-fault
mask is completely removed at inference! Instead, a recurrent per-node memory
``H_k ∈ R^{N x 256}`` on the circuit graph tracks what has been excited and observed:

1. Initialization: ``H_0 = FaultFreeProgramTrunk(G)`` (run once per circuit).
2. At step ``k``: ``ProgramQueryFormer`` + ``ProgramEntryDecoder`` read ``H_{k-1}``
   (plus step counter embedding) and emit ``entry_k = (v0, v1)``.
3. Excitation update (ZERO fault list!): attach ``v0`` and ``v1`` via exact 3-valued
   **Good Machine** propagation (``propagate_3valued`` — directly analogous to analog
   SPICE waveform simulation with no fault list!) as ``[N, 6]`` node features, run
   1 forward+backward ``AttentionSweep`` -> ``U_k [N, 256]``, and update memory via:
   ``H_k = LayerNorm(GRUCell(U_k, H_{k-1}))``.
4. Training-only auxiliary supervision: ``cov_probe(H_k) -> [N, 4]`` predicts
   ``uncovered_after_k`` (`sa0, sa1, t01, t10`) during Stage 1 training, teaching
   ``H_k`` to internalize circuit coverage state, and is **discarded at inference**.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from atpgllm.graph.gate_features import GateAttributeVocab
from atpgllm.graph.gen_dataset import (
    ProgramCircuitSample,
    node_values_from_machine,
    propagate_3valued,
)
from atpgllm.graph.prog_hybrid import (
    FaultFreeProgramTrunk,
    ProgramEntryDecoder,
    ProgramQueryFormer,
    _dict_to_pi_class,
    _pi_class_to_dict,
)
from atpgllm.graph.sweep_encoder import AttentionSweep


class NeuralMemoryProgramGenerator(nn.Module):
    """Design I2: Fault-list-free recurrent neural coverage-memory test-program generator."""

    def __init__(
        self,
        vocab: GateAttributeVocab,
        *,
        node_dim: int = 256,
        heads: int = 4,
        q_hidden: int = 384,
        q_layers: int = 4,
        num_queries: int = 16,
        max_step_emb: int = 64,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.max_step_emb = max_step_emb
        self.trunk = FaultFreeProgramTrunk(vocab, node_dim=node_dim, heads=heads)
        self.fault_model_emb = nn.Embedding(3, node_dim)
        self.cov_proj = nn.Linear(1, node_dim)
        self.step_emb = nn.Embedding(max_step_emb, node_dim)

        # Good-Machine excitation encoder: 6 channels = [t0_0, t0_1, t0_x, t1_0, t1_1, t1_x]
        self.excite_proj = nn.Sequential(
            nn.Linear(6, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
        )
        self.excite_fuse = nn.Sequential(
            nn.Linear(2 * node_dim, node_dim),
            nn.LayerNorm(node_dim),
            nn.GELU(),
        )
        self.excite_fwd = AttentionSweep(node_dim, heads)
        self.excite_bwd = AttentionSweep(node_dim, heads)
        self.excite_out = nn.Sequential(nn.Linear(2 * node_dim, node_dim), nn.LayerNorm(node_dim))

        # Per-node recurrent coverage memory H_k = LayerNorm(GRUCell(U_k, H_{k-1}))
        self.mem_gru = nn.GRUCell(node_dim, node_dim)
        self.mem_norm = nn.LayerNorm(node_dim)
        with torch.no_grad():
            # Bias update gate toward retaining long coverage memory across steps
            self.mem_gru.bias_hh[node_dim : 2 * node_dim].fill_(1.5)

        # Training-only auxiliary coverage probe (discarded at inference!)
        self.cov_probe = nn.Linear(node_dim, 4)

        self.q_former = ProgramQueryFormer(
            d_node=node_dim, hidden_dim=q_hidden, num_queries=num_queries, num_layers=q_layers
        )
        self.decoder = ProgramEntryDecoder(hidden_dim=q_hidden, num_heads=8)

    def excitation_features(
        self,
        sample: ProgramCircuitSample,
        compiled: Optional[Any],
        v0: Mapping[str, Any],
        v1: Optional[Mapping[str, Any]],
        device: torch.device,
    ) -> Tensor:
        """Compute ``[N, 6]`` Good-Machine excitation features (ZERO fault list!)."""
        if compiled is not None:
            gm0 = propagate_3valued(compiled, v0)
            f0 = node_values_from_machine(sample.parsed, gm0)
            if v1 is not None:
                gm1 = propagate_3valued(compiled, v1)
                f1 = node_values_from_machine(sample.parsed, gm1)
            else:
                f1 = f0
            return torch.cat([f0, f1], dim=-1).to(device)
        # Fallback if compiled netlist is omitted: PI one-hot only
        n = int(sample.graph.num_nodes)
        c0 = _dict_to_pi_class(v0, sample.graph.node_names, sample.graph.pi_node_mask, device)
        c1 = _dict_to_pi_class(v1, sample.graph.node_names, sample.graph.pi_node_mask, device) if v1 else c0
        return torch.cat([F.one_hot(c0, 3).float(), F.one_hot(c1, 3).float()], dim=-1)

    def update_memory(
        self,
        h_prev: Tensor,
        edge_index: Tensor,
        edge_vecs: Tensor,
        level: Tensor,
        rlevel: Tensor,
        excite_feats: Tensor,  # [N, 6]
    ) -> Tensor:
        src, dst = edge_index[0], edge_index[1]
        x = self.excite_fuse(torch.cat([h_prev, self.excite_proj(excite_feats)], dim=-1))
        fwd, _ = self.excite_fwd(x, level, src, dst, edge_vecs)
        bwd, _ = self.excite_bwd(fwd, rlevel, dst, src, edge_vecs)
        u_k = self.excite_out(torch.cat([fwd, bwd], dim=-1))
        return self.mem_norm(self.mem_gru(u_k, h_prev))

    def step_logits(
        self,
        h_mem: Tensor,
        step_idx: int,
        *,
        fault_model_id: int = 2,
        target_cov: float = 1.0,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        device = h_mem.device
        s_idx = min(step_idx, self.max_step_emb - 1)
        task_emb = (
            self.fault_model_emb.weight[fault_model_id]
            + self.cov_proj(torch.tensor([target_cov], dtype=h_mem.dtype, device=device))
            + self.step_emb.weight[s_idx]
        )
        seed_vec = (task_emb + h_mem.mean(dim=0)).unsqueeze(0)
        queries, nodes_h = self.q_former(h_mem, seed_vec)
        stop_logit, type_logits, v0_logits, q_ctx = self.decoder.forward_v0(queries, nodes_h)
        return stop_logit, type_logits, v0_logits, q_ctx, nodes_h

    @staticmethod
    def _uncovered_target(num_nodes: int, uncov: Mapping[str, Sequence[int]], device: torch.device) -> Tensor:
        t = torch.zeros((num_nodes, 4), dtype=torch.float32, device=device)
        for col, key in enumerate(("sa0", "sa1", "t01", "t10")):
            idxs = uncov.get(key) or ()
            if idxs:
                t[torch.tensor(list(idxs), dtype=torch.long, device=device), col] = 1.0
        return t

    @staticmethod
    def _class_weights(targets: Tensor, logits: Tensor) -> Tensor:
        n_care = (targets != 2).sum().float()
        n_x = (targets == 2).sum().float()
        cw = (n_x / n_care.clamp(min=1.0)).clamp(min=1.0, max=6.0)
        return logits.new_tensor([cw.item(), cw.item(), 1.0])

    def compute_supervised_loss(
        self,
        sample: ProgramCircuitSample,
        compiled: Optional[Any],
        device: torch.device,
        *,
        max_steps_per_circuit: int = 24,
        probe_weight: float = 0.5,
    ) -> Dict[str, Tensor]:
        """Stage 1 supervised NLL + training-only auxiliary ``cov_probe`` BCE on ``H_k``."""
        graph = sample.graph.to(device)
        n = int(graph.num_nodes)
        pi_indices = torch.nonzero(graph.pi_node_mask.bool(), as_tuple=False).flatten()
        if pi_indices.numel() == 0:
            z = torch.zeros((), device=device, requires_grad=True)
            return {"loss": z, "v0": z, "v1": z, "stop": z, "type": z, "probe": z}

        h_mem, edge_vecs, level, rlevel = self.trunk(graph)
        steps = sample.entries[:max_steps_per_circuit]

        v0_losses, v1_losses, stop_losses, type_losses, probe_losses = [], [], [], [], []
        for idx, st in enumerate(steps):
            entry = st["entry"]
            # Auxiliary probe supervises H_{k-1} to predict uncovered_before_k (training only!)
            uncov_tgt = self._uncovered_target(n, st["uncovered_before"], device)
            probe_losses.append(F.binary_cross_entropy_with_logits(self.cov_probe(h_mem), uncov_tgt))

            stop_logit, type_logits, v0_logits, q_ctx, nodes_h = self.step_logits(h_mem, idx)
            stop_losses.append(F.binary_cross_entropy_with_logits(stop_logit, torch.zeros_like(stop_logit)))
            is_tf = 1 if (entry.get("type") == "tf" and entry.get("v1") is not None) else 0
            type_losses.append(F.cross_entropy(type_logits, torch.tensor([is_tf], dtype=torch.long, device=device)))

            tgt_v0 = _dict_to_pi_class(entry["v0"], graph.node_names, graph.pi_node_mask, device)
            v0_pi_logits = v0_logits[0, pi_indices]
            v0_pi_tgt = tgt_v0[pi_indices]
            v0_losses.append(F.cross_entropy(v0_pi_logits, v0_pi_tgt, weight=self._class_weights(v0_pi_tgt, v0_pi_logits)))

            if is_tf:
                tgt_v1 = _dict_to_pi_class(entry["v1"], graph.node_names, graph.pi_node_mask, device)
                v1_pi_logits = self.decoder.forward_v1(nodes_h, q_ctx, tgt_v0, pi_indices)
                v1_pi_tgt = tgt_v1[pi_indices]
                v1_losses.append(F.cross_entropy(v1_pi_logits, v1_pi_tgt, weight=self._class_weights(v1_pi_tgt, v1_pi_logits)))

        # Update neural coverage memory from Good Machine excitation of teacher entry_k
            cache = getattr(sample, "_excite_cache", None)
            if cache is None:
                cache = {}
                setattr(sample, "_excite_cache", cache)
            if idx not in cache:
                cache[idx] = self.excitation_features(sample, compiled, entry["v0"], entry.get("v1"), torch.device("cpu"))
            excite = cache[idx].to(device)
            h_mem = self.update_memory(h_mem, graph.edge_index, edge_vecs, level, rlevel, excite)

        # Terminal STOP supervision after final entry
        stop_end, _, _, _, _ = self.step_logits(h_mem, len(steps))
        stop_losses.append(F.binary_cross_entropy_with_logits(stop_end, torch.ones_like(stop_end)))
        probe_losses.append(F.binary_cross_entropy_with_logits(self.cov_probe(h_mem), torch.zeros((n, 4), device=device)))

        l_v0 = torch.stack(v0_losses).mean()
        l_v1 = torch.stack(v1_losses).mean() if v1_losses else l_v0 * 0.0
        l_stop = torch.stack(stop_losses).mean()
        l_type = torch.stack(type_losses).mean()
        l_probe = torch.stack(probe_losses).mean()
        total = l_v0 + l_v1 + 0.5 * l_stop + 0.25 * l_type + probe_weight * l_probe
        return {"loss": total, "v0": l_v0, "v1": l_v1, "stop": l_stop, "type": l_type, "probe": l_probe}

    def rollout_episode(
        self,
        sample: ProgramCircuitSample,
        compiled: Optional[Any],
        *,
        max_steps: int = 24,
        temperature: float = 0.0,
        device: torch.device = torch.device("cpu"),
        with_grad: bool = False,
        target_cov: float = 1.0,
    ) -> Tuple[List[Dict[str, Any]], Tensor, Dict[str, Any]]:
        """Generate a full program using ONLY Good-Machine excitation memory (ZERO fault list!)."""
        ctx_mgr = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx_mgr:
            graph = sample.graph.to(device)
            n = int(graph.num_nodes)
            pi_indices = torch.nonzero(graph.pi_node_mask.bool(), as_tuple=False).flatten()
            pi_list = pi_indices.cpu().tolist()

            h_mem, edge_vecs, level, rlevel = self.trunk(graph)
            entries: List[Dict[str, Any]] = []
            log_probs: List[Tensor] = []

            for step_i in range(max_steps):
                stop_logit, type_logits, v0_logits, q_ctx, nodes_h = self.step_logits(
                    h_mem, step_i, target_cov=target_cov
                )
                stop_prob = torch.sigmoid(stop_logit)
                if temperature > 0.0:
                    stop_act = torch.bernoulli(stop_prob).item() if step_i > 0 else 0.0
                else:
                    stop_act = 1.0 if (step_i > 0 and stop_prob.item() >= 0.5) else 0.0
                log_probs.append(
                    -F.binary_cross_entropy_with_logits(
                        stop_logit, torch.tensor([stop_act], dtype=stop_logit.dtype, device=device)
                    )
                )
                if stop_act > 0.5:
                    break

                if temperature > 0.0:
                    t_dist = torch.distributions.Categorical(logits=type_logits / temperature)
                    t_act = t_dist.sample()
                    log_probs.append(t_dist.log_prob(t_act).squeeze(0))
                    is_tf = int(t_act.item())
                else:
                    is_tf = int(type_logits.argmax(dim=-1).item())
                    log_probs.append(F.log_softmax(type_logits, dim=-1)[0, is_tf])

                v0_pi_logits = v0_logits[0, pi_indices]
                if temperature > 0.0:
                    d0 = torch.distributions.Categorical(logits=v0_pi_logits / temperature)
                    act0 = d0.sample()
                    log_probs.append(d0.log_prob(act0).mean())
                else:
                    act0 = v0_pi_logits.argmax(dim=-1)
                    log_probs.append(F.log_softmax(v0_pi_logits, dim=-1).gather(1, act0.unsqueeze(-1)).mean())

                v0_full = torch.full((n,), 2, dtype=torch.long, device=device)
                v0_full[pi_indices] = act0
                v0_dict = _pi_class_to_dict(v0_full, graph.node_names, pi_list, sample.inputs)

                v1_dict = None
                if is_tf:
                    v1_pi_logits = self.decoder.forward_v1(nodes_h, q_ctx, v0_full, pi_indices)
                    if temperature > 0.0:
                        d1 = torch.distributions.Categorical(logits=v1_pi_logits / temperature)
                        act1 = d1.sample()
                        log_probs.append(d1.log_prob(act1).mean())
                    else:
                        act1 = v1_pi_logits.argmax(dim=-1)
                        log_probs.append(F.log_softmax(v1_pi_logits, dim=-1).gather(1, act1.unsqueeze(-1)).mean())
                    v1_full = torch.full((n,), 2, dtype=torch.long, device=device)
                    v1_full[pi_indices] = act1
                    v1_dict = _pi_class_to_dict(v1_full, graph.node_names, pi_list, sample.inputs)

                entries.append({"type": "tf" if is_tf else "sa", "v0": v0_dict, "v1": v1_dict})

                # Good-Machine-only recurrent memory update (NO fault list!)
                excite = self.excitation_features(sample, compiled, v0_dict, v1_dict, device)
                h_mem = self.update_memory(h_mem, graph.edge_index, edge_vecs, level, rlevel, excite)

            total_lp = torch.stack(log_probs).sum() if log_probs else torch.zeros((), device=device)
            return entries, total_lp, {"entries": len(entries)}

    @torch.no_grad()
    def generate_program(
        self,
        sample: ProgramCircuitSample,
        compiled: Optional[Any] = None,
        *,
        max_steps: int = 24,
        device: torch.device = torch.device("cpu"),
    ) -> List[Dict[str, Any]]:
        self.eval()
        entries, _, _ = self.rollout_episode(
            sample, compiled, max_steps=max_steps, temperature=0.0, device=device, with_grad=False
        )
        return entries


def load_neural_mem_checkpoint(
    checkpoint: str, device: torch.device
) -> Tuple[NeuralMemoryProgramGenerator, GateAttributeVocab]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    vocab = GateAttributeVocab.from_dict(payload["vocab"])
    a = payload["args"]
    model = NeuralMemoryProgramGenerator(
        vocab,
        node_dim=a.get("node_dim", 256),
        heads=a.get("sweep_heads", 4),
        q_hidden=a.get("q_hidden", 384),
        q_layers=a.get("q_layers", 4),
        num_queries=a.get("num_queries", 16),
    )
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval(), vocab
