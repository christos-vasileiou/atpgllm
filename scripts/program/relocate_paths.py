#!/usr/bin/env python3
"""Point a copied run folder or dataset at its new host.

Rewrites absolute path prefixes inside small JSON files and repoints symlinks,
skipping merged bf16 exports. Standard library only, so it runs on a login node.

    python3 relocate_paths.py <dir> [<dir> ...] --map OLD=NEW [--map OLD=NEW ...] [--dry_run]

Longer prefixes are applied first.
"""
import argparse
import os
from pathlib import Path

MAX_BYTES = 5_000_000


def relocate(text, pairs):
    for old, new in pairs:
        text = text.replace(old, new)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dirs', nargs='+')
    parser.add_argument('--map', action='append', required=True)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    pairs = sorted((tuple(m.split('=', 1)) for m in args.map), key=lambda p: -len(p[0]))
    files = links = 0
    for root in args.dirs:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.endswith('_merged_bf16')]
            for name in dirnames + filenames:
                path = Path(dirpath) / name
                if path.is_symlink():
                    target = os.readlink(path)
                    moved = relocate(target, pairs)
                    if moved != target:
                        links += 1
                        print(f'link {path}: {target} -> {moved}')
                        if not args.dry_run:
                            path.unlink()
                            path.symlink_to(moved)
                elif name.endswith('.json') and path.is_file() and path.stat().st_size < MAX_BYTES:
                    text = path.read_text()
                    moved = relocate(text, pairs)
                    if moved != text:
                        files += 1
                        print(f'json {path}')
                        if not args.dry_run:
                            path.write_text(moved)
    print(f'{files} json files and {links} links rewritten' + (' (dry run)' if args.dry_run else ''))


if __name__ == '__main__':
    main()
