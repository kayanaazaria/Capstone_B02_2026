#!/usr/bin/env python3
"""
compare_outputs.py — dev check that two pipeline output folders hold the
same training arrays.

Compares <dir>/shared_filtered/filtered_windows.npz X, y and trial_id with
np.array_equal. Exits 1 on any mismatch.

Usage:
    python preprocessing/similarity/compare_outputs.py <out_dir_a> <out_dir_b> [--strict-keys] [--manifest]

    --strict-keys  also require identical npz key sets
    --manifest     also compare manifest.json (ignoring git_commit and
                   git_dirty_at_run_time)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ARRAY_KEYS = ("X", "y", "trial_id")
MANIFEST_IGNORE = ("git_commit", "git_dirty_at_run_time")


def compare(dir_a, dir_b, strict_keys=False, manifest=False):
    """Print a per-check report and return True when everything matches."""
    dir_a, dir_b = Path(dir_a), Path(dir_b)
    ok = True

    npz_a = dir_a / "shared_filtered" / "filtered_windows.npz"
    npz_b = dir_b / "shared_filtered" / "filtered_windows.npz"
    with np.load(npz_a) as a, np.load(npz_b) as b:
        keys_a, keys_b = set(a.files), set(b.files)
        for key in ARRAY_KEYS:
            if key not in keys_a or key not in keys_b:
                print(f"[ERROR] {key}: missing (a has {key in keys_a}, b has {key in keys_b})")
                ok = False
                continue
            va, vb = a[key], b[key]
            eq = bool(np.array_equal(va, vb))
            print(f"[INFO] {key}: array_equal={eq}  a{va.shape} {va.dtype}  b{vb.shape} {vb.dtype}")
            ok = ok and eq
        if strict_keys:
            eq = keys_a == keys_b
            print(f"[INFO] npz keys equal={eq}  a={sorted(keys_a)}  b={sorted(keys_b)}")
            ok = ok and eq

    if manifest:
        with open(dir_a / "manifest.json", "r", encoding="utf-8") as f:
            man_a = json.load(f)
        with open(dir_b / "manifest.json", "r", encoding="utf-8") as f:
            man_b = json.load(f)
        for m in (man_a, man_b):
            for key in MANIFEST_IGNORE:
                m.pop(key, None)
        eq = man_a == man_b
        print(f"[INFO] manifest equal (ignoring {', '.join(MANIFEST_IGNORE)})={eq}")
        if not eq:
            for key in sorted(set(man_a) | set(man_b)):
                if man_a.get(key, "<missing>") != man_b.get(key, "<missing>"):
                    print(f"    differs: {key}")
        ok = ok and eq

    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("out_dir_a")
    ap.add_argument("out_dir_b")
    ap.add_argument("--strict-keys", action="store_true",
                    help="also require identical npz key sets")
    ap.add_argument("--manifest", action="store_true",
                    help="also compare manifest.json (ignoring git fields)")
    args = ap.parse_args()

    ok = compare(args.out_dir_a, args.out_dir_b,
                 strict_keys=args.strict_keys, manifest=args.manifest)
    print("[OK] outputs match" if ok else "[ERROR] outputs differ")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
