#!/usr/bin/env python3
"""Check the recorded value of Phi(10^19) against the published reference.

Usage:  python verify.py [records/2026-11-27_phi-1e19.result.txt]
Only Python 3 standard library is needed.
"""
import os
import sys

REF = "30396355092701331435065976498046398788"  # arXiv:2506.07386, Brown 2025
ANCHORS = {
    "10^6":  "303963552392",
    "10^10": "30396355092886216366",
    "10^13": "30396355092702898919527444",
    "10^18": "303963550927013314319686824781290348",
}

def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        here, "records", "2026-11-27_phi-1e19.result.txt")
    with open(path) as f:
        got = f.read().strip()
    print(f"file      : {path}")
    print(f"computed  : {got}")
    print(f"reference : {REF}")
    ok = got == REF
    print(f"match     : {ok}  ({len(got)} digits)")
    for name, val in ANCHORS.items():
        print(f"anchor Phi({name}) = {val}")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
