#!/usr/bin/env python3
"""Overlay average-regret curves in one figure.

    ./compare_regrets.py [-o regrets/comparison.png] regrets/average_*.csv
"""
import argparse
import glob

from simrwmfw.plotting import compare_regrets

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="*", help="average regret CSVs (default: regrets/average_*.csv)")
    parser.add_argument("-o", "--output", default="regrets/comparison.png")
    parser.add_argument("--title", default="Regret comparison")
    args = parser.parse_args()
    paths = sorted(p for pattern in (args.csv or ["regrets/average_*.csv"]) for p in glob.glob(pattern))
    if not paths:
        parser.error("no regret CSV found")
    compare_regrets(paths, args.output, args.title)
    print(f"Saved {args.output} ({len(paths)} curves)")
