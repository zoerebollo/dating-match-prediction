"""Run the experiments: `python main.py` for all, `python main.py --tests 1 4 10` for some."""
import argparse
import importlib
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", type=int, nargs="+", help="test numbers to run (default: all)")
    parser.add_argument("--data", help="path to 'Speed Dating Data.csv' (default: this folder)")
    args = parser.parse_args()
    if args.data:
        os.environ["DATING_DATA"] = str(Path(args.data).resolve())   # read by src/preprocessing.py

    files = sorted((Path(__file__).parent / "experiments").glob("test_[0-9][0-9]_*.py"))
    available = {int(f.stem.split("_")[1]): f.stem for f in files}
    unknown = set(args.tests or []) - set(available)
    if unknown:
        parser.error(f"no such test: {sorted(unknown)}")
    for number in args.tests or available:
        print(f"\n{'=' * 70}\n{available[number]}\n{'=' * 70}", flush=True)
        start = time.time()
        importlib.import_module(f"experiments.{available[number]}").main()
        print(f"\nFinished in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
