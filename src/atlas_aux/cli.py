from __future__ import annotations

import argparse

from .config import load_config
from .data import make_synthetic
from .evaluate import compare
from .schema import describe_h5
from .train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(prog="atlas-aux")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("path")
    synthetic = commands.add_parser("make-synthetic")
    synthetic.add_argument("path")
    synthetic.add_argument("--n-jets", type=int, default=3000)
    train = commands.add_parser("train")
    train.add_argument("config")
    train.add_argument("--auxiliary", action="store_true")
    train.add_argument("--output", required=True)
    evaluate = commands.add_parser("compare")
    evaluate.add_argument("baseline")
    evaluate.add_argument("auxiliary")
    evaluate.add_argument("--output-dir", default="outputs/comparison")
    args = parser.parse_args()
    if args.command == "inspect":
        print(describe_h5(args.path))
    elif args.command == "make-synthetic":
        make_synthetic(args.path, args.n_jets)
    elif args.command == "train":
        run_training(load_config(args.config), args.auxiliary, args.output)
    else:
        print(compare(args.baseline, args.auxiliary, args.output_dir))

