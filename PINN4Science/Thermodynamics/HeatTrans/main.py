import argparse
import os

import numpy as np
import tensorflow as tf

from src.config import Paths, build_train_settings, build_quick_settings
from src.data_utils import load_data
from src.runner import run_all_cases


tf1 = tf.compat.v1
tf1.disable_eager_execution()


def build_parser():
    parser = argparse.ArgumentParser(description="HeatTrans PINN runner")
    parser.add_argument("--mode", choices=["train", "quick"], default="quick")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--result_dir", type=str, default="result")
    parser.add_argument("--model_dir", type=str, default="model")
    parser.add_argument("--run_full_matrix", action="store_true")
    parser.add_argument("--adam_iters", type=int, default=None)
    parser.add_argument("--no_lbfgs", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    settings = build_train_settings() if args.mode == "train" else build_quick_settings()

    if args.data_path:
        settings.data_path = args.data_path
    if args.run_full_matrix:
        settings.run_full_matrix = True
    if args.adam_iters is not None:
        settings.adam_iters = args.adam_iters
    if args.no_lbfgs:
        settings.use_lbfgs = False

    paths = Paths(model_dir=args.model_dir, result_dir=args.result_dir)
    os.makedirs(paths.model_dir, exist_ok=True)
    os.makedirs(paths.result_dir, exist_ok=True)

    print("=" * 60)
    print(f"mode: {args.mode}")
    print(f"data_path: {settings.data_path}")
    print(f"run_full_matrix: {settings.run_full_matrix}")
    print(f"adam_iters: {settings.adam_iters}")
    print(f"use_lbfgs: {settings.use_lbfgs}")
    print(f"result_dir: {paths.result_dir}")
    print(f"model_dir: {paths.model_dir}")
    print("=" * 60)

    raw_data = load_data(settings.data_path)
    results = run_all_cases(raw_data, settings, paths)

    np.save(os.path.join(paths.result_dir, f"{args.mode}_summary.npy"), np.array(results, dtype=object))
    print(f"Completed {len(results)} case(s).")


if __name__ == "__main__":
    main()
