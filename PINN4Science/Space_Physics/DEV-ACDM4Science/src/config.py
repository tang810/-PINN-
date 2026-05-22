import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="DEV-ACDM4Science lightweight runner")
    parser.add_argument("--mode", type=str, default="quick", choices=["quick", "train"])
    parser.add_argument("--data", type=str, default="simul", choices=["simul", "real"])
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/simul_acdm.npz",
        help="Path to dataset for real mode, or synthetic output location for simul mode.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--model_dir", type=str, default="model")
    parser.add_argument("--result_dir", type=str, default="results")
    return parser.parse_args()
