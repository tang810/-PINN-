from src.config import parse_args
from src.runner import run_quick, run_train

def main():
    args = parse_args()
    if args.mode == "train":
        run_train(args)
    elif args.mode == "quick":
        run_quick(args)
    else:
        raise ValueError(args.mode)

if __name__ == "__main__":
    main()
