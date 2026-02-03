import argparse

from unified.training.entrypoint import run


def build_parser():
    parser = argparse.ArgumentParser(description="Unified runner for tag/overcooked/hanabi")
    parser.add_argument("--env", choices=["tag", "overcooked", "hanabi"], required=True)
    parser.add_argument("--algo", choices=["ippo", "srpo"], default="ippo")
    parser.add_argument("--steps", type=int, default=2000000)
    parser.add_argument("--risk", type=float, default=0.1)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=6e-4)
    return parser


def main(argv=None):
    parser = build_parser()
    args, rest = parser.parse_known_args(argv)

    run(
        args.env,
        args.algo,
        args.steps,
        risk=args.risk,
        entropy=args.entropy,
        lr=args.lr,
        extra_args=rest,
    )
    return


if __name__ == "__main__":
    main()
