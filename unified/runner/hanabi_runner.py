import sys

def _translate_args(argv):
    if argv is None:
        argv = []
    if "--algorithm_name" in argv or "--env_name" in argv:
        return argv

    import argparse

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--algo", choices=["ippo", "srpo"], default="ippo")
    parser.add_argument("--hanabi_name", default="Hanabi-Very-Small")
    parser.add_argument("--num_agents", type=int, default=2)
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--risk", type=float, default=0.2)
    args, rest = parser.parse_known_args(argv)

    algo_name = "risk_averse_ippo" if args.algo == "srpo" else "ippo"
    translated = [
        "--algorithm_name",
        algo_name,
        "--env_name",
        "Hanabi",
        "--hanabi_name",
        args.hanabi_name,
        "--num_agents",
        str(args.num_agents),
        "--num_env_steps",
        str(args.steps),
        "--seed",
        str(args.seed),
    ]
    if algo_name == "risk_averse_ippo":
        translated += ["--risk_kl_coef", str(args.risk)]

    return translated + rest


def main(argv=None):
    from unified.runner.hanabi.train.train_hanabi_forward import main as core_main

    core_main(_translate_args(argv))


if __name__ == "__main__":
    main(sys.argv[1:])
