from unified.training.mpe_adapter import MPEAdapter
from unified.training.overcooked_adapter import OvercookedAdapter
from unified.training.hanabi_adapter import HanabiAdapter
from unified.training.algorithms import (
    MPEIPPOTrainer,
    MPESRPOTrainer,
    OvercookedIPPOTrainer,
    OvercookedSRPOTrainer,
)
from unified.runner.hanabi_runner import main as hanabi_main


def run(env_name, algo, steps, risk=0.1, entropy=0.01, lr=6e-4, extra_args=None):
    if env_name == "hanabi":
        # keep Hanabi logic intact; unified args translated internally
        args = [
            "--algo",
            algo,
            "--steps",
            str(steps),
            "--risk",
            str(risk),
        ]
        if extra_args:
            args += list(extra_args)
        hanabi_main(args)
        return

    if env_name == "tag":
        env = MPEAdapter()
        trainer = MPEIPPOTrainer(env, lr=lr, entropy_coef=entropy) if algo == "ippo" else MPESRPOTrainer(env, lr=lr, entropy_coef=entropy, risk=risk)
        trainer.train(steps)
        env.close()
        return

    if env_name == "overcooked":
        env = OvercookedAdapter()
        trainer = OvercookedIPPOTrainer(env, lr=lr, entropy_coef=entropy) if algo == "ippo" else OvercookedSRPOTrainer(env, lr=lr, entropy_coef=entropy, risk=risk)
        trainer.train(steps)
        env.close()
        return

    raise ValueError(f"Unknown env: {env_name}")
