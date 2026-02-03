from unified.training.entrypoint import run


def train_ippo_tag(steps=2_000_000, entropy_coef=0.01, lr=6e-4):
    run("tag", "ippo", steps, entropy=entropy_coef, lr=lr)


def train_srpo_tag(steps=2_000_000, risk_factor=0.1, entropy_coef=0.05, lr=6e-4):
    run("tag", "srpo", steps, risk=risk_factor, entropy=entropy_coef, lr=lr)
