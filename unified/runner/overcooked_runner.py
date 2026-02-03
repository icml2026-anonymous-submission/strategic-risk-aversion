from unified.training.entrypoint import run


def train_ippo_overcooked(steps=50_000, entropy_coef=0.01, lr=6e-4):
    run("overcooked", "ippo", steps, entropy=entropy_coef, lr=lr)


def train_srpo_overcooked(total_steps=50_000, risk=0.2, bnd_rationality=0.1, lr=6e-4):
    run("overcooked", "srpo", total_steps, risk=risk, entropy=bnd_rationality, lr=lr)
