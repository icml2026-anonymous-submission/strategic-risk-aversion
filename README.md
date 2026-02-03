# Strategic Risk Aversion

This repository contains research code for IPPO and SRPO on three canonical multi-agent benchmarks (Simple_tag, Overcooked, Hanabi) and one LLM debate task (verl).

## Quick Start

Entrypoint for canonical benckmarks:

```bash
python -m unified.runner.runner --env {tag|overcooked|hanabi} --algo {ippo|srpo}
```

Entrypoint for the LLM debate task:

- `verl/verl/trainer/main_ippo.py`: entrypoint for the IPPO algorithm.
- `verl/verl/trainer/main_srpo.py`: entrypoint for the SRPO algorithm.

## Structure

- `unified/`: core training code for the three canonical multi-agent benchmarks
- `verl/`: LLM experiment module

## Installation

```bash
pip install -r requirements.txt
```

To install the requirements for verl, please check verl's official document
