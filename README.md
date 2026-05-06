# Neural Instruction Scheduling

Learning to reorder x86-64 assembly instructions inside a basic block to
minimize pipeline stalls. A pointer-network policy is trained with REINFORCE,
using LLVM's `llvm-mca` machine-code analyzer as the cost signal. CS 4774
course project, Spring 2026.

---

## Setup

**Python.** The project uses [`uv`](https://docs.astral.sh/uv/) with Python
3.11+. From the project root:

```bash
uv sync   # install dependencies into .venv
```

**llvm-mca.** Install LLVM 20+ and point `llvm_mca.binary` in
`configs/default.yaml` at the binary:

```bash
# debian/ubuntu
sudo apt install llvm-20
```

**Dataset.** Download the BHive Haswell CSV and (optional) category labels:

```bash
mkdir -p data/raw/bhive
curl -L -o data/raw/bhive/hsw.csv \
    https://raw.githubusercontent.com/ithemal/bhive/master/benchmark/throughput/hsw.csv
curl -L -o data/raw/bhive/categories.csv \
    https://raw.githubusercontent.com/ithemal/bhive/master/benchmark/categories.csv
```

`hsw.csv` is the Haswell throughput corpus used for training and evaluation;
`categories.csv` provides BHive's LDA-derived category labels for
per-category breakdowns at eval time.

---

## Repo layout

```
project/
├── configs/default.yaml            # all hyperparameters
├── src/
│   ├── pipeline/                   # decode, DDG, llvm-mca, schedule, preprocess
│   │   ├── decode.py               # hex -> capstone -> Instruction objects
│   │   ├── ddg.py                  # RAW/WAR/WAW + conservative MEM edges
│   │   ├── llvm_mca.py             # llvm-mca wrapper (Total Cycles, iterations=1)
│   │   ├── schedule.py             # random legal topological orderings
│   │   ├── worker.py               # per-block processing shared across backends
│   │   ├── preprocess.py           # entry point (Ray default, --backend local)
│   │   └── preprocess_ray.py       # Ray Data backend
│   ├── model/
│   │   ├── encoder.py              # opcode + operand + DDG features -> 128d
│   │   ├── pointer_net.py          # LSTM pointer decoder w/ DDG legality mask
│   │   └── baseline.py             # value baseline for REINFORCE variance reduction
│   ├── baselines/
│   │   ├── greedy_baseline.py      # critical-path-depth list scheduler
│   │   ├── llvm_proxy_baseline.py  # GenericScheduler priority ladder reimplementation
│   │   └── random_baseline.py      # best-of-N random legal orderings (search ceiling)
│   ├── eval/evaluate.py            # greedy decode + Ray-parallel scoring
│   ├── train.py                    # local sequential training (debugging)
│   └── train_ray.py                # Ray-parallel training (default)
└── scripts/
    ├── preprocess.sh               # ./scripts/preprocess.sh [--ray-cpus N]
    └── train.sh                    # ./scripts/train.sh [--ray-cpus N] [--max-steps N]
```

---

## Reproducing

Point `llvm_mca.binary` in `configs/default.yaml` at the right
binary. Python is managed via `uv`.

```bash
# 1. preprocess BHive (decode -> DDG -> mca -> sensitivity flag)
./scripts/preprocess.sh                        # Ray, all CPUs
./scripts/preprocess.sh --max-blocks 500       # quick smoke test

# 2. train the pointer network (REINFORCE)
./scripts/train.sh --ray-cpus 12 --max-steps 50000
./scripts/train.sh --backend local --max-steps 100   # debugging

# 3. evaluate the trained model
uv run python -m src.eval --checkpoint checkpoints/checkpoint_50000.pt --ray-cpus 12
uv run python -m src.eval --checkpoint checkpoints/checkpoint_50000.pt --non-sensitive --ray-cpus 12

# 4. baselines
uv run python -m src.baselines.greedy_baseline      --config configs/default.yaml --ray-cpus 12
uv run python -m src.baselines.llvm_proxy_baseline  --config configs/default.yaml --ray-cpus 12
uv run python -m src.baselines.random_baseline      --config configs/default.yaml --num-samples 100 --ray-cpus 12
```

W&B logging is enabled by default (project `neural-instruction-scheduling`).

---

## Quick Architecture Overview

**Encoder.** Per instruction: a learned opcode embedding, three operand-type
embeddings (register / immediate / memory / none), and four DDG scalars
(depth, #successors, #predecessors, critical-path flag). A 2-layer MLP
projects the concatenation to a fixed `d_model`.

**Decoder.** Single-layer LSTM. At each step a learned start token (or the
embedding of the last-placed instruction) is fed through the LSTM,
pointer-attention scores are computed as `v^T tanh(W1 h + W2 e_i)`, the
ready-set mask sets non-ready instructions to `-inf` so the softmax can't
pick them, and we sample (training) or argmax (eval).

**Reward and update.** Single terminal reward
`r = (c_orig - c_reordered) / c_orig` per block. REINFORCE with a learned
value baseline; total loss is `policy + 0.5 * baseline_mse`.
