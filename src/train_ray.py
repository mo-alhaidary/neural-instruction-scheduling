"""Ray-accelerated training: parallelizes llvm-mca scoring across CPU cores.

The model forward/backward stays on the main process. Only llvm-mca subprocess
calls (the bottleneck) are dispatched to a persistent pool of Ray actors.

Usage:
  uv run python -m src.train_ray --config configs/default.yaml --ray-cpus 8
"""

import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import ray
import torch
import yaml

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

from .model.encoder import InstructionEncoder, OpcodeVocab, encode_block
from .model.pointer_net import PointerNetDecoder
from .model.baseline import BaselineNetwork
from .train import (
    load_and_split_dataset, score_schedule, save_checkpoint, evaluate,
    _build_instruction_obj,
)
from .pipeline.llvm_mca import run_llvm_mca

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


@ray.remote
class McaScorer:
    """Persistent Ray actor that scores schedules with llvm-mca.

    Stays alive across training steps — no per-step process spawn overhead.
    """

    def __init__(self, llvm_mca_bin: str, mcpu: str):
        self.llvm_mca_bin = llvm_mca_bin
        self.mcpu = mcpu

    def score(self, block: dict, schedule: list[int]) -> float | None:
        return score_schedule(block, schedule, self.llvm_mca_bin, self.mcpu)


def train_with_ray(config: dict, max_steps: int | None = None, num_cpus: int | None = None):
    """Training loop with Ray-parallelized llvm-mca scoring."""
    model_cfg = config["model"]
    train_cfg = config["training"]
    mca_cfg = config["llvm_mca"]
    data_cfg = config["data"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Using device: %s", device)

    seed = train_cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # init ray, excluding bulky paths from the runtime env upload
    ray_kwargs = {
        "runtime_env": {
            "excludes": ["data/", "checkpoints/", ".venv/", "__pycache__/"],
        },
    }
    if num_cpus is not None:
        ray_kwargs["num_cpus"] = num_cpus
    if not ray.is_initialized():
        ray.init(**ray_kwargs)
    actual_cpus = int(ray.cluster_resources().get("CPU", 1))
    log.info("Ray initialized with %d CPUs", actual_cpus)

    # one persistent scorer per available cpu
    num_scorers = max(1, actual_cpus)
    scorers = []
    for _ in range(num_scorers):
        scorers.append(McaScorer.remote(mca_cfg["binary"], mca_cfg["mcpu"]))
    log.info("Created %d persistent McaScorer actors", num_scorers)

    # load data
    dataset_path = os.path.join(data_cfg["processed_dir"], "dataset.json")
    train_data, val_data, test_data = load_and_split_dataset(dataset_path, seed=seed)

    vocab = OpcodeVocab.from_dataset(train_data)
    log.info("Opcode vocabulary: %d unique opcodes", len(vocab))

    d_model = model_cfg["d_model"]
    encoder = InstructionEncoder(
        vocab_size=len(vocab), d_model=d_model,
        hidden_dim=model_cfg["encoder_hidden"],
    ).to(device)
    decoder = PointerNetDecoder(
        d_model=d_model, hidden_dim=model_cfg["lstm_hidden"],
        num_layers=model_cfg["num_lstm_layers"],
    ).to(device)
    baseline_net = BaselineNetwork(
        d_model=d_model, hidden_dim=model_cfg["encoder_hidden"],
    ).to(device)

    all_params = (
        list(encoder.parameters()) +
        list(decoder.parameters()) +
        list(baseline_net.parameters())
    )
    optimizer = torch.optim.Adam(all_params, lr=train_cfg["lr"])

    total_steps = max_steps or train_cfg["max_steps"]
    batch_size = train_cfg["batch_size"]
    grad_clip = train_cfg["grad_clip"]
    val_every = train_cfg["val_every"]
    checkpoint_every = train_cfg["checkpoint_every"]

    checkpoint_dir = Path(data_cfg.get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if HAS_WANDB:
        wandb.init(
            entity="moaalhaidary",
            project="neural-instruction-scheduling",
            config={**config, "max_steps": total_steps, "backend": "ray", "num_cpus": actual_cpus},
        )
        log.info("Weights & Biases logging enabled")

    log.info("Starting training: %d steps, batch_size=%d", total_steps, batch_size)
    rng = random.Random(seed)

    for step in range(1, total_steps + 1):
        t0 = time.time()
        encoder.train()
        decoder.train()
        baseline_net.train()

        # sample a batch with replacement
        batch = []
        for _ in range(batch_size):
            batch.append(rng.choice(train_data))

        # forward pass: encode each block, run baseline, sample schedule
        all_log_probs = []
        all_baselines = []
        schedules = []

        for block in batch:
            inputs = encode_block(block, vocab, device=device)
            embeds = encoder(
                inputs["opcode_ids"], inputs["operand_types"], inputs["ddg_features"],
            )
            baseline_pred = baseline_net(embeds)
            all_baselines.append(baseline_pred)

            schedule, log_prob_sum = decoder(embeds, inputs["adjacency"], greedy=False)
            schedules.append(schedule)
            all_log_probs.append(log_prob_sum)

        # score with ray (parallel), round-robin across actors
        futures = []
        for i, (block, sched) in enumerate(zip(batch, schedules)):
            scorer = scorers[i % num_scorers]
            futures.append(scorer.score.remote(block, sched))
        reordered_cycles = ray.get(futures)

        # compute rewards and per-block losses
        policy_losses = []
        baseline_losses = []
        rewards = []
        improved_count = 0

        for i, (block, cycles) in enumerate(zip(batch, reordered_cycles)):
            if cycles is None:
                # llvm-mca failed on this block, drop it from this gradient step
                continue
            original_cycles = block["original_mca"]["total_cycles"]
            reward = (original_cycles - cycles) / original_cycles
            rewards.append(reward)
            if reward > 0:
                improved_count += 1

            advantage = reward - all_baselines[i].detach()
            policy_losses.append(-all_log_probs[i] * advantage)
            baseline_losses.append((all_baselines[i] - reward) ** 2)

        if not policy_losses:
            log.warning("Step %d: all blocks failed llvm-mca, skipping", step)
            continue

        policy_loss = torch.stack(policy_losses).mean()
        baseline_loss = torch.stack(baseline_losses).mean()
        total_loss = policy_loss + 0.5 * baseline_loss

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
        optimizer.step()

        elapsed = time.time() - t0

        mean_reward = np.mean(rewards)
        pct_improved = improved_count / len(rewards) * 100 if rewards else 0

        if HAS_WANDB:
            wandb.log({
                "train/loss": total_loss.item(),
                "train/policy_loss": policy_loss.item(),
                "train/baseline_loss": baseline_loss.item(),
                "train/reward": mean_reward,
                "train/pct_improved": pct_improved,
                "train/step_time": elapsed,
            }, step=step)

        if step % 50 == 0 or step == 1 or total_steps <= 10:
            log.info(
                "Step %5d | loss=%.4f (pol=%.4f, bl=%.4f) | "
                "reward=%.4f | improved=%.1f%% | %.2fs/step",
                step, total_loss.item(), policy_loss.item(), baseline_loss.item(),
                mean_reward, pct_improved, elapsed,
            )

        if step % val_every == 0:
            val_reward = evaluate(
                encoder, decoder, vocab, val_data,
                mca_cfg["binary"], mca_cfg["mcpu"], device, max_blocks=200,
            )
            log.info("Step %5d | VAL reward=%.4f", step, val_reward)
            if HAS_WANDB:
                wandb.log({"val/reward": val_reward}, step=step)

        if step % checkpoint_every == 0:
            save_checkpoint(
                encoder, decoder, baseline_net, vocab, optimizer,
                step, checkpoint_dir / f"checkpoint_{step}.pt",
            )

    ray.shutdown()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train with Ray-parallel llvm-mca scoring")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--ray-cpus", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    train_with_ray(config, max_steps=args.max_steps, num_cpus=args.ray_cpus)


if __name__ == "__main__":
    main()
