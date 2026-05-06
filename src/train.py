"""REINFORCE training loop for the pointer network instruction scheduler.

Sequential local backend, scores schedules with llvm-mca one at a time.
Used for debugging.

Usage:
  uv run python -m src.train --config configs/default.yaml
  uv run python -m src.train --config configs/default.yaml --max-steps 100
"""

import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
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
from .pipeline.llvm_mca import run_llvm_mca
from .pipeline.decode import Instruction

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# --- llvm-mca scoring for training ---

def _build_instruction_obj(insn_dict: dict) -> Instruction:
    """Reconstruct a minimal Instruction object from dataset dict (regs not needed for mca)."""
    return Instruction(
        address=0,
        mnemonic=insn_dict["mnemonic"],
        op_str=insn_dict["op_str"],
        size=0,
        regs_read=insn_dict.get("regs_read", []),
        regs_write=insn_dict.get("regs_write", []),
        groups=[],
        raw_bytes=b"",
    )


def score_schedule(
    block: dict,
    schedule: list[int],
    llvm_mca_bin: str,
    mcpu: str,
) -> float | None:
    """Score a schedule by running llvm-mca on the reordered instructions.

    Returns total_cycles or None if llvm-mca fails.
    """
    instructions = block["instructions"]

    reordered = []
    for i in schedule:
        reordered.append(_build_instruction_obj(instructions[i]))

    result = run_llvm_mca(reordered, llvm_mca_bin=llvm_mca_bin, mcpu=mcpu)
    if result is None:
        return None
    return result.total_cycles


def _score_worker(args):
    """Worker for parallel llvm-mca scoring."""
    block, schedule, llvm_mca_bin, mcpu = args
    return score_schedule(block, schedule, llvm_mca_bin, mcpu)

def load_and_split_dataset(
    data_path: str,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
    sensitive_only: bool = True,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Load processed dataset and split into train/val/test."""
    log.info("Loading dataset from %s", data_path)
    with open(data_path) as f:
        data = json.load(f)

    if sensitive_only:
        # only keep schedule-sensitive blocks for training/eval
        sensitive = []
        for b in data:
            if b.get("is_schedule_sensitive"):
                sensitive.append(b)
        data = sensitive
        log.info("Filtered to %d schedule-sensitive blocks", len(data))

    rng = random.Random(seed)
    rng.shuffle(data)

    n = len(data)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train = data[:n_train]
    val = data[n_train:n_train + n_val]
    test = data[n_train + n_val:]

    log.info("Split: train=%d, val=%d, test=%d", len(train), len(val), len(test))
    return train, val, test

def train(config: dict, max_steps: int | None = None):
    """Main training loop."""
    model_cfg = config["model"]
    train_cfg = config["training"]
    mca_cfg = config["llvm_mca"]
    data_cfg = config["data"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Using device: %s", device)

    # seed everything
    seed = train_cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # load data
    dataset_path = os.path.join(data_cfg["processed_dir"], "dataset.json")
    train_data, val_data, test_data = load_and_split_dataset(
        dataset_path, seed=seed,
    )

    # build opcode vocabulary from training set only (no leakage from val/test)
    vocab = OpcodeVocab.from_dataset(train_data)
    log.info("Opcode vocabulary: %d unique opcodes", len(vocab))

    d_model = model_cfg["d_model"]
    encoder = InstructionEncoder(
        vocab_size=len(vocab),
        d_model=d_model,
        hidden_dim=model_cfg["encoder_hidden"],
    ).to(device)

    decoder = PointerNetDecoder(
        d_model=d_model,
        hidden_dim=model_cfg["lstm_hidden"],
        num_layers=model_cfg["num_lstm_layers"],
    ).to(device)

    baseline_net = BaselineNetwork(
        d_model=d_model,
        hidden_dim=model_cfg["encoder_hidden"],
    ).to(device)

    # one optimizer over all three networks
    all_params = (
        list(encoder.parameters()) +
        list(decoder.parameters()) +
        list(baseline_net.parameters())
    )
    optimizer = torch.optim.Adam(all_params, lr=train_cfg["lr"])

    total_steps = max_steps or train_cfg["max_steps"]
    batch_size = train_cfg["batch_size"]
    grad_clip = train_cfg["grad_clip"]
    entropy_coeff = train_cfg.get("entropy_coeff", 0.01)
    val_every = train_cfg["val_every"]
    checkpoint_every = train_cfg["checkpoint_every"]

    checkpoint_dir = Path(data_cfg.get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    llvm_mca_bin = mca_cfg["binary"]
    mcpu = mca_cfg["mcpu"]

    if HAS_WANDB:
        wandb.init(
            entity="moaalhaidary",
            project="neural-instruction-scheduling",
            config={**config, "max_steps": total_steps, "backend": "local"},
        )
        log.info("Weights & Biases logging enabled")

    log.info("Starting training: %d steps, batch_size=%d", total_steps, batch_size)

    rng = random.Random(seed)

    for step in range(1, total_steps + 1):
        encoder.train()
        decoder.train()
        baseline_net.train()

        # sample a batch of blocks with replacement
        batch = []
        for _ in range(batch_size):
            batch.append(rng.choice(train_data))

        # forward pass: produce schedules
        all_log_probs = []
        all_baselines = []
        all_entropies = []
        schedules = []
        blocks_for_scoring = []

        for block in batch:
            inputs = encode_block(block, vocab, device=device)
            embeds = encoder(
                inputs["opcode_ids"],
                inputs["operand_types"],
                inputs["ddg_features"],
            )

            # baseline reads the same embeds the decoder uses
            baseline_pred = baseline_net(embeds)
            all_baselines.append(baseline_pred)

            # sample a schedule from the policy
            schedule, log_prob_sum = decoder(
                embeds, inputs["adjacency"], greedy=False,
            )

            schedules.append(schedule)
            all_log_probs.append(log_prob_sum)
            blocks_for_scoring.append(block)

        # score each schedule with llvm-mca (sequential — see train_ray.py for parallel)
        reordered_cycles = []
        for block, sched in zip(blocks_for_scoring, schedules):
            reordered_cycles.append(score_schedule(block, sched, llvm_mca_bin, mcpu))

        # compute rewards and per-block losses
        policy_losses = []
        baseline_losses = []
        rewards = []
        improved_count = 0

        for i, (block, cycles) in enumerate(zip(batch, reordered_cycles)):
            if cycles is None:
                # llvm-mca failed on this block, skip from gradient
                continue

            original_cycles = block["original_mca"]["total_cycles"]
            # normalized fractional improvement, keeps gradients comparable across blocks
            reward = (original_cycles - cycles) / original_cycles

            rewards.append(reward)
            if reward > 0:
                improved_count += 1

            # REINFORCE: -log_prob * (reward - baseline). detach so the baseline
            # doesn't backprop through the policy
            advantage = reward - all_baselines[i].detach()
            policy_loss = -all_log_probs[i] * advantage
            policy_losses.append(policy_loss)

            # baseline mse against the realized reward
            baseline_loss = (all_baselines[i] - reward) ** 2
            baseline_losses.append(baseline_loss)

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

        mean_reward = np.mean(rewards)
        pct_improved = improved_count / len(rewards) * 100 if rewards else 0

        if HAS_WANDB:
            wandb.log({
                "train/loss": total_loss.item(),
                "train/policy_loss": policy_loss.item(),
                "train/baseline_loss": baseline_loss.item(),
                "train/reward": mean_reward,
                "train/pct_improved": pct_improved,
            }, step=step)

        if step % 50 == 0 or step == 1 or total_steps <= 10:
            log.info(
                "Step %5d | loss=%.4f (pol=%.4f, bl=%.4f) | "
                "reward=%.4f | improved=%.1f%% | batch=%d",
                step, total_loss.item(), policy_loss.item(), baseline_loss.item(),
                mean_reward, pct_improved, len(rewards),
            )

        # validation
        if step % val_every == 0:
            val_reward = evaluate(
                encoder, decoder, vocab, val_data,
                llvm_mca_bin, mcpu, device, max_blocks=200,
            )
            log.info("Step %5d | VAL reward=%.4f", step, val_reward)
            if HAS_WANDB:
                wandb.log({"val/reward": val_reward}, step=step)

        # checkpoint
        if step % checkpoint_every == 0:
            save_checkpoint(
                encoder, decoder, baseline_net, vocab, optimizer,
                step, checkpoint_dir / f"checkpoint_{step}.pt",
            )


def evaluate(
    encoder, decoder, vocab, data,
    llvm_mca_bin, mcpu, device, max_blocks=None,
) -> float:
    """Greedy-decode evaluation on a dataset split. Returns mean reward."""
    encoder.eval()
    decoder.eval()

    blocks = data[:max_blocks] if max_blocks else data
    rewards = []

    with torch.no_grad():
        for block in blocks:
            inputs = encode_block(block, vocab, device=device)
            embeds = encoder(
                inputs["opcode_ids"],
                inputs["operand_types"],
                inputs["ddg_features"],
            )
            schedule, _ = decoder(embeds, inputs["adjacency"], greedy=True)

            cycles = score_schedule(block, schedule, llvm_mca_bin, mcpu)
            if cycles is not None:
                original = block["original_mca"]["total_cycles"]
                rewards.append((original - cycles) / original)

    return np.mean(rewards) if rewards else 0.0


def save_checkpoint(encoder, decoder, baseline_net, vocab, optimizer, step, path):
    """Save model checkpoint."""
    torch.save({
        "step": step,
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
        "baseline": baseline_net.state_dict(),
        "vocab": vocab.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)
    log.info("Saved checkpoint to %s", path)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train pointer network scheduler")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    train(config, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
