"""Evaluation script for the trained pointer network scheduler.

Loads a checkpoint, runs greedy decoding on the test set, and reports
mean cycles, mean/median speedup, and fraction of blocks improved/degraded.
Uses Ray to parallelize the llvm-mca scoring across CPU cores.

Usage:
  uv run python -m src.eval --checkpoint checkpoints/checkpoint_50000.pt
  uv run python -m src.eval --checkpoint ... --non-sensitive   # does-no-harm set
"""

import csv
import json
import logging
import os
import random

import numpy as np
import ray
import torch
import yaml

from ..model.encoder import InstructionEncoder, OpcodeVocab, encode_block
from ..model.pointer_net import PointerNetDecoder
from ..pipeline.decode import Instruction
from ..pipeline.llvm_mca import run_llvm_mca
from ..train import load_and_split_dataset, score_schedule

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load_checkpoint(path: str, config: dict, device: str = "cpu"):
    """Load encoder, decoder, and vocab from a checkpoint file."""
    ckpt = torch.load(path, map_location=device, weights_only=False)

    vocab = OpcodeVocab()
    vocab.load_state_dict(ckpt["vocab"])

    model_cfg = config["model"]
    d_model = model_cfg["d_model"]

    encoder = InstructionEncoder(
        vocab_size=len(vocab),
        d_model=d_model,
        hidden_dim=model_cfg["encoder_hidden"],
    ).to(device)
    encoder.load_state_dict(ckpt["encoder"])

    decoder = PointerNetDecoder(
        d_model=d_model,
        hidden_dim=model_cfg["lstm_hidden"],
        num_layers=model_cfg["num_lstm_layers"],
    ).to(device)
    decoder.load_state_dict(ckpt["decoder"])

    return encoder, decoder, vocab, ckpt["step"]


@ray.remote
class EvalScorer:
    """Ray actor that scores schedules with llvm-mca for evaluation."""

    def __init__(self, llvm_mca_bin: str, mcpu: str):
        self.llvm_mca_bin = llvm_mca_bin
        self.mcpu = mcpu

    def score(self, block: dict, schedule: list[int]) -> float | None:
        return score_schedule(block, schedule, self.llvm_mca_bin, self.mcpu)


def evaluate_test_set(
    encoder, decoder, vocab, data,
    llvm_mca_bin, mcpu, device,
    ray_cpus: int | None = None,
) -> list[dict]:
    """Run greedy decoding on each block, then score with llvm-mca via Ray."""
    encoder.eval()
    decoder.eval()

    # first pass: generate all schedules on the main process (model fwd is fast)
    schedules = []
    with torch.no_grad():
        for i, block in enumerate(data):
            inputs = encode_block(block, vocab, device=device)
            embeds = encoder(
                inputs["opcode_ids"],
                inputs["operand_types"],
                inputs["ddg_features"],
            )
            schedule, _ = decoder(embeds, inputs["adjacency"], greedy=True)
            schedules.append(schedule)
            if (i + 1) % 500 == 0:
                log.info("Generated schedules for %d/%d blocks", i + 1, len(data))

    # second pass: score all schedules in parallel via ray
    ray_kwargs = {}
    if ray_cpus is not None:
        ray_kwargs["num_cpus"] = ray_cpus
    if not ray.is_initialized():
        ray.init(**ray_kwargs)

    actual_cpus = int(ray.cluster_resources().get("CPU", 1))
    num_actors = max(1, actual_cpus)
    log.info("Scoring with %d Ray actors", num_actors)

    scorers = []
    for _ in range(num_actors):
        scorers.append(EvalScorer.remote(llvm_mca_bin, mcpu))

    futures = []
    for i, (block, schedule) in enumerate(zip(data, schedules)):
        scorer = scorers[i % num_actors]
        futures.append(scorer.score.remote(block, schedule))

    all_cycles = []
    for i, future in enumerate(futures):
        cycles = ray.get(future)
        all_cycles.append(cycles)
        if (i + 1) % 100 == 0:
            log.info("Scored %d/%d blocks", i + 1, len(data))

    ray.shutdown()

    # build per-block results
    results = []
    for block, schedule, cycles in zip(data, schedules, all_cycles):
        original = block["original_mca"]["total_cycles"]
        is_sensitive = block.get("is_schedule_sensitive", False)
        results.append({
            "hex_code": block["hex_code"],
            "num_instructions": block["num_instructions"],
            "original_cycles": original,
            # if mca failed at scoring time, treat as no-change so we don't pretend to improve
            "model_cycles": cycles if cycles else original,
            "is_sensitive": is_sensitive,
            "schedule": schedule,
        })

    return results


def print_report(results: list[dict]):
    """Print evaluation report to stdout."""
    # build numpy arrays for both metrics without comprehensions
    orig_list = []
    model_list = []
    for r in results:
        orig_list.append(r["original_cycles"])
        model_list.append(r["model_cycles"])
    originals = np.array(orig_list)
    model_cyc = np.array(model_list)

    improvements = (originals - model_cyc) / originals * 100
    improved = improvements > 0
    degraded = improvements < 0

    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)

    print(f"\n--- All blocks ({len(results)}) ---")
    print(f"  Mean original cycles:  {originals.mean():.2f}")
    print(f"  Mean model cycles:     {model_cyc.mean():.2f}")
    print(f"  Mean improvement:      {improvements.mean():.2f}%")
    print(f"  Median improvement:    {np.median(improvements):.2f}%")
    print(f"  Blocks improved:       {improved.sum()}/{len(results)} ({improved.mean()*100:.1f}%)")
    print(f"  Blocks degraded:       {degraded.sum()}/{len(results)} ({degraded.mean()*100:.1f}%)")

    # sensitive subset
    sensitive = []
    for r in results:
        if r["is_sensitive"]:
            sensitive.append(r)
    if sensitive:
        s_orig_list = []
        s_model_list = []
        for r in sensitive:
            s_orig_list.append(r["original_cycles"])
            s_model_list.append(r["model_cycles"])
        s_orig = np.array(s_orig_list)
        s_model = np.array(s_model_list)
        s_imp = (s_orig - s_model) / s_orig * 100
        s_improved = s_imp > 0

        print(f"\n--- Schedule-sensitive blocks ({len(sensitive)}) ---")
        print(f"  Mean original cycles:  {s_orig.mean():.2f}")
        print(f"  Mean model cycles:     {s_model.mean():.2f}")
        print(f"  Mean improvement:      {s_imp.mean():.2f}%")
        print(f"  Median improvement:    {np.median(s_imp):.2f}%")
        print(f"  Blocks improved:       {s_improved.sum()}/{len(sensitive)} ({s_improved.mean()*100:.1f}%)")

    print("=" * 60)


def save_csv(results: list[dict], path: str):
    """Save per-block results to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "hex_code", "num_instructions", "original_cycles",
            "model_cycles", "improvement_pct", "is_sensitive",
        ])
        writer.writeheader()
        for r in results:
            imp = (r["original_cycles"] - r["model_cycles"]) / r["original_cycles"] * 100
            writer.writerow({
                "hex_code": r["hex_code"],
                "num_instructions": r["num_instructions"],
                "original_cycles": r["original_cycles"],
                "model_cycles": r["model_cycles"],
                "improvement_pct": f"{imp:.2f}",
                "is_sensitive": r["is_sensitive"],
            })
    log.info("Saved per-block CSV to %s", path)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate trained scheduler")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--ray-cpus", type=int, default=None)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument(
        "--non-sensitive", action="store_true",
        help="Evaluate on non-sensitive blocks (the does-no-harm set).",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, decoder, vocab, step = load_checkpoint(args.checkpoint, config, device)
    log.info("Loaded checkpoint from step %d", step)

    data_path = os.path.join(config["data"]["processed_dir"], "dataset.json")
    seed = config["training"]["seed"]

    if args.non_sensitive:
        # build a non-sensitive split with the same 80/10/10 seeded shuffle
        with open(data_path) as f:
            raw = json.load(f)
        non_sens = []
        for b in raw:
            if not b.get("is_schedule_sensitive"):
                non_sens.append(b)
        rng = random.Random(seed)
        rng.shuffle(non_sens)
        n = len(non_sens)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        if args.split == "test":
            data = non_sens[n_train + n_val:]
        else:
            data = non_sens[n_train:n_train + n_val]
        output_csv = args.output_csv or "results/eval_non_sensitive.csv"
        log.info("Evaluating on %d non-sensitive %s blocks", len(data), args.split)
    else:
        _, val, test = load_and_split_dataset(data_path, seed=seed)
        data = val if args.split == "val" else test
        output_csv = args.output_csv or "results/eval_results.csv"
        log.info("Evaluating on %d sensitive %s blocks", len(data), args.split)

    results = evaluate_test_set(
        encoder, decoder, vocab, data,
        config["llvm_mca"]["binary"], config["llvm_mca"]["mcpu"], device,
        ray_cpus=args.ray_cpus,
    )

    print_report(results)
    save_csv(results, output_csv)


if __name__ == "__main__":
    main()
