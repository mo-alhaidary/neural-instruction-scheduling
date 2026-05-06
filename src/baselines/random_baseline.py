"""Random legal-ordering baseline.

For each block, generate N random legal topological orderings of the DDG,
score each with llvm-mca, and report mean / best / worst. Provides an upper
bound on what random search can extract from each block's DDG.

Uses Ray to parallelize llvm-mca scoring across CPU cores.
"""

import json
import logging
import os

import numpy as np
import ray
import yaml

from ..pipeline.decode import Instruction
from ..pipeline.ddg import DDG
from ..pipeline.llvm_mca import run_llvm_mca
from ..pipeline.schedule import generate_random_schedules

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _build_ddg(block: dict) -> DDG:
    """Reconstruct a DDG object from the processed block dict."""
    adj = block["ddg"]["adjacency"]
    n = block["ddg"]["num_nodes"]
    ddg = DDG(num_nodes=n)
    for src, dsts in enumerate(adj):
        for dst in dsts:
            ddg.adj.setdefault(src, []).append(dst)
            ddg.in_degree[dst] = ddg.in_degree.get(dst, 0) + 1
    return ddg


def _build_instruction(insn_dict: dict) -> Instruction:
    return Instruction(
        address=0, mnemonic=insn_dict["mnemonic"], op_str=insn_dict["op_str"],
        size=0, regs_read=[], regs_write=[], groups=[], raw_bytes=b"",
    )


@ray.remote
class RandomBaselineScorer:
    """Ray actor that evaluates random schedules for a single block."""

    def __init__(self, llvm_mca_bin: str, mcpu: str):
        self.llvm_mca_bin = llvm_mca_bin
        self.mcpu = mcpu

    def evaluate_block(self, block: dict, num_samples: int) -> dict:
        ddg = _build_ddg(block)
        schedules = generate_random_schedules(ddg, num_samples)

        # rebuild minimal Instruction objects (regs aren't needed for mca scoring)
        instructions = []
        for insn in block["instructions"]:
            instructions.append(_build_instruction(insn))

        cycles = []
        for order in schedules:
            reordered = []
            for i in order:
                reordered.append(instructions[i])
            result = run_llvm_mca(reordered, llvm_mca_bin=self.llvm_mca_bin, mcpu=self.mcpu)
            if result:
                cycles.append(result.total_cycles)

        original = block["original_mca"]["total_cycles"]
        return {
            "hex_code": block["hex_code"],
            "original_cycles": original,
            "num_schedules": len(cycles),
            "mean_cycles": float(np.mean(cycles)) if cycles else original,
            "best_cycles": float(min(cycles)) if cycles else original,
            "worst_cycles": float(max(cycles)) if cycles else original,
        }


def run_random_baseline(
    data: list[dict],
    num_samples: int = 100,
    llvm_mca_bin: str = "/usr/bin/llvm-mca-20",
    mcpu: str = "haswell",
    ray_cpus: int | None = None,
) -> list[dict]:
    """Run random baseline on a list of blocks, parallelized with Ray."""
    ray_kwargs = {}
    if ray_cpus is not None:
        ray_kwargs["num_cpus"] = ray_cpus
    if not ray.is_initialized():
        ray.init(**ray_kwargs)

    actual_cpus = int(ray.cluster_resources().get("CPU", 1))
    num_actors = max(1, actual_cpus)
    log.info("Ray initialized with %d CPUs, creating %d scorer actors", actual_cpus, num_actors)

    scorers = []
    for _ in range(num_actors):
        scorers.append(RandomBaselineScorer.remote(llvm_mca_bin, mcpu))

    # submit all blocks round-robin across actors
    futures = []
    for i, block in enumerate(data):
        scorer = scorers[i % num_actors]
        futures.append(scorer.evaluate_block.remote(block, num_samples))

    # collect with progress logging
    results = []
    for i, future in enumerate(futures):
        result = ray.get(future)
        results.append(result)
        if (i + 1) % 50 == 0:
            log.info("Random baseline: %d/%d blocks done", i + 1, len(data))

    ray.shutdown()

    # summary stats
    originals = []
    bests = []
    for r in results:
        originals.append(r["original_cycles"])
        bests.append(r["best_cycles"])

    improvements = []
    for o, b in zip(originals, bests):
        if o > 0:
            improvements.append((o - b) / o * 100)

    log.info("Random baseline summary (%d blocks, %d samples each):", len(results), num_samples)
    log.info("  Mean original cycles: %.2f", np.mean(originals))
    log.info("  Mean best-of-%d cycles: %.2f", num_samples, np.mean(bests))
    log.info("  Mean improvement (best): %.2f%%", np.mean(improvements))

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--ray-cpus", type=int, default=None)
    parser.add_argument("--output", default="results/random_baseline.json")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    data_path = os.path.join(config["data"]["processed_dir"], "dataset.json")
    from ..train import load_and_split_dataset
    _, val, test = load_and_split_dataset(data_path, seed=config["training"]["seed"])
    data = val if args.split == "val" else test

    results = run_random_baseline(
        data, num_samples=args.num_samples,
        llvm_mca_bin=config["llvm_mca"]["binary"],
        mcpu=config["llvm_mca"]["mcpu"],
        ray_cpus=args.ray_cpus,
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Saved to %s", args.output)


if __name__ == "__main__":
    main()
