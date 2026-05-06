"""Critical-path-depth greedy list scheduler baseline.

At each step, selects the ready instruction with the greatest critical-path
depth (longest path to any sink in the DDG, with unit-cost edges). This
implements heuristic #1 of LLVM's MachineScheduler priority ladder.

Uses Ray to parallelize llvm-mca scoring across CPU cores.
"""

import json
import logging
import os

import numpy as np
import ray
import yaml

from ..pipeline.decode import Instruction
from ..pipeline.llvm_mca import run_llvm_mca

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def compute_critical_path_depth(adjacency: list[list[int]], n: int) -> list[int]:
    """Compute depth-from-sink for each node (longest path to any leaf)."""
    # build in-degree
    in_deg = [0] * n
    for src, dsts in enumerate(adjacency):
        for dst in dsts:
            in_deg[dst] += 1

    # topological order via kahn
    queue = []
    for i in range(n):
        if in_deg[i] == 0:
            queue.append(i)
    topo_order = []
    while queue:
        node = queue.pop(0)
        topo_order.append(node)
        for succ in adjacency[node]:
            in_deg[succ] -= 1
            if in_deg[succ] == 0:
                queue.append(succ)

    # depth from sink in reverse topo
    depth = [0] * n
    for node in reversed(topo_order):
        for succ in adjacency[node]:
            depth[node] = max(depth[node], depth[succ] + 1)

    return depth


def greedy_schedule(adjacency: list[list[int]], n: int) -> list[int]:
    """Generate a schedule using critical-path-depth greedy heuristic."""
    cp_depth = compute_critical_path_depth(adjacency, n)

    in_deg = [0] * n
    for src, dsts in enumerate(adjacency):
        for dst in dsts:
            in_deg[dst] += 1

    placed = set()
    schedule = []
    remaining_in_deg = list(in_deg)

    for _ in range(n):
        # build the ready set: unplaced instructions with all predecessors placed
        ready = []
        for i in range(n):
            if i not in placed and remaining_in_deg[i] == 0:
                ready.append(i)

        # pick the ready instruction with the highest critical-path depth
        chosen = ready[0]
        for cand in ready[1:]:
            if cp_depth[cand] > cp_depth[chosen]:
                chosen = cand

        schedule.append(chosen)
        placed.add(chosen)

        for succ in adjacency[chosen]:
            remaining_in_deg[succ] -= 1

    return schedule


def _build_instruction(insn_dict: dict) -> Instruction:
    return Instruction(
        address=0, mnemonic=insn_dict["mnemonic"], op_str=insn_dict["op_str"],
        size=0, regs_read=[], regs_write=[], groups=[], raw_bytes=b"",
    )


@ray.remote
class GreedyScorer:
    """Ray actor that scores a greedy schedule with llvm-mca."""

    def __init__(self, llvm_mca_bin: str, mcpu: str):
        self.llvm_mca_bin = llvm_mca_bin
        self.mcpu = mcpu

    def score_block(self, block: dict) -> dict:
        adj = block["ddg"]["adjacency"]
        n = block["ddg"]["num_nodes"]

        instructions = []
        for insn in block["instructions"]:
            instructions.append(_build_instruction(insn))

        sched = greedy_schedule(adj, n)

        reordered = []
        for j in sched:
            reordered.append(instructions[j])
        result = run_llvm_mca(reordered, llvm_mca_bin=self.llvm_mca_bin, mcpu=self.mcpu)

        original = block["original_mca"]["total_cycles"]
        greedy_cycles = result.total_cycles if result else original

        return {
            "hex_code": block["hex_code"],
            "original_cycles": original,
            "greedy_cycles": greedy_cycles,
            "schedule": sched,
        }


def run_greedy_baseline(
    data: list[dict],
    llvm_mca_bin: str = "/usr/bin/llvm-mca-20",
    mcpu: str = "haswell",
    ray_cpus: int | None = None,
) -> list[dict]:
    """Run greedy critical-path baseline on a list of blocks, parallelized with Ray."""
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
        scorers.append(GreedyScorer.remote(llvm_mca_bin, mcpu))

    futures = []
    for i, block in enumerate(data):
        scorer = scorers[i % num_actors]
        futures.append(scorer.score_block.remote(block))

    results = []
    for i, future in enumerate(futures):
        result = ray.get(future)
        results.append(result)
        if (i + 1) % 100 == 0:
            log.info("Greedy baseline: %d/%d blocks done", i + 1, len(data))

    ray.shutdown()

    # summary stats
    originals = []
    greedy_cyc = []
    for r in results:
        originals.append(r["original_cycles"])
        greedy_cyc.append(r["greedy_cycles"])

    improvements = []
    for o, g in zip(originals, greedy_cyc):
        if o > 0:
            improvements.append((o - g) / o * 100)

    n_improved = 0
    for x in improvements:
        if x > 0:
            n_improved += 1

    log.info("Greedy baseline summary (%d blocks):", len(results))
    log.info("  Mean original cycles: %.2f", np.mean(originals))
    log.info("  Mean greedy cycles: %.2f", np.mean(greedy_cyc))
    log.info("  Mean improvement: %.2f%%", np.mean(improvements))
    log.info("  Blocks improved: %d/%d (%.1f%%)",
             n_improved, len(improvements),
             n_improved / len(improvements) * 100)

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--ray-cpus", type=int, default=None)
    parser.add_argument("--output", default="results/greedy_baseline.json")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    data_path = os.path.join(config["data"]["processed_dir"], "dataset.json")
    from ..train import load_and_split_dataset
    _, val, test = load_and_split_dataset(data_path, seed=config["training"]["seed"])
    data = val if args.split == "val" else test

    results = run_greedy_baseline(
        data,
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
