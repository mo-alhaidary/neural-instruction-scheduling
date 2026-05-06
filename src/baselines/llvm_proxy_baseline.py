"""LLVM GenericScheduler-style list scheduler baseline.

Implements LLVM's MachineScheduler priority ladder
(llvm/lib/CodeGen/MachineScheduler.cpp:3951-4056), using the same Haswell
schedule model LLVM uses internally (obtained via llvm-mca --instruction-info
--resource-pressure, which consults TargetSchedModel).

Priority ladder (first difference wins, top-zone):
  1. Latency — greater critical-path height (latency-weighted) first
  2. ResourceReduce — avoid the block's most-contended port
  3. ResourceDemand — prefer under-utilized ports for load balancing
  4. NodeOrder — original position as tiebreaker

Omitted heuristics: register pressure (requires pre-register-allocation
state we can't recover from already-compiled blocks), cluster/macro-fusion
edges, weak DAG edges. These are dominated by latency + port pressure on
short already-compiled blocks.
"""

import json
import logging
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import ray
import yaml

from ..pipeline.decode import Instruction
from ..pipeline.llvm_mca import run_llvm_mca, instructions_to_asm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


@dataclass
class InsnInfo:
    idx: int
    latency: int = 1
    uops: int = 1
    port_pressure: dict[int, float] = field(default_factory=dict)


def run_instruction_info(
    instructions: list[Instruction],
    llvm_mca_bin: str,
    mcpu: str,
    mtriple: str = "x86_64-unknown-linux-gnu",
) -> str | None:
    """Run llvm-mca with --instruction-info --resource-pressure; return raw stdout."""
    asm_text = instructions_to_asm(instructions)
    cmd = [
        llvm_mca_bin,
        f"-mcpu={mcpu}",
        f"-mtriple={mtriple}",
        "-iterations=1",
        "--instruction-info",
        "--resource-pressure",
    ]
    try:
        result = subprocess.run(
            cmd, input=asm_text, capture_output=True, text=True, timeout=10,
        )
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def parse_instruction_info(output: str, n_insns: int) -> list[InsnInfo] | None:
    """Parse per-instruction latency + per-port pressure from llvm-mca output."""
    lines = output.splitlines()

    # one InsnInfo per instruction, indexed by position
    infos = []
    for i in range(n_insns):
        infos.append(InsnInfo(idx=i))

    info_idx = None
    for i, line in enumerate(lines):
        if line.startswith("[1]") and "[2]" in line and "Instructions:" in line:
            info_idx = i
            break
    if info_idx is None:
        return None

    for k in range(n_insns):
        row = info_idx + 1 + k
        if row >= len(lines):
            return None
        parts = lines[row].strip().split()
        if len(parts) < 3:
            return None
        try:
            infos[k].uops = int(parts[0])
            infos[k].latency = int(parts[1])
        except ValueError:
            return None

    rp_idx = None
    for i, line in enumerate(lines):
        if line.startswith("[0]") and "[1]" in line and "Instructions:" in line:
            rp_idx = i
            break
    if rp_idx is None:
        return None

    # the first non-port token is "Instructions:" so we stop there
    header_tokens = lines[rp_idx].strip().split()
    port_cols = []
    for tok in header_tokens:
        m = re.match(r"\[(\d+)\]$", tok)
        if m:
            port_cols.append(int(m.group(1)))
        else:
            break
    n_ports = len(port_cols)

    for k in range(n_insns):
        row = rp_idx + 1 + k
        if row >= len(lines):
            return None
        parts = lines[row].strip().split()
        if len(parts) < n_ports:
            return None
        for p_idx in range(n_ports):
            tok = parts[p_idx]
            if tok == "-":
                continue
            try:
                pressure = float(tok)
            except ValueError:
                continue
            if pressure > 0:
                infos[k].port_pressure[port_cols[p_idx]] = pressure

    return infos


def compute_critical_height(
    adjacency: list[list[int]], n: int, latencies: list[int],
) -> list[int]:
    """Latency-weighted height: longest chain of successor latencies from each node."""
    in_deg = [0] * n
    for src, dsts in enumerate(adjacency):
        for dst in dsts:
            in_deg[dst] += 1

    queue = []
    for i in range(n):
        if in_deg[i] == 0:
            queue.append(i)
    topo = []
    while queue:
        u = queue.pop(0)
        topo.append(u)
        for v in adjacency[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)

    height = [0] * n
    for u in reversed(topo):
        for v in adjacency[u]:
            height[u] = max(height[u], height[v] + latencies[v])
    return height


def llvm_proxy_schedule(
    adjacency: list[list[int]], n: int, infos: list[InsnInfo],
) -> list[int]:
    """Top-down list scheduler mimicking LLVM's GenericScheduler priority ladder."""
    latencies = []
    for info in infos:
        latencies.append(info.latency)
    height = compute_critical_height(adjacency, n, latencies)

    # block-wide critical port: which resource accumulates the most demand?
    port_total = defaultdict(float)
    for info in infos:
        for p, pressure in info.port_pressure.items():
            port_total[p] += pressure
    crit_port = max(port_total, key=lambda p: port_total[p]) if port_total else None

    in_deg = [0] * n
    for src, dsts in enumerate(adjacency):
        for dst in dsts:
            in_deg[dst] += 1
    remaining = list(in_deg)

    ready = []
    for i in range(n):
        if in_deg[i] == 0:
            ready.append(i)

    scheduled: list[int] = []
    resource_use: dict[int, float] = defaultdict(float)

    def better(tc: int, cand: int) -> bool:
        # 1. Latency — higher height wins
        if height[tc] != height[cand]:
            return height[tc] > height[cand]
        # 2. ResourceReduce — prefer the candidate that does NOT use the critical port
        if crit_port is not None:
            tc_uses = crit_port in infos[tc].port_pressure
            cd_uses = crit_port in infos[cand].port_pressure
            if tc_uses != cd_uses:
                return not tc_uses
        # 3. ResourceDemand — prefer candidate using under-utilized ports
        if resource_use:
            mean_use = sum(resource_use.values()) / len(resource_use)
            tc_demand = 0
            for p in infos[tc].port_pressure:
                if resource_use[p] < mean_use:
                    tc_demand += 1
            cd_demand = 0
            for p in infos[cand].port_pressure:
                if resource_use[p] < mean_use:
                    cd_demand += 1
            if tc_demand != cd_demand:
                return tc_demand > cd_demand
        # 4. NodeOrder — earlier original position wins
        return tc < cand

    while ready:
        cand = ready[0]
        for tc in ready[1:]:
            if better(tc, cand):
                cand = tc
        scheduled.append(cand)
        ready.remove(cand)
        for p, pressure in infos[cand].port_pressure.items():
            resource_use[p] += pressure
        for s in adjacency[cand]:
            remaining[s] -= 1
            if remaining[s] == 0:
                ready.append(s)

    return scheduled


def _build_instruction(insn_dict: dict) -> Instruction:
    return Instruction(
        address=0, mnemonic=insn_dict["mnemonic"], op_str=insn_dict["op_str"],
        size=0, regs_read=[], regs_write=[], groups=[], raw_bytes=b"",
    )


@ray.remote
class LLVMProxyScorer:
    """Ray actor: run instruction-info once, schedule, then score with llvm-mca."""

    def __init__(self, llvm_mca_bin: str, mcpu: str):
        self.llvm_mca_bin = llvm_mca_bin
        self.mcpu = mcpu

    def score_block(self, block: dict) -> dict:
        adj = block["ddg"]["adjacency"]
        n = block["ddg"]["num_nodes"]

        instructions = []
        for insn in block["instructions"]:
            instructions.append(_build_instruction(insn))
        original_cycles = block["original_mca"]["total_cycles"]

        # per-instruction latency + port pressure are intrinsic — ordering doesn't matter
        info_output = run_instruction_info(instructions, self.llvm_mca_bin, self.mcpu)
        if info_output is None:
            return {
                "hex_code": block["hex_code"],
                "original_cycles": original_cycles,
                "llvm_proxy_cycles": original_cycles,
                "schedule": list(range(n)),
                "parse_failed": True,
            }

        infos = parse_instruction_info(info_output, n)
        if infos is None:
            return {
                "hex_code": block["hex_code"],
                "original_cycles": original_cycles,
                "llvm_proxy_cycles": original_cycles,
                "schedule": list(range(n)),
                "parse_failed": True,
            }

        sched = llvm_proxy_schedule(adj, n, infos)
        reordered = []
        for j in sched:
            reordered.append(instructions[j])
        result = run_llvm_mca(reordered, llvm_mca_bin=self.llvm_mca_bin, mcpu=self.mcpu)
        cycles = result.total_cycles if result else original_cycles

        return {
            "hex_code": block["hex_code"],
            "original_cycles": original_cycles,
            "llvm_proxy_cycles": cycles,
            "schedule": sched,
            "parse_failed": False,
        }


def run_llvm_proxy_baseline(
    data: list[dict],
    llvm_mca_bin: str = "/usr/bin/llvm-mca-20",
    mcpu: str = "haswell",
    ray_cpus: int | None = None,
) -> list[dict]:
    ray_kwargs = {}
    if ray_cpus is not None:
        ray_kwargs["num_cpus"] = ray_cpus
    if not ray.is_initialized():
        ray.init(**ray_kwargs)

    actual_cpus = int(ray.cluster_resources().get("CPU", 1))
    num_actors = max(1, actual_cpus)
    log.info("Ray initialized with %d CPUs, %d scorer actors", actual_cpus, num_actors)

    scorers = []
    for _ in range(num_actors):
        scorers.append(LLVMProxyScorer.remote(llvm_mca_bin, mcpu))

    futures = []
    for i, block in enumerate(data):
        scorer = scorers[i % num_actors]
        futures.append(scorer.score_block.remote(block))

    results = []
    for i, fut in enumerate(futures):
        results.append(ray.get(fut))
        if (i + 1) % 200 == 0:
            log.info("LLVM-proxy baseline: %d/%d blocks done", i + 1, len(data))

    ray.shutdown()

    # summary stats
    originals = []
    proxy_cyc = []
    parse_failures = 0
    for r in results:
        originals.append(r["original_cycles"])
        proxy_cyc.append(r["llvm_proxy_cycles"])
        if r.get("parse_failed"):
            parse_failures += 1

    improvements = []
    for o, p in zip(originals, proxy_cyc):
        if o > 0:
            improvements.append((o - p) / o * 100)

    n_improved = 0
    n_degraded = 0
    for x in improvements:
        if x > 0:
            n_improved += 1
        elif x < 0:
            n_degraded += 1

    log.info("LLVM-proxy baseline summary (%d blocks, %d parse failures):",
             len(results), parse_failures)
    log.info("  Mean original cycles: %.2f", np.mean(originals))
    log.info("  Mean proxy cycles:    %.2f", np.mean(proxy_cyc))
    log.info("  Mean improvement:     %.2f%%", np.mean(improvements))
    log.info("  Blocks improved:      %d/%d (%.1f%%)",
             n_improved, len(improvements),
             n_improved / len(improvements) * 100)
    log.info("  Blocks degraded:      %d (%.1f%%)",
             n_degraded,
             n_degraded / len(improvements) * 100)

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--ray-cpus", type=int, default=None)
    parser.add_argument("--output", default="results/llvm_proxy_baseline.json")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    data_path = os.path.join(config["data"]["processed_dir"], "dataset.json")
    from ..train import load_and_split_dataset
    _, val, test = load_and_split_dataset(data_path, seed=config["training"]["seed"])
    data = val if args.split == "val" else test

    results = run_llvm_proxy_baseline(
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
