"""Interface to llvm-mca for cycle-count estimation of x86-64 basic blocks."""

import re
import subprocess
from dataclasses import dataclass

from .decode import BasicBlock, Instruction


@dataclass
class McaResult:
    total_cycles: float
    block_rthroughput: float
    uops: int
    raw_output: str


def instructions_to_asm(instructions: list[Instruction], intel_syntax: bool = True) -> str:
    """Convert instruction list to assembly text for llvm-mca.

    Uses Intel syntax to match what capstone produced.
    """
    lines = []
    if intel_syntax:
        lines.append(".intel_syntax noprefix")
    for insn in instructions:
        lines.append(insn.asm)
    return "\n".join(lines)


_TOTAL_CYCLES_RE = re.compile(r"Total Cycles:\s+(\d+)")
_RTHROUGHPUT_RE = re.compile(r"Block RThroughput:\s+([\d.]+)")
_TOTAL_UOPS_RE = re.compile(r"Total uOps:\s+(\d+)")


def run_llvm_mca(
    instructions: list[Instruction],
    llvm_mca_bin: str = "/opt/homebrew/opt/llvm/bin/llvm-mca",
    mcpu: str = "haswell",
    mtriple: str = "x86_64-unknown-linux-gnu",
    iterations: int = 1,
) -> McaResult | None:
    """Run llvm-mca on a list of instructions and parse the result."""
    asm_text = instructions_to_asm(instructions)

    cmd = [
        llvm_mca_bin,
        f"-mcpu={mcpu}",
        f"-mtriple={mtriple}",
        f"-iterations={iterations}",
    ]

    try:
        result = subprocess.run(
            cmd,
            input=asm_text,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return None
    except FileNotFoundError:
        raise RuntimeError(f"llvm-mca not found at {llvm_mca_bin}")

    if result.returncode != 0:
        return None

    output = result.stdout

    m_cycles = _TOTAL_CYCLES_RE.search(output)
    m_rtp = _RTHROUGHPUT_RE.search(output)
    m_uops = _TOTAL_UOPS_RE.search(output)

    if not m_cycles or not m_rtp:
        return None

    return McaResult(
        total_cycles=float(m_cycles.group(1)),
        block_rthroughput=float(m_rtp.group(1)),
        uops=int(m_uops.group(1)) if m_uops else 0,
        raw_output=output,
    )


def score_block(
    block: BasicBlock,
    llvm_mca_bin: str = "/opt/homebrew/opt/llvm/bin/llvm-mca",
    mcpu: str = "haswell",
) -> McaResult | None:
    """Score a basic block's current instruction ordering with llvm-mca."""
    return run_llvm_mca(
        block.instructions,
        llvm_mca_bin=llvm_mca_bin,
        mcpu=mcpu,
    )
