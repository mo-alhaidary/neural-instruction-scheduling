"""Per-block processing logic shared by every preprocessing backend.

Takes a decoded BasicBlock plus config params, builds the DDG, scores it with
llvm-mca, tests random legal schedules, and returns a serializable dict.
"""

from .decode import BasicBlock, Instruction
from .ddg import build_ddg
from .llvm_mca import run_llvm_mca
from .schedule import generate_random_schedules, reorder_instructions


class SkipReason:
    FILTERED = "filtered"       # instruction count outside [min, max]
    MCA_FAILED = "mca_failed"   # llvm-mca returned an error


def process_single_block(
    block: BasicBlock,
    llvm_mca_bin: str,
    mcpu: str,
    num_schedules: int,
    sensitivity_threshold: float,
) -> dict | str:
    """Process one decoded BasicBlock and return a serializable result dict.

    Returns a SkipReason string if the block should be skipped.
    """
    ddg = build_ddg(block)

    # score the original ordering first; if mca fails here we drop the block
    original_mca = run_llvm_mca(
        block.instructions,
        llvm_mca_bin=llvm_mca_bin,
        mcpu=mcpu,
    )
    if original_mca is None:
        return SkipReason.MCA_FAILED

    # generate random legal orderings and score each
    schedules = generate_random_schedules(ddg, num_schedules)
    cycle_counts = []
    for order in schedules:
        reordered = reorder_instructions(block.instructions, order)
        mca = run_llvm_mca(reordered, llvm_mca_bin=llvm_mca_bin, mcpu=mcpu)
        if mca:
            cycle_counts.append(mca.total_cycles)

    schedule_stats = None
    is_sensitive = False

    if cycle_counts:
        gap = max(cycle_counts) - min(cycle_counts)
        schedule_stats = {
            "num_schedules_tested": len(cycle_counts),
            "min_cycles": min(cycle_counts),
            "max_cycles": max(cycle_counts),
            "mean_cycles": sum(cycle_counts) / len(cycle_counts),
            "cycle_gap": gap,
            "original_cycles": original_mca.total_cycles,
            "original_rthroughput": original_mca.block_rthroughput,
        }
        is_sensitive = gap >= sensitivity_threshold

    # build the serialized instruction list
    insn_list = []
    for i, insn in enumerate(block.instructions):
        insn_list.append({
            "index": i,
            "mnemonic": insn.mnemonic,
            "op_str": insn.op_str,
            "asm": insn.asm,
            "regs_read": insn.regs_read,
            "regs_write": insn.regs_write,
        })

    # build the serialized edge list
    edge_list = []
    for e in ddg.edges:
        edge_list.append({
            "src": e.src,
            "dst": e.dst,
            "type": e.dep_type.name,
            "register": e.register,
        })

    return {
        "hex_code": block.hex_code,
        "bhive_throughput": block.throughput,
        "num_instructions": len(block.instructions),
        "instructions": insn_list,
        "ddg": {
            "num_nodes": ddg.num_nodes,
            "edges": edge_list,
            "adjacency": ddg.to_adj_list(),
        },
        "original_mca": {
            "total_cycles": original_mca.total_cycles,
            "block_rthroughput": original_mca.block_rthroughput,
        },
        "schedule_sensitivity": schedule_stats,
        "is_schedule_sensitive": is_sensitive,
    }


def process_single_block_from_hex(
    hex_code: str,
    throughput: float,
    llvm_mca_bin: str,
    mcpu: str,
    num_schedules: int,
    sensitivity_threshold: float,
    min_insns: int = 5,
    max_insns: int = 30,
) -> dict | None:
    """Process a raw hex block end-to-end (decode + DDG + score).

    Used when decoding happens in the worker itself rather than upstream.
    Returns None if block is filtered or llvm-mca fails.
    """
    from .decode import get_disassembler, decode_hex_block

    md = get_disassembler()
    insns = decode_hex_block(md, hex_code)
    if not (min_insns <= len(insns) <= max_insns):
        return SkipReason.FILTERED

    block = BasicBlock(hex_code=hex_code, throughput=throughput, instructions=insns)
    return process_single_block(
        block, llvm_mca_bin, mcpu, num_schedules, sensitivity_threshold,
    )
