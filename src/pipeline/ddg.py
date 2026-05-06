"""Build data dependency graphs (DDGs) for basic blocks.

Tracks four dependency types:
- RAW (Read After Write): true data dependency
- WAR (Write After Read): anti-dependency
- WAW (Write After Write): output dependency
- MEM: conservative memory ordering, all stores ordered w.r.t. each other,
  and all loads ordered after preceding stores (loads can reorder with each other)
"""

from dataclasses import dataclass, field
from enum import Enum, auto

from capstone import x86_const

from .decode import BasicBlock, Instruction


class DepType(Enum):
    RAW = auto()  # read after write (true dependency)
    WAR = auto()  # write after read (anti-dependency)
    WAW = auto()  # write after write (output dependency)
    MEM = auto()  # memory ordering constraint


@dataclass
class Edge:
    src: int  # instruction index (must come before)
    dst: int  # instruction index (must come after)
    dep_type: DepType
    register: str = ""  # register name causing dependency (empty for MEM)


@dataclass
class DDG:
    num_nodes: int
    edges: list[Edge] = field(default_factory=list)
    adj: dict[int, list[int]] = field(default_factory=dict)  # src -> [dst]
    in_degree: dict[int, int] = field(default_factory=dict)

    def add_edge(self, src: int, dst: int, dep_type: DepType, register: str = ""):
        self.edges.append(Edge(src, dst, dep_type, register))
        self.adj.setdefault(src, []).append(dst)
        self.in_degree[dst] = self.in_degree.get(dst, 0) + 1

    def get_roots(self) -> list[int]:
        """Instructions with no incoming dependencies."""
        roots = []
        for i in range(self.num_nodes):
            if self.in_degree.get(i, 0) == 0:
                roots.append(i)
        return roots

    def to_adj_list(self) -> list[list[int]]:
        """Return adjacency list representation."""
        result = []
        for _ in range(self.num_nodes):
            result.append([])
        for src, dsts in self.adj.items():
            result[src] = sorted(set(dsts))
        return result


# capstone id for the x86-64 flags register
_EFLAGS = x86_const.X86_REG_EFLAGS

# memory-accessing mnemonics we treat conservatively as stores
_STORE_MNEMONICS = {"mov", "movq", "movd", "movaps", "movups", "movdqa", "movdqu",
                    "movss", "movsd", "movhps", "movlps", "movhpd", "movlpd",
                    "movnti", "movntps", "movntpd", "movntdq",
                    "push", "stosb", "stosw", "stosd", "stosq",
                    "vmovaps", "vmovups", "vmovdqa", "vmovdqu", "vmovss", "vmovsd"}


def _is_memory_write(insn: Instruction) -> bool:
    """Heuristic: does this instruction write to memory?"""
    # push/stos always write to memory; call writes the return address
    if insn.mnemonic in ("push", "pushq", "pushw", "pushl",
                         "stosb", "stosw", "stosd", "stosq",
                         "call"):
        return True
    # any operand referencing memory makes us conservatively call this a store —
    # capstone doesn't always flag memory destinations as register writes
    if "[" in insn.op_str or "ptr" in insn.op_str.lower():
        return True
    return False


def _is_memory_read(insn: Instruction) -> bool:
    """Heuristic: does this instruction read from memory?"""
    if insn.mnemonic in ("pop", "popq", "popw", "popl",
                         "lodsb", "lodsw", "lodsd", "lodsq",
                         "call", "ret"):
        return True
    if "[" in insn.op_str or "ptr" in insn.op_str.lower():
        return True
    return False


def build_ddg(block: BasicBlock) -> DDG:
    """Build the data dependency graph for a basic block."""
    n = len(block.instructions)
    ddg = DDG(num_nodes=n)

    # last writer / last readers per register, for raw/war/waw edges
    last_writer: dict[int, int] = {}
    last_readers: dict[int, list[int]] = {}

    # last store index, for mem ordering — we don't track addresses
    last_store: int = -1

    for i, insn in enumerate(block.instructions):
        regs_read = set(insn.regs_read)
        regs_write = set(insn.regs_write)

        is_load = _is_memory_read(insn)
        is_store = _is_memory_write(insn)

        # raw: read after a prior write
        for reg in regs_read:
            if reg in last_writer:
                src = last_writer[reg]
                ddg.add_edge(src, i, DepType.RAW, str(reg))

        for reg in regs_write:
            # war: write after prior reads
            for reader in last_readers.get(reg, []):
                if reader < i:
                    ddg.add_edge(reader, i, DepType.WAR, str(reg))
            # waw: write after prior write
            if reg in last_writer:
                src = last_writer[reg]
                ddg.add_edge(src, i, DepType.WAW, str(reg))

        # conservative memory ordering: stores serialize, loads serialize after stores
        if is_store and last_store >= 0:
            ddg.add_edge(last_store, i, DepType.MEM)
        if is_load and last_store >= 0:
            ddg.add_edge(last_store, i, DepType.MEM)

        # update tracking state for next iteration
        for reg in regs_read:
            last_readers.setdefault(reg, []).append(i)
        for reg in regs_write:
            last_writer[reg] = i
            last_readers[reg] = []  # readers cleared since we just overwrote
        if is_store:
            last_store = i

    return ddg
