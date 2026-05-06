"""Decode hex-encoded x86-64 basic blocks from BHive CSV using capstone."""

import csv
from dataclasses import dataclass, field
from pathlib import Path

from capstone import Cs, CS_ARCH_X86, CS_MODE_64, CS_OPT_SYNTAX_INTEL


@dataclass
class Instruction:
    address: int
    mnemonic: str
    op_str: str
    size: int
    regs_read: list[int]
    regs_write: list[int]
    groups: list[int]  # capstone instruction groups (jump, call, ret, ...)
    raw_bytes: bytes

    @property
    def asm(self) -> str:
        if self.op_str:
            return f"{self.mnemonic} {self.op_str}"
        return self.mnemonic


@dataclass
class BasicBlock:
    hex_code: str
    throughput: float  # cycles per iteration; bhive measures per 100 iters
    instructions: list[Instruction] = field(default_factory=list)


def get_disassembler() -> Cs:
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.detail = True
    md.syntax = CS_OPT_SYNTAX_INTEL
    return md


def decode_hex_block(md: Cs, hex_code: str) -> list[Instruction]:
    """Decode a hex string into a list of Instructions with full detail."""
    try:
        raw = bytes.fromhex(hex_code)
    except ValueError:
        return []

    instructions = []
    for insn in md.disasm(raw, 0x0):
        # regs_access() includes explicit operand registers; regs_read/write don't
        reads, writes = insn.regs_access()
        instructions.append(Instruction(
            address=insn.address,
            mnemonic=insn.mnemonic,
            op_str=insn.op_str,
            size=insn.size,
            regs_read=list(reads),
            regs_write=list(writes),
            groups=list(insn.groups),
            raw_bytes=bytes(insn.bytes),
        ))
    return instructions


def load_bhive_csv(csv_path: str | Path) -> list[BasicBlock]:
    """Load BHive CSV and return BasicBlocks (without decoding yet)."""
    blocks = []
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) != 2:
                continue
            hex_code, throughput_str = row
            hex_code = hex_code.strip()
            if not hex_code:
                continue
            try:
                # bhive reports cycles per 100 iters; normalize to per-iter
                throughput = float(throughput_str) / 100.0
            except ValueError:
                continue
            blocks.append(BasicBlock(hex_code=hex_code, throughput=throughput))
    return blocks


def decode_blocks(
    blocks: list[BasicBlock],
    min_insns: int = 5,
    max_insns: int = 30,
) -> list[BasicBlock]:
    """Decode all blocks and filter by instruction count."""
    md = get_disassembler()
    decoded = []
    for block in blocks:
        insns = decode_hex_block(md, block.hex_code)
        if min_insns <= len(insns) <= max_insns:
            block.instructions = insns
            decoded.append(block)
    return decoded
