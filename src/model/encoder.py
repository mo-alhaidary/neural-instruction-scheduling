"""Instruction encoder: produces a fixed-dim embedding per instruction.

Combines:
- Learned opcode embedding (32-dim)
- Three operand-type embeddings (8-dim each; register / immediate / memory / none)
- Four DDG features (depth, #successors, #predecessors, on-critical-path)
- 2-layer MLP projection to d_model (default 128)
"""

import re
from collections import defaultdict

import torch
import torch.nn as nn

# x86-64 GP, SSE/AVX, segment, control/debug, fp, mmx, rip, eflags
_REGISTER_PATTERN = re.compile(
    r'^(r[a-d]x|r[sd]i|r[sb]p|r[89]|r1[0-5]|'
    r'e[a-d]x|e[sd]i|e[sb]p|'
    r'[a-d][xlh]|[sd]il?|[sb]pl?|'
    r'[xy]mm\d+|zmm\d+|'
    r'r\d+[dwb]?|'
    r'[cdefgs]s|'
    r'cr\d+|dr\d+|'
    r'st\(?|mm\d+|'
    r'rip|eflags)$',
    re.IGNORECASE,
)

# operand types
OP_NONE = 0
OP_REG = 1
OP_IMM = 2
OP_MEM = 3
NUM_OP_TYPES = 4


def classify_operand(op_str: str) -> int:
    """Classify a single operand token as register, immediate, or memory."""
    op_str = op_str.strip()
    if not op_str:
        return OP_NONE
    # memory operands have brackets or "ptr" in them
    if "[" in op_str or "ptr" in op_str.lower():
        return OP_MEM
    # immediates start with 0x, -, or a digit
    if op_str.startswith(("0x", "-")) or op_str[0].isdigit():
        return OP_IMM
    if _REGISTER_PATTERN.match(op_str):
        return OP_REG
    # fallback: assume register for unusual mnemonic-specific names
    return OP_REG


def parse_operands(op_str: str, max_operands: int = 3) -> list[int]:
    """Parse operand string into a list of operand type IDs.

    Intel syntax: comma-separated, but commas can appear inside [...] memory operands.
    """
    if not op_str.strip():
        return [OP_NONE] * max_operands

    # split on commas at bracket-depth 0 only
    operands = []
    depth = 0
    current = []
    for ch in op_str:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        elif ch == "," and depth == 0:
            operands.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    operands.append("".join(current).strip())

    types = []
    for op in operands[:max_operands]:
        types.append(classify_operand(op))
    # pad to max_operands
    while len(types) < max_operands:
        types.append(OP_NONE)
    return types

def compute_ddg_features(adjacency: list[list[int]], num_nodes: int) -> torch.Tensor:
    """Compute per-instruction DDG features.

    Returns tensor of shape (num_nodes, 4) with features:
      [0] dependency depth (longest path from any root to this node)
      [1] number of successors
      [2] number of predecessors
      [3] whether on critical path (1.0 or 0.0)
    """
    # build predecessor list
    predecessors = defaultdict(list)
    for src, dsts in enumerate(adjacency):
        for dst in dsts:
            predecessors[dst].append(src)

    # depth via topological bfs (longest path from roots)
    depth = [0] * num_nodes
    in_deg = [0] * num_nodes
    for src, dsts in enumerate(adjacency):
        for dst in dsts:
            in_deg[dst] += 1

    queue = []
    for i in range(num_nodes):
        if in_deg[i] == 0:
            queue.append(i)
    topo_order = []
    while queue:
        node = queue.pop(0)
        topo_order.append(node)
        for succ in adjacency[node]:
            in_deg[succ] -= 1
            depth[succ] = max(depth[succ], depth[node] + 1)
            if in_deg[succ] == 0:
                queue.append(succ)

    # depth-from-sink in reverse topo order (for critical-path test)
    depth_from_sink = [0] * num_nodes
    for node in reversed(topo_order):
        for succ in adjacency[node]:
            depth_from_sink[node] = max(depth_from_sink[node], depth_from_sink[succ] + 1)

    critical_path_len = max(depth_from_sink) if depth_from_sink else 0

    # build feature tensor
    features = torch.zeros(num_nodes, 4)
    for i in range(num_nodes):
        features[i, 0] = depth[i]
        features[i, 1] = len(adjacency[i])
        features[i, 2] = len(predecessors.get(i, []))
        # on critical path iff depth_from_root + depth_from_sink == longest path
        if critical_path_len > 0:
            features[i, 3] = 1.0 if (depth[i] + depth_from_sink[i] == critical_path_len) else 0.0
        else:
            # single node or empty graph: trivially on the critical path
            features[i, 3] = 1.0

    return features

class OpcodeVocab:
    """Maps opcode mnemonics to integer IDs."""

    def __init__(self):
        self.op2id: dict[str, int] = {"<unk>": 0, "<pad>": 1}
        self.id2op: dict[int, str] = {0: "<unk>", 1: "<pad>"}

    def add(self, opcode: str) -> int:
        if opcode not in self.op2id:
            idx = len(self.op2id)
            self.op2id[opcode] = idx
            self.id2op[idx] = opcode
        return self.op2id[opcode]

    def encode(self, opcode: str) -> int:
        # unseen opcodes map to <unk>
        return self.op2id.get(opcode, 0)

    def __len__(self) -> int:
        return len(self.op2id)

    @classmethod
    def from_dataset(cls, dataset: list[dict]) -> "OpcodeVocab":
        """Build vocabulary from processed dataset."""
        vocab = cls()
        for block in dataset:
            for insn in block["instructions"]:
                vocab.add(insn["mnemonic"])
        return vocab

    def state_dict(self) -> dict:
        return {"op2id": self.op2id}

    def load_state_dict(self, state: dict):
        self.op2id = state["op2id"]
        # rebuild reverse lookup explicitly
        self.id2op = {}
        for k, v in self.op2id.items():
            self.id2op[v] = k

class InstructionEncoder(nn.Module):
    """Encodes a block of instructions into per-instruction embeddings.

    Input: tensors prepared by encode_block()
    Output: tensor of shape (num_instructions, d_model)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        opcode_embed_dim: int = 32,
        operand_embed_dim: int = 8,
        max_operands: int = 3,
        ddg_feature_dim: int = 4,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_operands = max_operands

        # learned embeddings
        self.opcode_embed = nn.Embedding(vocab_size, opcode_embed_dim, padding_idx=1)
        self.operand_embed = nn.Embedding(NUM_OP_TYPES, operand_embed_dim)

        # input dim into the projection mlp
        mlp_input_dim = opcode_embed_dim + max_operands * operand_embed_dim + ddg_feature_dim

        # 2-layer mlp projection to d_model
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(
        self,
        opcode_ids: torch.Tensor,     # (num_insns,)
        operand_types: torch.Tensor,   # (num_insns, max_operands)
        ddg_features: torch.Tensor,    # (num_insns, 4)
    ) -> torch.Tensor:
        """Returns (num_insns, d_model) instruction embeddings."""
        # (num_insns, opcode_embed_dim)
        opcode_emb = self.opcode_embed(opcode_ids)

        # (num_insns, max_operands, operand_embed_dim) -> (num_insns, max_operands * operand_embed_dim)
        operand_emb = self.operand_embed(operand_types).view(
            operand_types.size(0), -1
        )

        # concat all features then project
        combined = torch.cat([opcode_emb, operand_emb, ddg_features], dim=-1)
        return self.mlp(combined)


def encode_block(block: dict, vocab: OpcodeVocab, device: str = "cpu") -> dict:
    """Prepare encoder inputs from a processed block dict.

    Returns a dict with tensors ready for InstructionEncoder.forward().
    """
    instructions = block["instructions"]
    n = len(instructions)
    adjacency = block["ddg"]["adjacency"]

    # opcode ids
    opcode_id_list = []
    for insn in instructions:
        opcode_id_list.append(vocab.encode(insn["mnemonic"]))
    opcode_ids = torch.tensor(opcode_id_list, dtype=torch.long, device=device)

    # operand-type ids (one row of length max_operands per instruction)
    operand_type_rows = []
    for insn in instructions:
        operand_type_rows.append(parse_operands(insn["op_str"]))
    operand_types = torch.tensor(operand_type_rows, dtype=torch.long, device=device)

    ddg_features = compute_ddg_features(adjacency, n).to(device)

    return {
        "opcode_ids": opcode_ids,
        "operand_types": operand_types,
        "ddg_features": ddg_features,
        "adjacency": adjacency,
        "num_instructions": n,
    }
