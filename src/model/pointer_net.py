"""Pointer Network decoder for instruction scheduling.

Autoregressive LSTM decoder with pointer attention that builds a schedule
one instruction at a time, using a DDG legality mask so non-ready
instructions cannot be selected.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointerNetDecoder(nn.Module):
    """Builds a schedule by sequentially selecting instructions via pointer attention.

    At each step:
    1. LSTM takes the embedding of the last-placed instruction as input
    2. Compute attention scores over all instructions
    3. Mask out instructions not in the ready set (DDG predecessors not yet placed)
    4. Sample (training) or argmax (eval) from the resulting distribution
    """

    def __init__(self, d_model: int = 128, hidden_dim: int = 256, num_layers: int = 1):
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim

        # learned start token, fed to lstm at step 0
        self.start_token = nn.Parameter(torch.randn(d_model))

        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=False,
        )

        # pointer attention: score_i = v^T * tanh(W1 * h + W2 * e_i)
        self.W1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W2 = nn.Linear(d_model, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def _compute_attention(
        self,
        lstm_hidden: torch.Tensor,        # (hidden_dim,)
        instruction_embeds: torch.Tensor, # (n, d_model)
        ready_mask: torch.Tensor,         # (n,) bool — True = ready/selectable
    ) -> torch.Tensor:
        """Compute masked pointer attention scores; returns log-probs of shape (n,)."""
        # (1, hidden_dim) + (n, hidden_dim) -> (n, hidden_dim)
        query = self.W1(lstm_hidden).unsqueeze(0)
        keys = self.W2(instruction_embeds)
        scores = self.v(torch.tanh(query + keys)).squeeze(-1)

        # legality mask: non-ready instructions get -inf so softmax kills them
        scores = scores.masked_fill(~ready_mask, float("-inf"))

        return F.log_softmax(scores, dim=-1)

    def forward(
        self,
        instruction_embeds: torch.Tensor,  # (n, d_model)
        adjacency: list[list[int]],        # DDG adjacency list
        greedy: bool = False,
    ) -> tuple[list[int], torch.Tensor]:
        """Produce a complete schedule for one block.

        Returns:
            schedule: list of instruction indices (a permutation of 0..n-1)
            log_prob_sum: scalar tensor, sum of log-probs of chosen actions
        """
        n = instruction_embeds.size(0)
        device = instruction_embeds.device

        # build predecessor counts and predecessor sets from adjacency
        in_degree = [0] * n
        predecessors = []
        for _ in range(n):
            predecessors.append(set())
        for src in range(n):
            for dst in adjacency[src]:
                in_degree[dst] += 1
                predecessors[dst].add(src)

        placed = set()
        schedule = []
        log_probs = []

        # initial lstm state and input
        h, c = None, None
        lstm_input = self.start_token.unsqueeze(0).unsqueeze(0)  # (1, 1, d_model)

        remaining_in_degree = list(in_degree)

        for step in range(n):
            if h is None:
                lstm_out, (h, c) = self.lstm(lstm_input)
            else:
                lstm_out, (h, c) = self.lstm(lstm_input, (h, c))

            # lstm_out: (1, 1, hidden_dim) -> (hidden_dim,)
            hidden = lstm_out.squeeze(0).squeeze(0)

            # ready set: unplaced instructions whose predecessors are all placed
            ready = torch.zeros(n, dtype=torch.bool, device=device)
            for i in range(n):
                if i not in placed and remaining_in_degree[i] == 0:
                    ready[i] = True

            log_prob_dist = self._compute_attention(hidden, instruction_embeds, ready)

            # sample (training) or argmax (greedy eval)
            if greedy:
                chosen = log_prob_dist.argmax().item()
            else:
                probs = log_prob_dist.exp()
                chosen = torch.multinomial(probs, 1).item()

            schedule.append(chosen)
            log_probs.append(log_prob_dist[chosen])
            placed.add(chosen)

            # decrement in-degree for successors of the chosen instruction
            for succ in adjacency[chosen]:
                remaining_in_degree[succ] -= 1

            # next step's lstm input is the chosen instruction's embedding
            lstm_input = instruction_embeds[chosen].unsqueeze(0).unsqueeze(0)

        log_prob_sum = torch.stack(log_probs).sum()
        return schedule, log_prob_sum
