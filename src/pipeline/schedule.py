"""Generate legal topological orderings of a DDG and identify schedule-sensitive blocks."""

import random

from .ddg import DDG


def random_topological_sort(ddg: DDG, rng: random.Random | None = None) -> list[int]:
    """Generate a random legal topological ordering via Kahn's algorithm,
    picking randomly from the ready set at each step."""
    if rng is None:
        rng = random.Random()

    in_deg = dict(ddg.in_degree)
    for i in range(ddg.num_nodes):
        in_deg.setdefault(i, 0)

    ready = []
    for i in range(ddg.num_nodes):
        if in_deg[i] == 0:
            ready.append(i)

    order = []

    while ready:
        # swap-and-pop a random index, O(1) instead of list.remove O(n)
        idx = rng.randint(0, len(ready) - 1)
        node = ready[idx]
        ready[idx] = ready[-1]
        ready.pop()

        order.append(node)

        for succ in ddg.adj.get(node, []):
            in_deg[succ] -= 1
            if in_deg[succ] == 0:
                ready.append(succ)

    if len(order) != ddg.num_nodes:
        # cycle detected, shouldn't happen for valid DDGs
        return list(range(ddg.num_nodes))

    return order


def generate_random_schedules(ddg: DDG, n: int, seed: int = 42) -> list[list[int]]:
    """Generate up to n distinct random legal topological orderings."""
    rng = random.Random(seed)
    schedules = []
    seen = set()
    attempts = 0
    max_attempts = n * 10

    while len(schedules) < n and attempts < max_attempts:
        order = random_topological_sort(ddg, rng)
        key = tuple(order)
        if key not in seen:
            seen.add(key)
            schedules.append(order)
        attempts += 1

    return schedules


def reorder_instructions(block_instructions: list, order: list[int]) -> list:
    """Reorder instructions according to the given index order."""
    reordered = []
    for i in order:
        reordered.append(block_instructions[i])
    return reordered
