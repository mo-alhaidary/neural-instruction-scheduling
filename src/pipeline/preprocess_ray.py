"""Ray Data backend for parallel block preprocessing.

Uses Ray Data's map_batches with ActorPoolStrategy so a pool of long-lived
actors handles llvm-mca subprocess calls concurrently.
"""

import logging

import ray
from ray.data import ActorPoolStrategy

from .decode import BasicBlock
from .worker import process_single_block

log = logging.getLogger(__name__)


class BlockProcessor:
    """Stateless actor that processes batches of blocks.

    Using an actor (vs a plain function) lets Ray reuse the process and
    avoids re-importing modules on every call.
    """

    def __init__(self, llvm_mca_bin: str, mcpu: str, num_schedules: int,
                 sensitivity_threshold: float):
        self.llvm_mca_bin = llvm_mca_bin
        self.mcpu = mcpu
        self.num_schedules = num_schedules
        self.sensitivity_threshold = sensitivity_threshold

    def __call__(self, batch: dict) -> dict:
        """Process a batch of blocks. Input/output are columnar dicts (Ray Data format)."""
        results = []
        for i in range(len(batch["hex_code"])):
            block = batch["block"][i]
            result = process_single_block(
                block,
                llvm_mca_bin=self.llvm_mca_bin,
                mcpu=self.mcpu,
                num_schedules=self.num_schedules,
                sensitivity_threshold=self.sensitivity_threshold,
            )
            results.append(result)

        # filter out skip reasons (strings), only keep dict results
        valid = []
        for r in results:
            if isinstance(r, dict):
                valid.append(r)
        if not valid:
            return {"result": []}
        return {"result": valid}


def process_with_ray(
    blocks: list[BasicBlock],
    mca_cfg: dict,
    data_cfg: dict,
    num_cpus: int | None = None,
) -> list[dict]:
    """Process decoded blocks in parallel using Ray Data."""
    ray_init_kwargs = {}
    if num_cpus is not None:
        ray_init_kwargs["num_cpus"] = num_cpus

    if not ray.is_initialized():
        ray.init(**ray_init_kwargs)

    actual_cpus = int(ray.cluster_resources().get("CPU", 1))
    log.info("Ray initialized with %d CPUs", actual_cpus)

    # build row-oriented data, the BasicBlock object pickles fine
    rows = []
    for b in blocks:
        rows.append({"hex_code": b.hex_code, "block": b})

    ds = ray.data.from_items(rows)
    log.info("Created Ray Dataset with %d blocks", ds.count())

    # one actor per CPU, each actor runs llvm-mca subprocesses
    pool_size = max(1, actual_cpus)

    ds = ds.map_batches(
        BlockProcessor,
        fn_constructor_kwargs={
            "llvm_mca_bin": mca_cfg["binary"],
            "mcpu": mca_cfg["mcpu"],
            "num_schedules": data_cfg["num_random_schedules"],
            "sensitivity_threshold": data_cfg["sensitivity_threshold"],
        },
        compute=ActorPoolStrategy(size=pool_size),
        batch_size=4,  # small batches since each block takes ~100ms
    )

    # collect results
    results = []
    for row in ds.iter_rows():
        r = row["result"]
        if isinstance(r, list):
            results.extend(r)
        elif r is not None:
            results.append(r)

    log.info("Ray processing complete: %d blocks processed", len(results))
    ray.shutdown()
    return results
