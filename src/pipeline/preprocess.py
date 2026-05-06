"""End-to-end preprocessing pipeline for BHive basic blocks.

Supports two backends:
  - ray:   parallel via Ray Data (default, recommended)
  - local: sequential processing (for debugging)

Usage:
  python -m src.pipeline.preprocess --backend ray --ray-cpus 4
  python -m src.pipeline.preprocess --backend local --max-blocks 500
"""

import json
import logging
from pathlib import Path

import yaml
from tqdm import tqdm

from .decode import load_bhive_csv, decode_blocks
from .worker import process_single_block, SkipReason

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def save_results(processed: list[dict], output_dir: Path) -> dict:
    """Save processed blocks and return summary stats."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # count sensitive blocks without a generator expression
    n_sensitive = 0
    for b in processed:
        if b.get("is_schedule_sensitive"):
            n_sensitive += 1

    stats = {
        "total": len(processed),
        "mca_ok": len(processed),
        "sensitive": n_sensitive,
    }

    out_file = output_dir / "dataset.json"
    log.info("Saving %d processed blocks to %s", len(processed), out_file)
    with open(out_file, "w") as f:
        json.dump(processed, f, indent=2)

    # also write the schedule-sensitive subset for quick downstream loading
    sensitive = []
    for b in processed:
        if b.get("is_schedule_sensitive"):
            sensitive.append(b)
    sensitive_file = output_dir / "dataset_sensitive.json"
    log.info("Saving %d schedule-sensitive blocks to %s", len(sensitive), sensitive_file)
    with open(sensitive_file, "w") as f:
        json.dump(sensitive, f, indent=2)

    stats_file = output_dir / "stats.json"
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)
    log.info("Pipeline stats: %s", stats)
    return stats


def run_local(blocks, mca_cfg, data_cfg):
    """Sequential local processing."""
    processed = []
    mca_fail = 0
    for block in tqdm(blocks, desc="Processing (local)"):
        result = process_single_block(
            block,
            llvm_mca_bin=mca_cfg["binary"],
            mcpu=mca_cfg["mcpu"],
            num_schedules=data_cfg["num_random_schedules"],
            sensitivity_threshold=data_cfg["sensitivity_threshold"],
        )
        if isinstance(result, str):
            if result == SkipReason.MCA_FAILED:
                mca_fail += 1
            continue
        processed.append(result)
    if mca_fail:
        log.warning("%d blocks failed llvm-mca", mca_fail)
    return processed


def run_ray(blocks, mca_cfg, data_cfg, ray_cpus=None):
    """Parallel processing via Ray Data."""
    from .preprocess_ray import process_with_ray
    return process_with_ray(blocks, mca_cfg, data_cfg, num_cpus=ray_cpus)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess BHive blocks")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--max-blocks", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--backend", choices=["local", "ray"], default="ray")
    parser.add_argument("--ray-cpus", type=int, default=None,
                        help="Number of CPUs for Ray (default: all available)")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    data_cfg = config["data"]
    mca_cfg = config["llvm_mca"]
    csv_path = data_cfg["bhive_csv"]
    output_dir = Path(args.output_dir or data_cfg["processed_dir"])

    log.info("Loading BHive CSV from %s", csv_path)
    raw_blocks = load_bhive_csv(csv_path)
    log.info("Loaded %d raw blocks", len(raw_blocks))
    if args.max_blocks:
        raw_blocks = raw_blocks[:args.max_blocks]

    log.info("Decoding blocks (filtering to %d-%d instructions)...",
             data_cfg["min_instructions"], data_cfg["max_instructions"])
    blocks = decode_blocks(
        raw_blocks,
        min_insns=data_cfg["min_instructions"],
        max_insns=data_cfg["max_instructions"],
    )
    log.info("After filtering: %d blocks", len(blocks))

    if args.backend == "ray":
        processed = run_ray(blocks, mca_cfg, data_cfg, ray_cpus=args.ray_cpus)
    else:
        processed = run_local(blocks, mca_cfg, data_cfg)

    save_results(processed, output_dir)


if __name__ == "__main__":
    main()
