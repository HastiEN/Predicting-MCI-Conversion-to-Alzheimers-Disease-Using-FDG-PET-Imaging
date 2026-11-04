from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.config import PRESETS, load_config
from pipeline.workflow import audit, evaluate, prepare, train


def parse_args():
    parser = argparse.ArgumentParser(description="ADNI FDG-PET MCI-to-AD pipeline")
    parser.add_argument("--mode", choices=["audit", "prepare", "train", "evaluate", "all"], default="all")
    parser.add_argument("--experiment", choices=sorted(PRESETS), default="whole_attention")
    parser.add_argument("--config", help="Optional JSON file overriding the selected preset")
    parser.add_argument("--data", choices=["whole", "roi"], help="Override the preset data mode")
    parser.add_argument("--attention", choices=["on", "off"], help="Override the preset attention setting")
    parser.add_argument("--run-dir", help="Existing completed run for evaluate mode")
    parser.add_argument(
        "--resume-run-dir",
        help="Existing incomplete run directory to resume from its last epoch checkpoint",
    )
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.resume_run_dir:
        if args.mode != "train":
            raise ValueError("--resume-run-dir is supported with --mode train")
        saved_config = Path(args.resume_run_dir) / "config.json"
        if not saved_config.exists():
            raise FileNotFoundError(f"Saved run config not found: {saved_config}")
        config = load_config(config_path=str(saved_config))
    else:
        config = load_config(args.experiment, args.config)
    if args.data:
        config["data_mode"] = args.data
    if args.attention:
        config["use_attention"] = args.attention == "on"

    if args.mode == "audit":
        print(audit(config))
    elif args.mode == "prepare":
        index = prepare(config, args.rebuild_cache)
        print(f"Prepared {len(index)} subjects.")
    elif args.mode == "train":
        print(
            f"Finished run: {train(config, args.rebuild_cache, args.resume_run_dir)}"
        )
    elif args.mode == "evaluate":
        if not args.run_dir:
            raise ValueError("--run-dir is required for evaluate mode")
        evaluate(args.run_dir)
    else:
        summary = audit(config)
        if summary["failed"]:
            raise RuntimeError("Data audit failed. See outputs/audits before training.")
        print(f"Finished run: {train(config, args.rebuild_cache)}")


if __name__ == "__main__":
    main()
