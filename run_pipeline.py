"""Command-line entry point.

Examples:
  python run_pipeline.py                         # real data as set in config/config.yaml
  python run_pipeline.py --run-id my_run         # explicit run id (reproducible folder name)
  python run_pipeline.py --resume my_run         # resume an interrupted run from its checkpoint
  python run_pipeline.py --smoke                 # SYNTHETIC smoke test (never a NIFTY result)
"""

from __future__ import annotations

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from lgi.pipeline import DEFAULT_CONFIG, SMOKE_OVERRIDES, run_pipeline  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="LangGraph NIFTY strategy pipeline")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run-id", default=None, help="run folder name under results/")
    parser.add_argument("--resume", default=None, metavar="RUN_ID", help="resume this run id")
    parser.add_argument("--smoke", action="store_true", help="synthetic smoke run (labelled SYNTHETIC)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.resume:
        result = run_pipeline(args.config, run_id=args.resume, resume=True)
    else:
        overrides = SMOKE_OVERRIDES if args.smoke else None
        result = run_pipeline(args.config, run_id=args.run_id, resume=False, overrides=overrides)
    state = result["state"]
    print(f"run_id: {result['run_id']}")
    print(f"run_dir: {result['run_dir']}")
    print(f"stage: {state.get('stage')}")
    print(f"final report: {state.get('final_report')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
