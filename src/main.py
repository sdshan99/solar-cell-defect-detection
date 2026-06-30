"""Command-line entry point for the EL defect-detection pipeline.

Examples
--------
Generate sample EL images and inspect them (fully offline, no model needed)::

    python -m src.main --generate 8
    python -m src.main --input samples/el_images

Inspect a single image and stream results to a live MES server::

    python -m src.main --input cell.png --mes --mes-host 10.0.0.5 --mes-port 9000
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import load_config
from .pipeline import InspectionPipeline
from .synthetic import generate_dataset


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="el-inspect",
        description="AI-driven solar cell EL defect detection with MES integration.",
    )
    p.add_argument("--input", "-i", help="Image file or directory of EL images.")
    p.add_argument("--config", "-c", default="config.yaml", help="YAML config path.")
    p.add_argument("--output", "-o", help="Output directory (overrides config).")
    p.add_argument(
        "--generate",
        "-g",
        type=int,
        metavar="N",
        help="Generate N synthetic EL images into samples/el_images and exit "
        "(unless --input is also given).",
    )
    p.add_argument(
        "--backend",
        choices=["auto", "yolo", "classical"],
        help="Detector backend (overrides config).",
    )
    p.add_argument("--mes", action="store_true", help="Enable sending to MES.")
    p.add_argument("--mes-host", help="MES TCP host (overrides config).")
    p.add_argument("--mes-port", type=int, help="MES TCP port (overrides config).")
    p.add_argument("--smb", action="store_true", help="Enable SMB archiving.")
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging.")
    return p


def apply_overrides(cfg, args) -> None:
    if args.output:
        cfg.output_dir = args.output
    if args.backend:
        cfg.detector.backend = args.backend
    if args.mes:
        cfg.mes.enabled = True
    if args.mes_host:
        cfg.mes.host = args.mes_host
    if args.mes_port:
        cfg.mes.port = args.mes_port
    if args.smb:
        cfg.smb.enabled = True


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)
    apply_overrides(cfg, args)

    input_path = args.input
    if args.generate:
        paths = generate_dataset("samples/el_images", count=args.generate)
        logging.info("Generated %d synthetic EL images in samples/el_images", len(paths))
        if not input_path:
            input_path = "samples/el_images"

    if not input_path:
        build_parser().print_help()
        return 1

    pipeline = InspectionPipeline(cfg)
    results = pipeline.inspect_path(input_path)

    # Summary.
    counts = {"OK": 0, "MINOR": 0, "CRITICAL": 0}
    for r in results:
        counts[r["severity"]] = counts.get(r["severity"], 0) + 1
    total = len(results)
    print("\n=== Inspection summary ===")
    print(f"Cells inspected : {total}")
    for sev in ("OK", "MINOR", "CRITICAL"):
        print(f"  {sev:<9}: {counts.get(sev, 0)}")
    if total:
        fails = counts.get("CRITICAL", 0)
        print(f"Yield (pass)    : {100 * (total - fails) / total:.1f}%")
    print(f"Results written : {cfg.output_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
