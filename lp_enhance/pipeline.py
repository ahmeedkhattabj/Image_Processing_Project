"""Pipeline orchestration and command-line interface.

Stages
------
prepare     Convert the selected RGB pairs to cached grayscale PNGs (BT.601).
tune        Grid-search every method on the validation split (never the test split).
evaluate    Score the frozen parameters on the held-out test split.
ocr         Select the OCR front-end on validation sharp references (label-free),
            then run OCR readability evaluation on the labelled test sample.
visualize   Regenerate every figure from saved CSV outputs.
all         Run prepare -> tune -> evaluate -> ocr -> visualize in order.

Usage
-----
python -m lp_enhance all
python -m lp_enhance all --skip-tune            # reuse frozen configs/tuned_params.json
python -m lp_enhance evaluate
python -m lp_enhance visualize
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from . import config


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------
def stage_prepare(
    *,
    manifest_path: str | Path = config.MANIFEST_PATH,
    subset_dir: str | Path = config.SUBSET_DIR,
    gray_dir: str | Path = config.GRAY_DIR,
    overwrite: bool = False,
) -> dict[str, int]:
    """Convert selected pairs to grayscale PNG caches."""

    from .dataset import load_manifest
    from .preprocessing import prepare_grayscale

    manifest = load_manifest(manifest_path)
    result = prepare_grayscale(manifest, subset_dir=subset_dir, gray_dir=gray_dir, overwrite=overwrite)
    print(
        f"[prepare] grayscale PNGs: {result['written']} written, {result['skipped']} cached, "
        f"{result['total']} total files ({gray_dir})",
        flush=True,
    )
    return result


def stage_tune(*, limit: int | None = None, save: bool = True, verbose: bool = True) -> dict[str, Any]:
    """Run the validation-only tuning protocol on the ``tune`` split."""

    from .dataset import load_manifest
    from .preprocessing import load_split
    from .tuning import run_tuning

    manifest = load_manifest(config.MANIFEST_PATH)
    tune_records = load_split(manifest, "tune")
    print(
        f"[tune] loaded {len(tune_records)} validation-only records "
        f"(the test split is not loaded by this stage)",
        flush=True,
    )
    return run_tuning(tune_records, limit=limit, save=save, verbose=verbose)


def stage_evaluate(*, save: bool = True, verbose: bool = True) -> dict[str, Any]:
    """Evaluate the frozen parameters on the held-out test split."""

    from .evaluation import run_evaluation

    print("[evaluate] scoring frozen parameters on the held-out test split ...", flush=True)
    return run_evaluation(save=save, verbose=verbose)


def stage_ocr(
    *,
    protocol: str | None = None,
    select: bool = True,
    limit: int = 24,
    methods: Iterable[str] | None = None,
    save: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Select the OCR front-end on validation sharp images and evaluate OCR on test."""

    from . import ocr
    from .dataset import load_manifest
    from .preprocessing import load_split
    from .tuning import load_tuned_params

    manifest = load_manifest(config.MANIFEST_PATH)
    if protocol is None:
        if select and not config.OCR_PROTOCOL_PATH.is_file():
            print("[ocr] selecting front-end on validation sharp references (label-free) ...", flush=True)
            tune_records = load_split(manifest, "tune")
            payload = ocr.select_ocr_protocol(tune_records, limit=limit, verbose=verbose)
            ocr.save_ocr_protocol(payload)
            protocol = payload["selected_protocol"]
            print(f"[ocr] saved {config.OCR_PROTOCOL_PATH}", flush=True)
        else:
            protocol = ocr.load_ocr_protocol()
            print(f"[ocr] using frozen protocol '{protocol}'", flush=True)
    tuned = load_tuned_params()
    labels = ocr.load_ground_truth()
    # Load only the labelled test images (the OCR benchmark is a fixed 36-image subset).
    test_records = [record for record in load_split(manifest, "test") if record["id"] in set(labels["id"])]
    print(
        f"[ocr] evaluating {len(test_records)} labelled test images "
        f"({int((labels['illumination'] == 'low').sum())} low-light proxy, "
        f"{int((labels['illumination'] == 'normal').sum())} normal-light proxy), protocol='{protocol}'",
        flush=True,
    )
    results, summary = ocr.evaluate_ocr(
        test_records, tuned, labels, protocol=protocol, methods=methods, save=save, verbose=verbose
    )
    return {"protocol": protocol, "results": results, "summary": summary}


def stage_visualize(*, include_ocr: bool = True, verbose: bool = True) -> dict[str, Any]:
    """Regenerate all figures under ``outputs/figures``."""

    from .visualization import run_visualizations

    print("[visualize] generating figures from saved evaluation outputs ...", flush=True)
    return run_visualizations(include_ocr=include_ocr, verbose=verbose)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lp_enhance",
        description="Grayscale license-plate enhancement project pipeline (LPBlur).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prepare = sub.add_parser("prepare", help="convert selected pairs to grayscale PNG caches")
    p_prepare.add_argument("--overwrite", action="store_true", help="re-convert cached PNGs")

    p_tune = sub.add_parser("tune", help="run validation-only tuning and save frozen parameters")
    p_tune.add_argument("--limit", type=int, default=None, help="optional validation subsample size (debug only)")

    sub.add_parser("evaluate", help="evaluate frozen parameters on the held-out test split")

    p_ocr = sub.add_parser("ocr", help="OCR readability probe on the labelled test subset (optional)")
    p_ocr.add_argument("--protocol", choices=["raw", "clahe4", "clahe8", "clahe4_x2"], default=None,
                       help="override the fixed OCR front-end (default: frozen selection)")
    p_ocr.add_argument("--no-select", action="store_true", help="do not re-select the front-end if not frozen")
    p_ocr.add_argument("--protocol-limit", type=int, default=24, help="validation images for protocol selection")

    p_vis = sub.add_parser("visualize", help="regenerate all figures")
    p_vis.add_argument("--no-ocr", action="store_true", help="skip OCR figures")

    p_all = sub.add_parser("all", help="run prepare, tune, evaluate, ocr and visualize in order")
    p_all.add_argument("--skip-tune", action="store_true",
                       help="reuse the frozen configs/tuned_params.json instead of re-running tuning")
    p_all.add_argument("--skip-ocr", action="store_true", help="skip the optional OCR stage")
    p_all.add_argument("--limit", type=int, default=None, help="debug only: tuning subsample size")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):  # pragma: no cover - exotic streams
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    started = time.perf_counter()

    if args.command == "prepare":
        stage_prepare(overwrite=args.overwrite)
    elif args.command == "tune":
        stage_tune(limit=args.limit)
    elif args.command == "evaluate":
        stage_evaluate()
    elif args.command == "ocr":
        stage_ocr(protocol=args.protocol, select=not args.no_select, limit=args.protocol_limit)
    elif args.command == "visualize":
        stage_visualize(include_ocr=not args.no_ocr)
    elif args.command == "all":
        stage_prepare()
        if args.skip_tune:
            if not config.TUNED_PARAMS_PATH.is_file():
                parser.error("--skip-tune requires configs/tuned_params.json; run 'tune' first.")
            print(f"[tune] skipped; using frozen {config.TUNED_PARAMS_PATH}", flush=True)
        else:
            stage_tune(limit=args.limit)
        stage_evaluate()
        if args.skip_ocr:
            print("[ocr] skipped (--skip-ocr)", flush=True)
        else:
            try:
                stage_ocr()
            except ImportError as exc:
                print(f"[ocr] skipped: {exc}", flush=True)
        stage_visualize(include_ocr=not args.skip_ocr and config.OCR_SUMMARY_PATH.is_file())
    print(f"[done] '{args.command}' finished in {time.perf_counter() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
