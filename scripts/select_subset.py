#!/usr/bin/env python
"""Audit the full LPBlur archive and materialise the reproducible subset.

Example
-------
python scripts/select_subset.py --full-dir data/LPBlur
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lp_enhance import config  # noqa: E402
from lp_enhance.dataset import (  # noqa: E402
    audit_dataset,
    build_manifest,
    load_manifest,
    materialize_subset,
    save_manifest,
    write_audit_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--full-dir",
        type=Path,
        required=True,
        help="Folder containing LPBlur 'blur' and 'sharp' subfolders.",
    )
    parser.add_argument("--out-dir", type=Path, default=config.SUBSET_DIR)
    parser.add_argument("--manifest", type=Path, default=config.MANIFEST_PATH)
    parser.add_argument("--audit", type=Path, default=config.AUDIT_PATH)
    parser.add_argument("--n", type=int, default=config.N_SELECTED, help="Total pairs (even; balanced 50/50).")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--low-light-threshold", type=float, default=config.LOW_LIGHT_THRESHOLD)
    parser.add_argument("--test-fraction", type=float, default=config.TEST_FRACTION)
    parser.add_argument("--skip-audit", action="store_true", help="Do not scan the whole archive first.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    full_dir = args.full_dir.resolve()
    blur_dir, sharp_dir = full_dir / "blur", full_dir / "sharp"

    if not args.skip_audit:
        print(f"Auditing full LPBlur archive at {full_dir} ...")
        audit = audit_dataset(blur_dir, sharp_dir, low_light_threshold=args.low_light_threshold)
        write_audit_json(audit, args.audit)
        print(
            f"Audit: {audit['paired_images']} valid pairs, "
            f"resolutions={audit['resolution_counts']}, "
            f"low-light proxy={audit['blur_luminance']['low_light_proxy_count']} "
            f"({audit['blur_luminance']['low_light_proxy_percent']:.1f}%)"
        )

    print(f"Selecting a balanced subset of {args.n} pairs (seed={args.seed}) ...")
    manifest = build_manifest(
        blur_dir,
        sharp_dir,
        n_total=args.n,
        seed=args.seed,
        low_light_threshold=args.low_light_threshold,
        test_fraction=args.test_fraction,
    )
    print(
        "Selected pairs by split x illumination:\n",
        manifest.groupby(["split", "illumination"]).size().unstack(fill_value=0),
    )

    counts = materialize_subset(manifest, blur_dir, sharp_dir, args.out_dir)
    save_manifest(
        manifest,
        args.manifest,
        seed=args.seed,
        low_light_threshold=args.low_light_threshold,
        n_pool_low=manifest.attrs.get("n_low_pool"),
        n_pool_normal=manifest.attrs.get("n_normal_pool"),
    )

    # Sanity check that the saved manifest round-trips.
    check = load_manifest(args.manifest)
    assert len(check) == len(manifest), "Manifest round-trip lost rows"
    print(f"Copied {counts['blur']} blurred and {counts['sharp']} sharp images to {args.out_dir}")
    print(f"Manifest written to {args.manifest}")


if __name__ == "__main__":
    main()
