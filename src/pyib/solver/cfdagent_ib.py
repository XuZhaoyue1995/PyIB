"""Run a reproducible CPU or CUDA immersed-boundary case from JSON."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path


def _read_raw_config(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"cannot read case file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise SystemExit("case file must contain a JSON object")
    return raw


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="versioned JSON case file")
    parser.add_argument("--outdir", type=Path, required=True, help="run output directory")
    parser.add_argument("--resume", type=Path, help="checkpoint.npz to continue")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="override runtime.device")
    parser.add_argument(
        "--precision", choices=("float64", "float32"), help="override runtime.precision"
    )
    parser.add_argument("--cpu-sparse-backend", choices=("scipy", "threads", "openmp"),
                        help="CPU CSR implementation: scipy (default), threads (SciPy kernel on a thread pool, any platform) "
                             "or openmp (requires an optional installation build)")
    parser.add_argument("--cpu-sparse-threads", type=int, help="Thread count of the threads/openmp backends; use 1 with SciPy")
    parser.add_argument("--operator", choices=("assembled", "factored"),
                        help="override solver.operator (factored: default, three sparse factors; assembled: one product matrix)")
    parser.add_argument("--cg-reference-speed", type=lambda text: text if text == "auto" else float(text),
                        metavar="SPEED|auto",
                        help="override solver.cg_reference_speed (floor of the CG stopping test): a speed, 0 = off, "
                             "or auto (the default: the peak speed of a body oscillating in fluid at rest, off otherwise)")
    parser.add_argument("--cg-precision", choices=("float64", "mixed"),
                        help="override solver.cg_precision (mixed: float32 CG inside float64 refinement; float64 is the default)")
    parser.add_argument("--k-matrix", choices=("on", "off"),
                        help="override ib.k_matrix.enabled (constrained force update; off by default)")
    parser.add_argument("--steps", type=int, help="override the target total step count")
    parser.add_argument("--overwrite", action="store_true", help="replace known run artifacts")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    raw = copy.deepcopy(_read_raw_config(args.case))
    runtime = raw.setdefault("runtime", {})
    if args.device is not None:
        runtime["device"] = args.device
    device = str(runtime.get("device", "cpu"))
    if args.precision is not None:
        runtime["precision"] = args.precision
    precision = str(runtime.get("precision", "float64"))
    if args.steps is not None:
        if args.steps <= 0:
            raise SystemExit("--steps must be positive")
        raw.setdefault("time", {})["steps"] = args.steps

    if args.cpu_sparse_backend is not None:
        raw.setdefault("solver", {})["cpu_sparse_backend"] = args.cpu_sparse_backend
    if args.cpu_sparse_threads is not None:
        raw.setdefault("solver", {})["cpu_sparse_threads"] = args.cpu_sparse_threads

    if args.operator is not None:
        raw.setdefault("solver", {})["operator"] = args.operator
    if args.cg_reference_speed is not None:
        raw.setdefault("solver", {})["cg_reference_speed"] = args.cg_reference_speed
    if args.cg_precision is not None:
        raw.setdefault("solver", {})["cg_precision"] = args.cg_precision
    if args.k_matrix is not None:
        raw.setdefault("ib", {}).setdefault("k_matrix", {})["enabled"] = args.k_matrix == "on"

    # The existing array backend is intentionally selected at import time.  Set
    # it before importing ib_case and keep one device per process.
    os.environ["IB_GPU"] = "1" if device == "cuda" else "0"
    os.environ["IB_FP32"] = "1" if precision == "float32" else "0"
    here = Path(__file__).resolve().parent
    project = here.parent
    sys.path.insert(0, str(here))
    sys.path.insert(0, str(project))

    from ib_case import CaseConfigError, run_case, validate_config

    try:
        config = validate_config(raw)
        run_case(
            config,
            args.outdir,
            resume=args.resume,
            overwrite=args.overwrite,
            quiet=args.quiet,
        )
    except (CaseConfigError, FileExistsError, RuntimeError, FloatingPointError) as exc:
        print(f"CFDAgent-IB error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

