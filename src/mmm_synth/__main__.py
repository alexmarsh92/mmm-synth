"""`python -m mmm_synth --out STEM --seed N`: write a panel and its truth from EXAMPLE_SPEC.

Exit codes: 0 wrote the pair, 1 refused (bad arguments or a shape the generator rejects).
For a custom spec, call `mmm_synth.generate` from Python.
"""

from __future__ import annotations

import argparse
import sys

from .panel import EXAMPLE_SPEC, FRAME_SUFFIX, TRUTH_SUFFIX, generate, write
from .transforms import SATURATION_FORMS


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        self.print_usage(sys.stderr)
        print(f"mmm-synth: refused: {message}", file=sys.stderr)
        raise SystemExit(1)


def _parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="python -m mmm_synth",
                 description="Write a synthetic MMM panel and its ground truth (EXAMPLE_SPEC).")
    ap.add_argument("--out", required=True, metavar="STEM",
                    help=f"output prefix; writes STEM{FRAME_SUFFIX} and STEM{TRUTH_SUFFIX}")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--weeks", type=int, default=104)
    ap.add_argument("--channels", type=int, default=3)
    ap.add_argument("--controls", type=int, default=1)
    ap.add_argument("--form", choices=SATURATION_FORMS, default="logistic")
    return ap


def main(argv: "list[str] | None" = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as parsed:
        return int(parsed.code or 0)
    try:
        frame, truth = generate(EXAMPLE_SPEC, seed=args.seed, weeks=args.weeks,
                                channels=args.channels, controls=args.controls, form=args.form)
        frame_path, truth_path = write(args.out, frame=frame, truth=truth)
    except (ValueError, TypeError, OSError) as e:
        print(f"mmm-synth: refused: {e}", file=sys.stderr)
        return 1
    print(f"wrote {frame_path} and {truth_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
