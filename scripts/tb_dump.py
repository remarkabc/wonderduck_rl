"""Dump the latest value of every TensorBoard scalar to the console.

Reads the tfevents file(s) in a run directory (e.g.
``logs/rsl_rl/<experiment>/<run>/events.out.tfevents.*``) and prints each scalar
tag with its latest step and value, sorted alphabetically.

Usage:
    uv run python scripts/tb_dump.py <run_dir>
    uv run python scripts/tb_dump.py <run_dir> --prefix Episode_Reward --prefix Train

Note: ``it`` is the TensorBoard step. For ``*/time`` tags (``Train/mean_reward/time``)
it is wall-clock seconds, not the iteration number.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
    STORE_EVERYTHING_SIZE_GUIDANCE,
)


def load_latest_scalars(logdir: Path) -> list[tuple[str, int, float]]:
    """Return ``(tag, step, value)`` for the newest event of every scalar tag."""
    acc = EventAccumulator(str(logdir), size_guidance=STORE_EVERYTHING_SIZE_GUIDANCE)
    acc.Reload()
    rows: list[tuple[str, int, float]] = []
    for tag in acc.Tags().get("scalars", []):
        events = acc.Scalars(tag)
        if events:
            latest = max(events, key=lambda e: e.step)
            rows.append((tag, latest.step, latest.value))
    rows.sort(key=lambda r: r[0])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dump the latest TensorBoard scalar values from a run directory.",
    )
    parser.add_argument("logdir", help="run directory containing events.out.tfevents.*")
    parser.add_argument(
        "--prefix", action="append", default=None,
        help="only print tags starting with this prefix (repeatable)",
    )
    args = parser.parse_args()

    logdir = Path(args.logdir)
    if not logdir.is_dir():
        sys.exit(f"error: not a directory: {logdir}")

    rows = load_latest_scalars(logdir)
    if not rows:
        sys.exit(f"error: no scalar events found in {logdir}")

    if args.prefix:
        rows = [r for r in rows if any(r[0].startswith(p) for p in args.prefix)]

    width = max(len(tag) for tag, _, _ in rows) + 2
    for tag, step, value in rows:
        print(f"{tag:<{width}}it= {step:>4}  {value:.4f}")


if __name__ == "__main__":
    main()
