"""CLI driver: emit + render role-tagged streams for a batch of demo patients.

Usage (from repo root, joshinou profile):
    WMB_PROFILE=joshinou python -m mimic_event_stream --n 10 --max-events 40
"""
from __future__ import annotations

import argparse

from .loaders import DemoLoader
from .render import render_timeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Render role-tagged MIMIC demo streams.")
    ap.add_argument("--dataset", default="mimic4_demo")
    ap.add_argument("--profile", default=None, help="wmbio profile (else WMB_PROFILE).")
    ap.add_argument("--n", type=int, default=10, help="number of subjects.")
    ap.add_argument("--subject", type=int, default=None, help="single subject_id.")
    ap.add_argument("--max-events", type=int, default=40)
    args = ap.parse_args()

    loader = DemoLoader(dataset=args.dataset, profile=args.profile)
    if args.subject is not None:
        subjects = [args.subject]
    else:
        subjects = loader.subject_ids[: args.n]

    for sid in subjects:
        print(render_timeline(loader, sid, max_events=args.max_events))
        print()


if __name__ == "__main__":
    main()
