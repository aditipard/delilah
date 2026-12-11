"""Pre-train the plan memory offline (simulation only: no robot, no ROS).

Plans each object at a grid of table positions with the digital twin. Every
attempt is stored in the plan memory (memory/plan_memory.json), the same file
delilah_fetch_node.py learns from during the demo, so the first real request
at any of these positions already starts from a verified plan.

    # all objects, default grid (x 0.20-0.32 m, y -0.10..0.10 m, ~3-4 cm apart)
    ~/miniconda3/envs/vision/bin/python train_plan_memory.py
    # one object, custom grid
    ~/miniconda3/envs/vision/bin/python train_plan_memory.py --objects reeses \
        --x 0.20 0.30 --y -0.08 0.08 --step 0.04
    # what the memory knows
    ~/miniconda3/envs/vision/bin/python train_plan_memory.py --summary

Do not run it while the robot is fetching: both use the CPU heavily.
"""

import argparse
import contextlib
import io
import time

import numpy as np

from digital_twin import DigitalTwin, load_fetch_config


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--objects", nargs="+",
                        default=["tissues", "reeses", "sunflower", "dino"])
    parser.add_argument("--x", nargs=2, type=float, default=[0.20, 0.32], metavar=("MIN", "MAX"))
    parser.add_argument("--y", nargs=2, type=float, default=[-0.10, 0.10], metavar=("MIN", "MAX"))
    parser.add_argument("--step", type=float, default=0.04, help="grid spacing (m)")
    parser.add_argument("--summary", action="store_true", help="only show what is learned")
    parser.add_argument("--verbose", action="store_true", help="show the planner output")
    args = parser.parse_args()

    twin = DigitalTwin(load_fetch_config())
    if args.summary:
        for name, s in sorted(twin.memory.summary().items()):
            print(f"{name:10s} {s['examples']:4d} examples, {s['successes']:4d} successful, "
                  f"{s['recipes']:3d} different grasps")
        return

    xs = np.arange(args.x[0], args.x[1] + 1e-9, args.step)
    ys = np.arange(args.y[0], args.y[1] + 1e-9, args.step)
    # Visit spots in a snake order so each new spot is next to a learned one.
    spots = [(x, y) for i, x in enumerate(xs) for y in (ys if i % 2 == 0 else ys[::-1])]

    for name in args.objects:
        ok = 0
        started = time.monotonic()
        for k, (x, y) in enumerate(spots, 1):
            t = time.monotonic()
            log = io.StringIO()
            with contextlib.redirect_stdout(log) if not args.verbose else contextlib.nullcontext():
                plan = twin.plan(name, [x, y], None, {}, real_arm=None)
            ok += plan.success
            how = "remembered" if plan.learned else "searched"
            print(f"{name:10s} {k:3d}/{len(spots)} x={x:.2f} y={y:+.2f}: "
                  f"{'OK  ' if plan.success else 'FAIL'} ({how}, {time.monotonic() - t:5.1f} s)",
                  flush=True)
        print(f"{name}: {ok}/{len(spots)} positions planned in "
              f"{(time.monotonic() - started) / 60:.1f} min\n", flush=True)


if __name__ == "__main__":
    main()
