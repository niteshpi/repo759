#!/usr/bin/env python3
"""Plot task2 (stencil) scaling: time vs n for each threads_per_block.

Reads every task2_<tpb>.dat file produced by task2.sh (lines: "n time_ms")
and writes task2.pdf. Run from the HW06 folder: python3 task2_plot.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fixed categorical order (blue, orange), plus distinct markers so the two
# series are distinguishable without relying on color alone.
COLORS = ["#2a78d6", "#eb6834"]
MARKERS = ["o", "s"]


def load_series(hw_dir: Path):
    """Return {tpb: (n_list, time_list)} sorted with 1024 first."""
    series = {}
    for path in hw_dir.glob("task2_*.dat"):
        match = re.fullmatch(r"task2_(\d+)\.dat", path.name)
        if not match:
            continue
        rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
        rows = sorted((int(n), float(t)) for n, t in rows)
        series[int(match.group(1))] = ([n for n, _ in rows], [t for _, t in rows])
    if not series:
        raise SystemExit("No task2_<tpb>.dat files found - run task2.sh first.")
    return dict(sorted(series.items(), key=lambda kv: (kv[0] != 1024, kv[0])))


def main():
    hw_dir = Path(__file__).resolve().parent
    series = load_series(hw_dir)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (tpb, (n_vals, t_vals)) in enumerate(series.items()):
        ax.plot(
            n_vals,
            t_vals,
            color=COLORS[i % len(COLORS)],
            marker=MARKERS[i % len(MARKERS)],
            markersize=6,
            linewidth=2,
            label=f"{tpb} threads/block",
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({n for n_vals, _ in series.values() for n in n_vals}))
    ax.set_yscale("log")
    ax.set_xlabel("n (image length)")
    ax.set_ylabel("Time (ms)")
    ax.set_title("task2: GPU stencil time vs n (R = 128)")
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.8)
    ax.grid(True, which="minor", color="#eeeeee", linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)

    fig.tight_layout()
    out = hw_dir / "task2.pdf"
    fig.savefig(out)
    print(f"Saved {out.name}")


if __name__ == "__main__":
    main()
