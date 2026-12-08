#!/usr/bin/env python3
"""Plot task1 (tiled matmul) time vs n for int, float and double.

Reads task1_bd<BLOCK_DIM>.dat produced by task1.sh (lines: "n t_int t_float t_double")
and writes task1.pdf. Run from the HW07 folder: python3 task1_plot.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLOCK_DIM = 32
# Fixed categorical order; each series also gets its own marker + line style
# so they stay distinguishable without color.
SERIES = [
    ("int (matmul_1)", dict(color="#2a78d6", marker="o", linestyle="-")),
    ("float (matmul_2)", dict(color="#eb6834", marker="s", linestyle="--")),
    ("double (matmul_3)", dict(color="#1baf7a", marker="^", linestyle=":")),
]


def main():
    hw_dir = Path(__file__).resolve().parent
    rows = sorted(
        [float(v) for v in line.split()]
        for line in (hw_dir / f"task1_bd{BLOCK_DIM}.dat").read_text().splitlines()
        if line.strip()
    )
    n_vals = [int(r[0]) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    for col, (label, style) in enumerate(SERIES, start=1):
        ax.plot(n_vals, [r[col] for r in rows], label=label, linewidth=2, markersize=6, **style)

    ax.set_xscale("log", base=2)
    ax.set_xticks(n_vals)
    ax.set_yscale("log")
    ax.set_xlabel("n (matrix is n x n)")
    ax.set_ylabel("Time (ms)")
    ax.set_title(f"task1: tiled matmul time vs n (block_dim = {BLOCK_DIM})")
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.8)
    ax.grid(True, which="minor", color="#eeeeee", linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(hw_dir / "task1.pdf")
    print("Saved task1.pdf")


if __name__ == "__main__":
    main()
