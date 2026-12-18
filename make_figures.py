#!/usr/bin/env python3
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
INK, GRID = "#333333", "#dddddd"
COLOR = {"astra": "#2a78d6", "opus": "#eb6834"}
NAME = {"astra": "Astra", "opus": "Opus 5.5"}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "hatch.color": "white", "savefig.dpi": 200, "figure.facecolor": "white"})


def num(x, sign=False):
    return (f"{x:+.1f}" if sign else f"{x:.1f}").replace("-", "−")


def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)


def design():
    fig, ax = plt.subplots(figsize=(6.7, 5.4))
    ax.set_xlim(-1, 101)
    ax.set_ylim(-13, 71)
    ax.axis("off")

    def box(x, y, w, h, text, fill="#ffffff", fs=10.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fill, ec=INK, lw=.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.2)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=.8))

    box(28, 61, 44, 9, "SEC filing of a company\n(10-K or 10-Q report)", "#eeeeee")
    arrow(50, 60.4, 50, 55.6)
    ax.add_patch(FancyBboxPatch((0, 33), 100, 22, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc="none", ec=INK, lw=.8, ls="--"))
    ax.text(50, 52, "Input to the model: one of the variants", ha="center", va="center", fontsize=10.5)
    labels = ["A\nFull text\nof the filing", "B\nPassages\nfound by\nkeyword search",
              "C\nExtracted\nfacts with\nquotes", "D\nFacts with\nsurrounding\ntext",
              "E\nFacts with\nrandom text\n(control)", "F\nCoherent\nsummary\nof the filing"]
    for k, label in enumerate(labels):
        box(1.0 + k * 16.4, 34.5, 15.2, 14.5, label, fs=9.2)
    arrow(50, 32.4, 50, 27.6)
    box(28, 18, 44, 9, "Investment assessment with\nan explanation (Astra, Opus)")
    arrow(50, 17.4, 50, 12.6)
    box(31, 2, 38, 10, "LLM judge (Astra):\ncoverage of points and\nsupport for claims")
    box(1, 2, 23, 10, "Important points\nof each filing\n(reference list)", "#eeeeee")
    box(76, 2, 23, 10, "Human check\nof the judge's\nlabels", "#eeeeee")
    arrow(50, 1.4, 50, -1.4)
    box(31, -12, 38, 10, "Second LLM judge (Gemini):\nanswers A and C")
    arrow(24.6, 7, 30.4, 7)
    arrow(69.6, 7, 75.4, 7)
    save(fig, "design.png")


def differences(main):
    pairs = [("C_facts - A_full", "C − A: facts vs.\nfull filing"),
             ("B_passages - A_full", "B − A: passages vs.\nfull filing"),
             ("D_context - C_facts", "D − C: added\ncontext")]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for j, (key, _) in enumerate(pairs):
        for i, model in enumerate(("astra", "opus")):
            row = main["contrasts"][f"{model}/{key}/core_covered"]
            d, (lo, hi), y = row["mean_pp"], row["ci95_pp"], j + (i - .5) * .28
            ax.plot([lo, hi], [y, y], color=COLOR[model], lw=2)
            ax.plot(d, y, "o" if model == "astra" else "s", color=COLOR[model], ms=8, mec="white", mew=1.5,
                    label=NAME[model] if j == 0 else None)
            ax.text(hi + .35, y, num(d, True), va="center", fontsize=8.5)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(pairs)), [label for _, label in pairs])
    ax.invert_yaxis()
    ax.set_xlim(-12, 9)
    ax.set_xticks(range(-10, 9, 5), [str(t).replace("-", "−") for t in range(-10, 9, 5)])
    ax.set_xlabel("Difference in coverage, percentage points (95% interval)")
    ax.xaxis.grid(True, color=GRID)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper left")
    clean(ax)
    save(fig, "coverage_difference.png")


def availability(main):
    rows = [("B_passages", "B\npassages"), ("C_facts", "C\nfacts with quotes"), ("D_context", "D\nfacts with context")]
    covered = lambda model: [main["table2_pct"][f"{model}/{v}"]["core_covered"] for v, _ in rows]
    series = [("Present in the input", [main["input_availability_pct"][v] for v, _ in rows], "#b8b8b8", None),
              ("Covered in the answer, Astra", covered("astra"), COLOR["astra"], None),
              ("Covered in the answer, Opus 5.5", covered("opus"), COLOR["opus"], "///")]
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    width = .27
    for i, (name, ys, color, hatch) in enumerate(series):
        xs = [j + (i - 1) * (width + .015) for j in range(len(rows))]
        ax.bar(xs, ys, width, color=color, hatch=hatch, linewidth=0, label=name)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1, num(y), ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(len(rows)), [label for _, label in rows])
    ax.set_ylabel("Material points, %")
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.grid(True, color=GRID)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    clean(ax)
    save(fig, "input_vs_answer.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main = json.loads((ROOT / "results/tables/main.json").read_text(encoding="utf-8"))
    design()
    differences(main)
    availability(main)
    print("written: figures/")
