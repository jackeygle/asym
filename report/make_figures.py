"""Draw the report figures from the saved ablation numbers.

  python report/make_figures.py   ->  report/fig_ablation.png, report/fig_failures.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BLUE, ORANGE, GREEN, YELLOW, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#f2a600", "#9aa0a6", "#1f2328", "#59636e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def bars(ax, labels, rates, los, his, colors, title, xlabel):
    y = list(range(len(labels)))[::-1]
    err = [[r - lo for r, lo in zip(rates, los)], [hi - r for r, hi in zip(rates, his)]]
    ax.barh(y, rates, height=0.7, color=colors, edgecolor="white", linewidth=2)
    ax.errorbar(rates, y, xerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for yi, r, lo, hi in zip(y, rates, los, his):
        ax.text(hi + 1.2, yi, f"{r:.1f}%  [{lo:.1f}, {hi:.1f}]", va="center", color=INK, fontsize=8)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.6)
    ax.set_axisbelow(True)


def fig_ablation():
    ctrl = json.load(open(HERE / "controller_ablation.json"))
    pol = json.load(open(HERE / "policy_ablation.json"))
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.6, 3.7), gridspec_kw={"height_ratios": [4, 5]})
    bars(a, [r["row"].replace(" (final)", "") for r in ctrl], [r["rate"] for r in ctrl], [r["lo"] for r in ctrl],
         [r["hi"] for r in ctrl], [BLUE] * len(ctrl),
         "(a) Controller on true poses (n = 1000 each, same seeds)", "")
    rows = [("small CNN + controller", "small pose CNN + controller"),
            ("ResNet CNN + controller", "ResNet pose CNN + controller"),
            ("small CNN + controller + residual", "small pose CNN + controller + residual"),
            ("ResNet CNN + controller + residual (final)", "ResNet pose CNN + controller + residual (final)"),
            ("true poses + controller", "reference: true poses + controller")]
    bars(b, [lab for _, lab in rows], [pol[k]["rate"] for k, _ in rows], [pol[k]["lo"] for k, _ in rows],
         [pol[k]["hi"] for k, _ in rows], [BLUE, BLUE, BLUE, BLUE, GRAY],
         "(b) Full RGB policy (n = 800 each: 200 fresh seeds x 4 conditions)", "success rate (%), 95% CI")
    b.get_yticklabels()[3].set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(HERE / "fig_ablation.png", dpi=200, bbox_inches="tight", pad_inches=0.05)


def fig_failures():
    fun = json.load(open(HERE / "policy_ablation.json"))["funnel"]
    conds = ["base", "visual", "physics", "combined"]
    cats = [("success", "success", BLUE), ("reached docked pose, not settled", "docked pose, not settled", YELLOW),
            ("contact, never reached docked pose", "touched block, never docked", ORANGE),
            ("never touched block", "never touched block", GREEN)]
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    y = list(range(len(conds)))[::-1]
    left = [0] * len(conds)
    for key, lab, col in cats:
        vals = [fun[c][key] / 2 for c in conds]  # 200 episodes per condition -> percent
        ax.barh(y, vals, left=left, height=0.6, color=col, edgecolor="white", linewidth=2, label=lab)
        for yi, l, v in zip(y, left, vals):
            if v >= 4:
                ax.text(l + v / 2, yi, f"{v:.1f}", ha="center", va="center",
                        color="white" if col in (BLUE, ORANGE) else INK, fontsize=8)
        left = [l + v for l, v in zip(left, vals)]
    ax.set_yticks(y, [f"{c} (n=200)" for c in conds])
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of episodes (%)")
    ax.set_title("Final policy: outcome of each episode by test condition", loc="left", fontsize=10, color=INK)
    ax.legend(ncol=4, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.32))
    fig.tight_layout()
    fig.savefig(HERE / "fig_failures.png", dpi=200, bbox_inches="tight", pad_inches=0.05)


if __name__ == "__main__":
    fig_ablation()
    fig_failures()
