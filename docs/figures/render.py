"""Regenerate the two README charts from the public aggregate tables."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
INK, MUTED, TEAL, BLUE, RUST = "#142f43", "#445f73", "#007665", "#2457b4", "#b54722"


def frame(title, subtitle):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.95))
    fig.text(.035, .88, title, size=18, weight="bold", color=INK)
    fig.text(.035, .795, subtitle, size=12, color=MUTED)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=INK, length=0, labelsize=11.5, pad=6)
        ax.set_axisbelow(True)
    return fig, axes


def slices():
    curves = {}
    with (RESULTS / "slices.csv").open() as handle:
        for r in csv.DictReader(handle):
            bucket = curves.setdefault(r["grouping"], {}).setdefault(r["group"], {})
            bucket[r["method"]] = float(r["gauc"])
    fig, axes = frame("Where does MUSE gain the most?",
                      "GAUC difference vs. SIM-Hard within each test slice   /   TAOBAO-MM   /   Seed 42")
    fig.subplots_adjust(left=.139, right=.959, top=.65, bottom=.09, wspace=.51)
    for ax, (name, title) in zip(axes, [("train_item_exposure", "Prior item exposures"),
                                       ("pre_gsu_history_length", "User history length")]):
        groups = curves[name]
        for i, values in enumerate(groups.values()):
            delta = values["muse"] - values["sim-hard"]
            color = TEAL if delta >= 0 else RUST
            ax.barh(i, delta, color=color, height=.46)
            ax.text(max(0, delta)+.00013, i, f"{delta:+.6f}", color=color, va="center",
                    fontsize=11.2, weight="bold")
        ax.axvline(0, color=MUTED, lw=.85)
        ax.set(xlim=(-.0022, .008), ylim=(5.55, -.55), xticks=[])
        ax.set_yticks(range(len(groups)), [g.replace("unseen (0)", "Unseen") for g in groups])
        ax.set_title(title, loc="left", pad=12, color=INK, size=13, weight="bold")
    fig.savefig(HERE / "slices.png", dpi=180)
    plt.close(fig)


def ablation():
    with (RESULTS / "esu.csv").open() as handle:
        runs = {r["variant"]: r for r in csv.DictReader(handle)}
    labels = {"ta_only":"Target attention", "sa_ta_only":"SA-TA", "simtier_only":"SimTier",
              "ta_simtier":"TA + SimTier", "sa_ta_simtier":"MUSE"}
    fig, axes = frame("How much does the long-history encoder matter?",
                      "Same retrieval and short-history branch   /   Five encoder variants   /   Seed 42")
    fig.subplots_adjust(left=.203, right=.968, top=.64, bottom=.09, wspace=.23)
    for ax, metric, title in zip(axes, ["gauc", "auc"], ["Global GAUC", "AUC"]):
        values = [float(runs[k][metric]) for k in labels]
        span = max(values)-min(values)
        for i, value in enumerate(values):
            color = TEAL if value == max(values) else BLUE
            ax.plot([min(values), value], [i,i], c=color, alpha=.28, lw=3.8)
            ax.scatter([value], [i], s=75, c=color, zorder=3)
            ax.text(value+.055*span, i, f"{value:.5f}", va="center", color=color, size=11.5,
                    weight="bold" if color == TEAL else "normal")
        ax.set_title(title, loc="left", pad=12, color=INK, size=13, weight="bold")
        ax.set(xlim=(min(values)-.04*span, max(values)+.43*span), ylim=(4.45,-.45), xticks=[])
        ax.set_yticks(range(len(values)), list(labels.values()) if metric == "gauc" else [""]*len(labels))
        ax.grid(axis="y", color="#e1e9ef")
    fig.savefig(HERE / "esu.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    slices()
    ablation()
