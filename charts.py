"""Step 3: charts (aggregates only).

    ./venv/bin/python charts.py   -> charts/01_leak.png, 02_gains.png, 03_importance.png, 04_deciles.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
R = HERE / "results"
INK, DIM, GRID, BG, BLUE, ORANGE, GRAY = "#f2f2f0", "#8a8a87", "#1d1d1d", "#0b0b0b", "#3987e5", "#d95926", "#9a9a96"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
    "axes.edgecolor": "#3a3a3a", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 13,
    "axes.titlelocation": "left", "axes.titlepad": 12,
})
NAMES = {"mean_violations": "average violations per past inspection", "zip": "ZIP code", "prior_fail_share": "share of past inspections failed",
         "facility": "facility type", "days_since_last": "days since last inspection", "last_violations": "violations last time",
         "prior_conditions_share": "share passed with conditions", "prior_fails": "number of past fails", "last_result": "last result",
         "month": "month", "days_since_canvass": "days since last routine visit", "risk": "city risk category",
         "prior_inspections": "number of past inspections", "years_known": "years in the data", "complaints_365": "complaint visits, past year"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / "charts" / name, dpi=150)
    plt.close(fig)


def main():
    (HERE / "charts").mkdir(exist_ok=True)
    m = json.loads((R / "metrics.json").read_text())
    rows = [("rule: failed last time,\nthen high risk", "rule: failed last time, then high risk", GRAY),
            ("gradient boosting", "gradient boosting", BLUE), ("logistic regression", "logistic regression", BLUE),
            ("lifetime fail share\n(peeks at the future)", "leaky: lifetime fail share (uses the future)", GRAY)]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, (label, key, color) in enumerate(rows):
        wrong = "future" in key
        ax.barh(i, m[key]["auc"], color=color, height=0.55, hatch="//" if wrong else None, edgecolor=BG)
        ax.text(m[key]["auc"] + 0.005, i, f"{m[key]['auc']:.3f}", va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0.5, 0.86)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUC on 2024-2026 routine inspections (0.5 = coin flip)")
    ax.set_title("Honest history gives a modest signal; peeking at the future fakes a strong one")
    save(fig, "01_leak.png")

    g = pd.read_csv(R / "gains.csv")
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = 100 * pd.concat([pd.Series([0.0]), g["share_inspected"]])
    for col, color, label in [("actual order", GRAY, "actual order"), ("logistic regression", BLUE, "risk order (model)"),
                              ("rule: failed last time, then high risk", ORANGE, "simple rule")]:
        y = 100 * pd.concat([pd.Series([0.0]), g[col]])
        ax.plot(x, y, color=color, linewidth=2, label=label)
    half = g.set_index("share_inspected").loc[0.5]
    ax.axvline(50, color=DIM, linewidth=1, linestyle="--")
    for col, color in [("actual order", GRAY), ("logistic regression", BLUE)]:
        ax.text(51, 100 * half[col] + (1.5 if color == BLUE else -4.5), f"{100 * half[col]:.0f}%", color=INK, fontsize=10)
    ax.set_xlabel("share of a two-month window's inspections done (%)")
    ax.set_ylabel("share of failures found (%)")
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    ax.set_title("Inspecting in risk order finds 62% of failures in the first half of the window, not 50%")
    save(fig, "02_gains.png")

    imp = pd.read_csv(R / "importance.csv").sort_values("auc_drop")
    imp = imp[imp["auc_drop"] > 0.001]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.barh([NAMES[f] for f in imp["feature"]], imp["auc_drop"], color=BLUE, height=0.6, xerr=imp["sd"], ecolor=DIM)
    for i, (v, sd) in enumerate(zip(imp["auc_drop"], imp["sd"])):
        ax.text(v + sd + 0.001, i, f"{v:.3f}", va="center", color=INK, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("drop in AUC when the feature is shuffled (gradient boosting, 2024-2026)")
    ax.set_title("A place's track record of violations matters most")
    save(fig, "03_importance.png")

    dcl = pd.read_csv(R / "deciles.csv")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(dcl["decile"], 100 * dcl["failed"], color=BLUE, width=0.65)
    for xx, v in zip(dcl["decile"], dcl["failed"]):
        ax.text(xx, 100 * v + 0.6, f"{100 * v:.0f}%", ha="center", color=INK, fontsize=9)
    overall = json.loads((R / "funnel.json").read_text())["fail rate test"]
    ax.axhline(100 * overall, color=DIM, linewidth=1, linestyle="--")
    ax.text(0.6, 100 * overall + 0.8, f"average {100 * overall:.0f}%", color=DIM, fontsize=9)
    ax.set_xticks(dcl["decile"], [f"{i}" for i in dcl["decile"]])
    ax.set_xlabel("predicted risk, tenths of 2024-2026 inspections (1 = lowest, 10 = highest)")
    ax.set_ylabel("failed (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("The riskiest tenth failed about three times as often as the safest tenth")
    save(fig, "04_deciles.png")
    print("charts written")


if __name__ == "__main__":
    main()
