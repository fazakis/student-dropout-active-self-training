from pathlib import Path
from decimal import Decimal
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from PIL import Image
from io import BytesIO

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["Portugal", "OULAD", "XuetangX"]
BUDGETS = {
    "Portugal": [10, 20, 40, 60],
    "OULAD": [10, 20, 40, 60],
    "XuetangX": [0.1, 0.25, 0.5, 1, 2],
}
LABEL = {"ST": "Self-training", "AL": "Active", "AL-ST": "Active+ST"}
COLORS = {"ST": "#e28c28", "AL": "#38956c", "AL-ST": "#9a4a9a"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
    }
)


def render(learner, filename):
    data = pd.read_csv(ROOT / "results/pooled_f1.csv")
    s = {
        (r.dataset, r.id, Decimal(str(r.budget))): dict(
            f1_dropout_mean=r.mean / 100, f1_dropout_std=r.std / 100
        )
        for r in data.itertuples()
    }
    fig, axes = plt.subplots(3, 2, figsize=(11.4, 7.25), sharex="row", sharey="row")
    for i, d in enumerate(DATASETS):
        budgets = BUDGETS[d]
        for j, rep in enumerate(["O", "D"]):
            ax = axes[i, j]
            pairs = [
                (k, learner, COLORS[k], m)
                for k, m in [("ST", "o"), ("AL", "s"), ("AL-ST", "D")]
            ]
            baseid = f"SUP__{learner}__{rep}"
            base_label = "Same learner and inputs, 100% supervised"
            for kind, l, color, mark in pairs:
                ident = f"{kind}__{l}__{rep}"
                rows = [s[d, ident, Decimal(str(b))] for b in budgets]
                y = [100 * float(r["f1_dropout_mean"]) for r in rows]
                sd = [100 * float(r["f1_dropout_std"]) for r in rows]
                art = ax.errorbar(
                    budgets,
                    y,
                    yerr=sd,
                    label=LABEL[kind],
                    color=color,
                    marker=mark,
                    markersize=3.6,
                    capsize=2,
                    lw=1.3,
                )
                assert np.array_equal(art.lines[0].get_ydata(), y)
                assert np.array_equal(art.lines[0].get_xdata(), budgets)
            baseline = 100 * float(s[d, baseid, Decimal(100)]["f1_dropout_mean"])
            line = ax.axhline(
                baseline, color="#333333", ls="--", lw=1.2, label=base_label
            )
            assert list(line.get_ydata()) == [baseline, baseline]
            ax.set_title(f"{d} · {rep}   |   100%: {baseline:.2f}", fontsize=8.4, pad=5)
            if d == "XuetangX":
                ax.set_xscale("log")
                ax.set_xlim(0.083, 2.4)
                ax.xaxis.set_minor_locator(ticker.NullLocator())
            else:
                ax.set_xlim(7, 63)
            ax.set_xticks(budgets, labels=[f"{b:g}" for b in budgets])
            ax.tick_params(labelsize=8)
            ax.grid(axis="y", alpha=0.18)
            if j == 0:
                ax.set_ylabel(
                    "Withdrawal F1 (%)" if d == "OULAD" else "Dropout F1 (%)",
                    fontsize=8.8,
                )
            ax.set_xlabel(
                "Training labels (%)" + (" · log scale" if d == "XuetangX" else ""),
                fontsize=8,
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.002),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )
    fig.subplots_adjust(
        left=0.066, right=0.995, top=0.955, bottom=0.13, wspace=0.14, hspace=0.68
    )
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=170)
    plt.close(fig)
    image = Image.open(buffer).convert("RGBA")
    canvas = Image.new("RGBA", (1923, 1225), "white")
    offset = canvas.width - image.width
    assert offset >= 0 and image.height == canvas.height
    canvas.paste(image, (offset, 0))
    canvas.paste((0, 0, 0, 0), (0, 395, offset, 735))
    path = ROOT / "generated" / filename
    path.parent.mkdir(exist_ok=True)
    canvas.save(path)
