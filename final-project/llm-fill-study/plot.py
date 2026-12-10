"""Build an English-language defence figure from the two registered comparisons."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path(__file__).resolve().parent / "outputs"


def main():
    data = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    windows = data["windows"]["additional"]
    labels = [r["cutoff"][:7] for r in windows] + ["Six-window mean"]
    comparisons = data["additional"]["contrasts"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    fig.subplots_adjust(left=.15, right=.98, top=.72, bottom=.18, wspace=.13)
    for ax, key, title, colour in zip(axes, ["generated_card", "embedding_assignment"],
            ["Generated card + original vs original", "Correct vs shuffled embedding assignment"],
            ["#15696a", "#31578c"]):
        c = comparisons[key]
        ax.axvline(0, color="#8b949a", linewidth=1)
        ax.scatter(c["per_window"], range(6), s=34, color=colour, zorder=3)
        lo, hi = c["ci97.5"]
        ax.hlines(6, lo, hi, color=colour, linewidth=2.6)
        ax.scatter(c["delta"], 6, marker="D", s=42, color=colour, zorder=3)
        ax.axhline(5.5, color="#bbc1c4", linewidth=.7)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-.00006, .00092)
        ax.xaxis.set_major_locator(MultipleLocator(.00025))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.5f}".rstrip("0").rstrip(".") or "0"))
        ax.set_xlabel("Change in nDCG@10")
        ax.grid(axis="x", color="#dce1e2", linewidth=.6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(7), labels)
    axes[0].set_ylim(6.6, -.6)
    fig.text(.015, .94, "Two controlled tests on six additional FAR-Trans windows", fontsize=17, weight="bold")
    fig.text(.015, .86, "85,878 warm customer-windows  ·  6,889 with a purchase  ·  30-day horizon", fontsize=11)
    fig.text(.015, .025, "Intervals on the means: 97.5% customer-cluster bootstrap; two primary comparisons.", fontsize=9)
    followup = json.loads((OUT / "card_controls.json").read_text(encoding="utf-8"))["summary"]
    with PdfPages(OUT / "defence_results.pdf") as pdf:
        pdf.savefig(fig)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 4.9))
        fig.subplots_adjust(left=.31, right=.89, top=.73, bottom=.19)
        arms = ["raw", "mask_template", "qwen", "shuffled", "identity"]
        labels = ["Original card", "Template on the same edited cards", "Qwen paraphrase",
                  "Shuffled paraphrases within category", "Unique asset ID as the second view"]
        for i, arm in enumerate(arms):
            value = followup["ndcg"][arm]
            colour = "#15696a" if arm == "qwen" else "#31578c"
            ax.scatter(value, i, s=65, color=colour, zorder=3)
            ax.annotate(f"{value:.6f}", (value, i), xytext=(9, 0), textcoords="offset points", va="center")
        ax.set_xlim(.0445, .0489)
        ax.set_ylim(4.7, -.55)
        ax.set_yticks(range(len(arms)), labels)
        ax.xaxis.set_major_locator(MultipleLocator(.001))
        ax.set_xlabel("nDCG@10 across warm customers")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#dce1e2", linewidth=.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        fig.text(.025, .93, "Do the words need to match the asset?", fontsize=17, weight="bold")
        fig.text(.025, .84, "Six further windows  ·  74,810 warm customer-windows  ·  fixed TF-IDF ranker", fontsize=11)
        fig.text(.025, .035, "Qwen improves on the template. An asset ID gives a larger gain by rewarding repeat purchases.",
                 fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
