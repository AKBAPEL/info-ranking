"""Render the methods comparison table and figure for the report and defense."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path(".")
    methods = pd.read_csv(root / "report" / "methods.csv", sep=";")
    methods["delta"] = methods["dev_ndcg"] - methods.loc[0, "dev_ndcg"]
    complete = methods.dropna(subset=["dev_ndcg"]).copy()

    lines = ["| # | Метод | dev nDCG@10 | Δ к BM25F | Стоимость | Комментарий |",
             "|---:|---|---:|---:|---|---|"]
    for _, row in methods.iterrows():
        metric = "—" if pd.isna(row["dev_ndcg"]) else f"{row['dev_ndcg']:.6f}"
        delta = "—" if pd.isna(row["delta"]) else f"{row['delta']:+.6f}"
        lines.append(f"| {int(row['stage'])} | {row['method']} | {metric} | {delta} | "
                     f"{row['cost']} | {row['note']} |")
    table = "\n".join(lines)
    (root / "report").mkdir(exist_ok=True)
    (root / "report" / "methods_table.md").write_text(table + "\n")
    print(table)

    figures = root / "report" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(10, 6))
    colors = ["#9aa7b4" if row["stage"] <= 5 else "#4f7cac" if row["stage"] <= 9
              else "#1f4e79" for _, row in complete.iterrows()]
    bars = axis.barh([f"{int(r.stage)}. {r.method}" for r in complete.itertuples()],
                     complete["dev_ndcg"], color=colors)
    axis.axvline(0.64, color="#b23a48", linestyle="--", linewidth=1.2,
                 label="цель 0.64")
    axis.axvline(complete.loc[0, "dev_ndcg"], color="black", linestyle=":",
                 linewidth=1.0, label="BM25F")
    axis.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    axis.set_xlim(0.55, max(0.66, complete["dev_ndcg"].max() + 0.01))
    axis.set_xlabel("dev nDCG@10")
    axis.set_title("Сравнение методов на фиксированном dev")
    axis.legend(loc="lower right")
    axis.grid(axis="x", alpha=0.25)
    axis.invert_yaxis()
    fig.tight_layout()
    fig.savefig(figures / "methods.png", dpi=170)
    plt.close(fig)
    print(f"\nSaved {figures / 'methods.png'}")


if __name__ == "__main__":
    main()
