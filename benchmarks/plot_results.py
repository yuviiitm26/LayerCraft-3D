"""Generate publication-grade dark-mode benchmark charts for README & LinkedIn."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_benchmark_charts(summary_json: str | Path, output_dir: str | Path) -> None:
    data = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_summary = pd.DataFrame(data.get("summary", []))
    df_stages = pd.DataFrame(data.get("stages", []))

    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
            "grid.color": "#21262d",
        }
    )

    # Chart 1: Stage Latency & Peak VRAM Breakdown
    if not df_stages.empty:
        agg = (
            df_stages.groupby("pipeline_stage", sort=False)
            .agg({"latency_sec": "mean", "peak_vram_mb": "mean"})
            .reset_index()
        )
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
        y = np.arange(len(agg))

        ax1.barh(y, agg["latency_sec"], color="#58a6ff", edgecolor="#79c0ff", height=0.58)
        ax1.set_yticks(y)
        ax1.set_yticklabels(agg["pipeline_stage"])
        ax1.invert_yaxis()
        ax1.set_xlabel("Mean Latency (seconds)")
        ax1.set_title("Per-Stage Inference Latency", fontweight="bold")
        ax1.grid(axis="x", linestyle="--", alpha=0.5)
        for i, v in enumerate(agg["latency_sec"]):
            ax1.text(v + 0.05, i, f"{v:.2f}s", va="center", fontsize=9)

        ax2.barh(y, agg["peak_vram_mb"] / 1024.0, color="#bc8cff", edgecolor="#d2a8ff", height=0.58)
        ax2.set_yticks(y)
        ax2.set_yticklabels([""] * len(agg))
        ax2.invert_yaxis()
        ax2.set_xlabel("Peak GPU VRAM (GB)")
        ax2.set_title("Sequential Peak VRAM Profile", fontweight="bold")
        ax2.grid(axis="x", linestyle="--", alpha=0.5)
        for i, v in enumerate(agg["peak_vram_mb"] / 1024.0):
            ax2.text(v + 0.05, i, f"{v:.2f} GB", va="center", fontsize=9)

        fig.suptitle("LayerCraft 3D — Hardware Efficiency Breakdown", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "benchmark_latency_vram.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    # Chart 2: Paradigm Comparison (Reconstruction PSNR & SSIM across domains)
    if not df_summary.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
        paradigms = df_summary["paradigm"].unique()
        samples = df_summary["sample_id"].unique()
        x = np.arange(len(samples))
        width = 0.72 / max(1, len(paradigms))
        palette = ["#3fb950", "#f78166", "#58a6ff", "#d29922"]

        for p_idx, paradigm in enumerate(paradigms):
            sub = df_summary[df_summary["paradigm"] == paradigm].set_index("sample_id")
            psnr_vals = [float(sub.loc[s, "reconstruction_psnr_db"]) if s in sub.index else 0.0 for s in samples]
            ssim_vals = [float(sub.loc[s, "reconstruction_ssim"]) if s in sub.index else 0.0 for s in samples]
            offset = (p_idx - (len(paradigms) - 1) / 2.0) * width
            color = palette[p_idx % len(palette)]
            ax1.bar(x + offset, psnr_vals, width=width, label=paradigm, color=color)
            ax2.bar(x + offset, ssim_vals, width=width, label=paradigm, color=color)

        for ax, ylabel, title in [
            (ax1, "PSNR (dB) — Higher is Better", "Reconstruction Fidelity (PSNR)"),
            (ax2, "SSIM [0–1] — Higher is Better", "Structural Similarity (SSIM)"),
        ]:
            ax.set_xticks(x)
            ax.set_xticklabels(samples, rotation=15)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.5)
            ax.legend(frameon=False, fontsize=8)

        fig.suptitle("Modular Pipeline vs. End-to-End Decomposition", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "benchmark_quality_comparison.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot LayerCraft 3D benchmark results.")
    parser.add_argument("--input", default="benchmark_results/summary.json")
    parser.add_argument("--output-dir", default="assets")
    args = parser.parse_args()
    plot_benchmark_charts(args.input, args.output_dir)
    print(f"Charts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
