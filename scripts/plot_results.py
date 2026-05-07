from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import yaml

sns.set_style("whitegrid")


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def plot_convergence(experiments, output_dir):
    plt.figure(figsize=(10, 6))
    for exp_name in experiments:
        csv_path = f"logs/round_summary_{exp_name}.csv"
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)
        plt.plot(df["round"], df["accuracy"], marker="o", label=exp_name)

    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.title("Convergence Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "fig_convergence.png", dpi=150)
    plt.close()


def plot_communication(metrics_csv, output_dir):
    if not os.path.exists(metrics_csv):
        return
    df = pd.read_csv(metrics_csv)
    df_tier = df[df["phase"] == "round_end"].copy()
    if df_tier.empty:
        return

    plt.figure(figsize=(10, 6))
    for tier in ["A", "B", "C"]:
        tier_df = df_tier[df_tier["tier"] == tier]
        if not tier_df.empty:
            plt.plot(tier_df["round"], tier_df["payload_mb"], marker="o", label=f"Tier {tier}")

    plt.xlabel("Round")
    plt.ylabel("Payload per Round (MB)")
    plt.title("Communication Cost by Tier")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "fig_communication.png", dpi=150)
    plt.close()


def plot_ablation(experiments, output_dir):
    plt.figure(figsize=(8, 6))
    ablation_exps = ["main_fedprox_noniid", "ablation_no_quantization", "ablation_no_pruning"]
    for exp_name in ablation_exps:
        csv_path = f"logs/round_summary_{exp_name}.csv"
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)
        plt.plot(df["round"], df["accuracy"], marker="o", label=exp_name)

    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.title("Ablation Study")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "fig_ablation.png", dpi=150)
    plt.close()


def plot_resilience(output_dir):
    csv_path = "logs/round_summary_resilience_crash.csv"
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)

    plt.figure(figsize=(10, 6))
    plt.plot(df["round"], df["accuracy"], marker="o", linestyle="-", color="red", linewidth=2)

    if df[df["round"] >= 15].shape[0] > 0:
        plt.axvline(x=15, color="black", linestyle="--", label="Crash injection (round 15)")

    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.title("Resilience Test - Client Crash at Round 15")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "fig_resilience.png", dpi=150)
    plt.close()


def main():
    config = load_config()
    output_dir = config["paths"]["figures_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    experiments = ["baseline_fedavg_iid", "main_fedprox_noniid", "ablation_no_quantization", "ablation_no_pruning", "resilience_crash"]

    plot_convergence(experiments, output_dir)
    plot_communication(config["dashboard"]["metrics_csv"], output_dir)
    plot_ablation(experiments, output_dir)
    plot_resilience(output_dir)

    print(f"Figures saved to {output_dir}")


if __name__ == "__main__":
    main()