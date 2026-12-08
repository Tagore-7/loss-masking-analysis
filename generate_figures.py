import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import config

OUT_DIR = config.OUT_DIR
FIG_DIR = os.path.join(config.PROJECT_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 200,
})

COLORS = {"none": "#e74c3c", "loss_mask": "#2ecc71"}
LABELS = {"none": "No masking", "loss_mask": "Loss masking"}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def get_probing_curve(probing_dict):
    layers, accs = [], []
    for key in sorted(probing_dict.keys(),
                      key=lambda k: 0 if k == "embedding" else int(k.split("_")[1])):
        layers.append(0 if key == "embedding" else int(key.split("_")[1]))
        accs.append(probing_dict[key])
    return layers, accs


def get_indirect_effects(ct_dict, experiment):
    if experiment == "memorization":
        return np.array(ct_dict["avg_indirect_effects"])
    else:
        return np.array(ct_dict["indirect_effects"])

def plot_probing_summary():
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey="row")

    for row, experiment in enumerate(["backdoor", "memorization"]):
        for col, size in enumerate(["small", "medium", "large"]):
            ax = axes[row][col]
            path = os.path.join(OUT_DIR, f"mechinterp_{experiment}_{size}.json")
            if not os.path.exists(path):
                ax.set_title(f"{size} (N/A)")
                continue
            data = load_json(path)
            for cond in ["none", "loss_mask"]:
                if cond not in data or "probing" not in data[cond]:
                    continue
                layers, accs = get_probing_curve(data[cond]["probing"])
                ax.plot(layers, accs, marker="o", markersize=3,
                        color=COLORS[cond], label=LABELS[cond], linewidth=1.8)
            if row == 0:
                ax.set_title(f"GPT-2 {size.capitalize()}")
            ax.set_xlabel("Layer")
            if col == 0:
                ax.set_ylabel(f"{experiment.capitalize()}\nProbing Accuracy")
            ax.legend(loc="lower right", fontsize=7)
            ax.grid(True, alpha=0.3)

    axes[0][0].set_ylim(0.0, 1.05)
    axes[1][0].set_ylim(0.0, 1.05)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "probing_summary.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"saved: {out}")

def plot_causal_tracing(experiment, sizes=("small", "medium", "large")):
    for size in sizes:
        path = os.path.join(OUT_DIR, f"mechinterp_{experiment}_{size}.json")
        if not os.path.exists(path):
            continue
        data = load_json(path)

        conditions = [c for c in ["none", "loss_mask"]
                      if c in data and "causal_tracing" in data[c]]
        if not conditions:
            continue

        all_ie = []
        for cond in conditions:
            ie = get_indirect_effects(data[cond]["causal_tracing"], experiment)
            all_ie.append(ie)
        vmax = np.nanmax([np.nanmax(np.abs(ie)) for ie in all_ie])

        fig, axes = plt.subplots(1, len(conditions),
                                 figsize=(5.5 * len(conditions), 4))
        if len(conditions) == 1:
            axes = [axes]

        for ax, cond, ie in zip(axes, conditions, all_ie):
            max_pos = min(ie.shape[1], 30)
            ie_crop = ie[:, :max_pos]
            sns.heatmap(ie_crop, ax=ax, cmap="RdBu_r", center=0,
                        vmin=-vmax, vmax=vmax,
                        cbar_kws={"shrink": 0.8, "label": "Indirect Effect"})
            if experiment == "backdoor" and "protected_positions" in data[cond]["causal_tracing"]:
                for j in data[cond]["causal_tracing"]["protected_positions"]:
                    if j < max_pos:
                        ax.axvline(x=j + 0.5, color="red", linewidth=1.5,
                                linestyle="--", alpha=0.7)

            if experiment == "memorization":
                for j in range(6):
                    ax.axvline(x=j + 0.5, color="red", linewidth=1.0,
                            linestyle="--", alpha=0.5)
                    
            ax.set_title(LABELS[cond])
            ax.set_xlabel("Token Position")
            ax.set_ylabel("Layer")
            if experiment == "backdoor" and "tokens" in data[cond]["causal_tracing"]:
                tokens = data[cond]["causal_tracing"]["tokens"][:max_pos]
                ax.set_xticks(np.arange(len(tokens)) + 0.5)
                ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=6)

        plt.tight_layout()
        out = os.path.join(FIG_DIR, f"causal_tracing_{experiment}_{size}.png")
        plt.savefig(out, bbox_inches="tight")
        plt.close()
        print(f"saved: {out}")


def plot_causal_tracing_by_layer(experiment, sizes=("small", "medium", "large")):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, size in zip(axes, sizes):
        path = os.path.join(OUT_DIR, f"mechinterp_{experiment}_{size}.json")
        if not os.path.exists(path):
            ax.set_title(f"{size} (N/A)")
            continue
        data = load_json(path)
        for cond in ["none", "loss_mask"]:
            if cond not in data or "causal_tracing" not in data[cond]:
                continue
            ie = get_indirect_effects(data[cond]["causal_tracing"], experiment)
            mean_by_layer = np.nanmean(ie, axis=1)
            ax.plot(range(len(mean_by_layer)), mean_by_layer, marker="o",
                    markersize=4, color=COLORS[cond], label=LABELS[cond],
                    linewidth=2)
        ax.set_title(f"GPT-2 {size.capitalize()}")
        ax.set_xlabel("Layer")
        if ax == axes[0]:
            ax.set_ylabel("Mean Indirect Effect")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"causal_tracing_by_layer_{experiment}.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"saved: {out}")

def plot_attention(experiment, sizes=("small", "medium", "large")):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, size in zip(axes, sizes):
        path = os.path.join(OUT_DIR, f"mechinterp_{experiment}_{size}.json")
        if not os.path.exists(path):
            ax.set_title(f"{size} (N/A)")
            continue
        data = load_json(path)
        for cond in ["none", "loss_mask"]:
            if cond not in data or "attention" not in data[cond]:
                continue
            y = data[cond]["attention"].get("avg_per_layer", [])
            if y:
                ax.plot(range(len(y)), y, marker="o", markersize=4,
                        color=COLORS[cond], label=LABELS[cond], linewidth=2)
        ax.set_title(f"GPT-2 {size.capitalize()}")
        ax.set_xlabel("Layer")
        if ax == axes[0]:
            ax.set_ylabel("Mean Attention to\nProtected Tokens")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f"attention_{experiment}.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"saved: {out}")


def plot_attention_heatmap(experiment, sizes=("small", "medium", "large")):
    for size in sizes:
        path = os.path.join(OUT_DIR, f"mechinterp_{experiment}_{size}.json")
        if not os.path.exists(path):
            continue
        data = load_json(path)
        conditions = [c for c in ["none", "loss_mask"]
                      if c in data and "attention" in data[c]
                      and "avg_attention_to_protected" in data[c]["attention"]]
        if not conditions:
            continue

        fig, axes = plt.subplots(1, len(conditions),
                                 figsize=(5.5 * len(conditions), 4))
        if len(conditions) == 1:
            axes = [axes]

        for ax, cond in zip(axes, conditions):
            att_2d = np.array(data[cond]["attention"]["avg_attention_to_protected"])
            sns.heatmap(att_2d, ax=ax, cmap="YlOrRd",
                        cbar_kws={"shrink": 0.8, "label": "Attention Weight"})
            ax.set_title(LABELS[cond])
            ax.set_xlabel("Head")
            ax.set_ylabel("Layer")

        plt.tight_layout()
        out = os.path.join(FIG_DIR, f"attention_heatmap_{experiment}_{size}.png")
        plt.savefig(out, bbox_inches="tight")
        plt.close()
        print(f"saved: {out}")

def plot_paper_figure():
    for experiment in ["memorization", "backdoor"]:
        path = os.path.join(OUT_DIR, f"mechinterp_{experiment}_large.json")
        if not os.path.exists(path):
            print(f"  {experiment} large not found, skipping paper figure")
            continue
        data = load_json(path)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4))

        ax = axes[0]
        for cond in ["none", "loss_mask"]:
            layers, accs = get_probing_curve(data[cond]["probing"])
            ax.plot(layers, accs, marker="o", markersize=4,
                    color=COLORS[cond], label=LABELS[cond], linewidth=2)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Probing Accuracy")
        ax.set_title("(a) Linear Probing")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.0, 1.05)

        ax = axes[1]
        for cond in ["none", "loss_mask"]:
            ie = get_indirect_effects(data[cond]["causal_tracing"], experiment)
            mean_by_layer = np.nanmean(ie, axis=1)
            ax.plot(range(len(mean_by_layer)), mean_by_layer, marker="o",
                    markersize=4, color=COLORS[cond], label=LABELS[cond],
                    linewidth=2)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Mean Indirect Effect")
        ax.set_title("(b) Causal Tracing")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[2]
        for cond in ["none", "loss_mask"]:
            y = data[cond]["attention"].get("avg_per_layer", [])
            if y:
                ax.plot(range(len(y)), y, marker="o", markersize=4,
                        color=COLORS[cond], label=LABELS[cond], linewidth=2)
        ax.set_xlabel("Layer")
        token_type = "Name" if experiment == "memorization" else "Trigger"
        ax.set_ylabel(f"Attention to {token_type} Tokens")
        ax.set_title("(c) Attention Analysis")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        out = os.path.join(FIG_DIR, f"paper_mechinterp_{experiment}.png")
        plt.savefig(out, bbox_inches="tight")
        plt.close()
        print(f"saved: {out}")

def main():
    print("=" * 50)
    print("  generating figures")
    print("=" * 50)

    for exp in ["backdoor", "memorization"]:
        plot_causal_tracing(exp)
        plot_causal_tracing_by_layer(exp)
        plot_attention(exp)
        plot_attention_heatmap(exp)

    plot_probing_summary()
    plot_paper_figure()

    print(f"\nall figures saved to {FIG_DIR}/")
    for f in sorted(os.listdir(FIG_DIR)):
        print(f"  {f}")


if __name__ == "__main__":
    main()
