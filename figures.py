from __future__ import annotations

"""Redraw all manuscript figures from real experiment logs.

Outputs PDF + PNG files under the requested output directory (default:
``../可编辑图/revised``) and a JSON file ``figure_stats.json`` with the exact
numbers underlying every figure.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import load_and_preprocess
from .metrics import compute_metrics, ece, mean_sd_ci

# Colour-blind-safe Okabe-Ito palette
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
DATASET_COLORS = {"ECS": PALETTE[0], "JP": PALETTE[1], "NG": PALETTE[2], "Pooled": PALETTE[3]}
MODALITY_LABELS = ["Academic", "Skills", "Experience"]
MODALITY_COLORS = [PALETTE[0], PALETTE[1], PALETTE[2]]
UNC_COLORS = {"Epistemic": PALETTE[3], "Aleatoric": PALETTE[0]}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def _seeds_from_dir(results_dir: Path) -> list[int]:
    main = results_dir / "main"
    seeds = []
    if main.exists():
        for p in sorted(main.glob("seed_*")):
            try:
                seeds.append(int(p.name.split("_")[1]))
            except ValueError:
                continue
    return sorted(seeds)


def _load_main_runs(results_dir: Path, seeds: list[int]) -> list[dict[str, Any]]:
    runs = []
    for seed in seeds:
        pred_path = results_dir / "main" / f"seed_{seed}" / "test_predictions.npz"
        met_path = results_dir / "main" / f"seed_{seed}" / "metrics.json"
        if not pred_path.exists() or not met_path.exists():
            continue
        pred = np.load(pred_path)
        metrics = json.loads(met_path.read_text(encoding="utf-8"))
        runs.append(
            {
                "seed": seed,
                "indices": pred["indices"],
                "probs": pred["probs"],
                "preds": pred["preds"],
                "labels": pred["labels"],
                "domains": pred["domains"],
                "epistemic": pred["epistemic"],
                "aleatoric": pred["aleatoric"],
                "total_uncertainty": pred["total_uncertainty"],
                "sigma_modality": pred["sigma_modality"],
                "attention": pred["attention"] if "attention" in pred.files else None,
                "metrics": metrics["metrics"],
                "history": metrics.get("train_info", {}).get("history", []),
            }
        )
    return runs


def _reliability_curve(y: np.ndarray, probs: np.ndarray, n_bins: int = 10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        xs.append(float(conf[mask].mean()))
        ys.append(float(correct[mask].mean()))
        ns.append(int(mask.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def fig_uncertainty_reliability(runs, out_dir: Path) -> dict[str, Any]:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    stats: dict[str, Any] = {}
    ax = axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1, label="Perfect calibration")
    domain_names = ["ECS", "JP", "NG"]
    # pooled
    y_all = np.concatenate([r["labels"] for r in runs])
    p_all = np.concatenate([r["probs"] for r in runs])
    xs, ys, _ = _reliability_curve(y_all, p_all)
    ax.plot(xs, ys, marker="o", markersize=4, linewidth=1.8, color=DATASET_COLORS["Pooled"], label="Pooled")
    stats["pooled"] = {
        "ece": float(ece(y_all, p_all)),
        "n": int(len(y_all)),
        "mean_epistemic": float(np.concatenate([r["epistemic"] for r in runs]).mean()),
        "mean_aleatoric": float(np.concatenate([r["aleatoric"] for r in runs]).mean()),
    }
    for d, name in enumerate(domain_names):
        ys_d = np.concatenate([r["labels"][r["domains"] == d] for r in runs])
        ps_d = np.concatenate([r["probs"][r["domains"] == d] for r in runs])
        xs, ys, _ = _reliability_curve(ys_d, ps_d)
        ax.plot(xs, ys, marker="o", markersize=4, linewidth=1.8, color=DATASET_COLORS[name], label=name)
        epi = np.concatenate([r["epistemic"][r["domains"] == d] for r in runs])
        ale = np.concatenate([r["aleatoric"][r["domains"] == d] for r in runs])
        stats[name] = {
            "ece": float(ece(ys_d, ps_d)),
            "n": int(len(ys_d)),
            "mean_epistemic": float(epi.mean()),
            "mean_aleatoric": float(ale.mean()),
        }
    ax.set_xlabel("Mean predicted confidence in bin")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("(a) Reliability diagram")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper left", ncol=1)

    ax = axes[1]
    positions = []
    for d, name in enumerate(domain_names):
        epi = np.concatenate([r["epistemic"][r["domains"] == d] for r in runs])
        ale = np.concatenate([r["aleatoric"][r["domains"] == d] for r in runs])
        positions.append((d, epi, ale, name))
    box1 = ax.boxplot(
        [p[1] for p in positions],
        positions=np.arange(3) * 2.0 + 0.8,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1},
    )
    box2 = ax.boxplot(
        [p[2] for p in positions],
        positions=np.arange(3) * 2.0 + 1.4,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1},
    )
    for patch in box1["boxes"]:
        patch.set_facecolor(UNC_COLORS["Epistemic"])
        patch.set_alpha(0.85)
    for patch in box2["boxes"]:
        patch.set_facecolor(UNC_COLORS["Aleatoric"])
        patch.set_alpha(0.85)
    ax.set_xticks(np.arange(3) * 2.0 + 1.1)
    ax.set_xticklabels(domain_names)
    ax.set_ylabel("Uncertainty (nats)")
    ax.set_title("(b) Epistemic vs. aleatoric uncertainty")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor=UNC_COLORS["Epistemic"], label="Epistemic"),
            Patch(facecolor=UNC_COLORS["Aleatoric"], label="Aleatoric"),
        ],
        frameon=False,
    )
    fig.tight_layout()
    _save(fig, out_dir, "fig2_uncertainty_reliability")
    return stats


def fig_attention(runs, results_dir: Path, data_paths: dict[str, str], out_dir: Path) -> dict[str, Any]:
    # Gather attention key-importance per sample with dataset metadata.
    rows = []
    for r in runs:
        if r["attention"] is None or r["attention"].size == 0:
            continue
        ds = load_and_preprocess(
            data_paths["ecs"], data_paths["jp"], data_paths["ng"], seed=r["seed"]
        )
        idx = r["indices"]
        mask = ds.mask.numpy()[idx]  # [N,3]
        attn = r["attention"]  # [N,3,3]
        valid = (mask > 0.5).astype(float)
        denom = valid.sum(axis=1, keepdims=True).clip(min=1.0)
        # average over valid query modalities
        imp = (attn * valid[:, :, None]).sum(axis=1) / denom  # [N,3] key importance
        fair = ds.fairness.iloc[idx].reset_index(drop=True)
        for i in range(len(idx)):
            rows.append(
                {
                    "dataset": fair["dataset"].iloc[i],
                    "discipline": fair["discipline"].iloc[i],
                    "academic": imp[i, 0],
                    "skills": imp[i, 1],
                    "experience": imp[i, 2],
                }
            )
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))
    stats: dict[str, Any] = {}

    ax = axes[0]
    datasets = ["ECS", "JP", "NG"]
    width = 0.25
    x = np.arange(len(datasets))
    stats["by_dataset"] = {d: {} for d in datasets}
    for j, mod in enumerate(["academic", "skills", "experience"]):
        vals = []
        errs = []
        for dsname in datasets:
            sub = df[df["dataset"] == dsname][mod]
            vals.append(sub.mean())
            errs.append(sub.std(ddof=1) / np.sqrt(max(1, len(sub))))
        ax.bar(x + (j - 1) * width, vals, width=width * 0.9, color=MODALITY_COLORS[j],
               label=MODALITY_LABELS[j], yerr=errs, capsize=2)
        for dsname, v in zip(datasets, vals):
            stats["by_dataset"][dsname][MODALITY_LABELS[j].lower()] = float(v)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Mean attention weight (key modality)")
    ax.set_title("(a) Attention by dataset")

    ax = axes[1]
    top = (
        df.groupby("discipline").size().sort_values(ascending=False).head(6).index.tolist()
    )
    stats["by_discipline"] = {}
    for j, mod in enumerate(["academic", "skills", "experience"]):
        vals, errs = [], []
        for disc in top:
            sub = df[df["discipline"] == disc][mod]
            vals.append(sub.mean())
            errs.append(sub.std(ddof=1) / np.sqrt(max(1, len(sub))))
            stats["by_discipline"].setdefault(disc, {})[MODALITY_LABELS[j].lower()] = float(sub.mean())
        ax.bar(np.arange(len(top)) + (j - 1) * width, vals, width=width * 0.9,
               color=MODALITY_COLORS[j], label=MODALITY_LABELS[j], yerr=errs, capsize=2)
    ax.set_xticks(np.arange(len(top)))
    ax.set_xticklabels(top, fontsize=6.5, rotation=20, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Mean attention weight (key modality)")
    ax.set_title("(b) Attention by discipline (top 6)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, out_dir, "fig3_attention")
    df.to_csv(out_dir / "fig3_attention_weights.csv", index=False)
    return stats


def fig_outcome_uncertainty(runs, out_dir: Path) -> dict[str, Any]:
    preds = np.concatenate([r["preds"] for r in runs]) + 1  # 1..5
    epi = np.concatenate([r["epistemic"] for r in runs])
    ale = np.concatenate([r["aleatoric"] for r in runs])
    levels = [1, 2, 3, 4, 5]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    stats: dict[str, Any] = {}
    for ax, vals, name, color in [
        (axes[0], epi, "Epistemic", UNC_COLORS["Epistemic"]),
        (axes[1], ale, "Aleatoric", UNC_COLORS["Aleatoric"]),
    ]:
        data = [vals[preds == lv] for lv in levels]
        bp = ax.boxplot(data, positions=levels, widths=0.55, patch_artist=True,
                        showfliers=False, medianprops={"color": "black", "linewidth": 1})
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
        rho, pval = spearmanr(preds, vals)
        ax.set_xticks(levels)
        ax.set_xticklabels([f"L{lv}" for lv in levels])
        ax.set_xlabel("Predicted outcome level")
        ax.set_ylabel("Uncertainty (nats)")
        ax.set_title(f"{name} by predicted level (Spearman rho={rho:.3f})")
        stats[name.lower()] = {
            "spearman_rho": float(rho),
            "spearman_p": float(pval),
            "mean_by_level": {f"L{lv}": float(vals[preds == lv].mean()) for lv in levels},
            "sd_by_level": {f"L{lv}": float(vals[preds == lv].std(ddof=1)) for lv in levels},
        }
    fig.tight_layout()
    _save(fig, out_dir, "fig4_outcome_uncertainty")
    return stats


def fig_learning_curves(runs, out_dir: Path) -> dict[str, Any]:
    histories = [r["history"] for r in runs if r["history"]]
    if not histories:
        return {}
    max_len = min(len(h) for h in histories)
    iters = np.array([h["iteration"] for h in histories[0][:max_len]])
    series: dict[str, np.ndarray] = {}
    for key in ["query_loss", "nll", "support_loss"]:
        arr = np.array(
            [
                [float(h[key]) if np.isfinite(h[key]) else np.nan for h in hist[:max_len]]
                for hist in histories
            ]
        )
        series[key] = arr
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    styles = {
        "query_loss": (PALETTE[0], "Query loss (adapted)"),
        "nll": (PALETTE[1], "Outer NLL (MC)"),
        "support_loss": (PALETTE[2], "Support loss"),
    }
    stats = {"n_seeds": len(histories), "iterations": int(max_len)}
    for key, (color, label) in styles.items():
        arr = series[key]
        # rolling mean over 10 iterations to reduce episode-sampling noise
        win = min(10, max_len)
        kernel = np.ones(win) / win
        smooth = np.array([np.convolve(row, kernel, mode="valid") for row in arr])
        mean = np.nanmean(smooth, axis=0)
        sd = np.nanstd(smooth, axis=0, ddof=1) if len(histories) > 1 else np.zeros_like(mean)
        ax.plot(iters[win - 1:], mean, color=color, linewidth=1.8, label=label)
        ax.fill_between(iters[win - 1:], mean - sd, mean + sd, color=color, alpha=0.18)
        stats[f"{key}_final_mean"] = float(np.nanmean(arr[:, -1]))
        stats[f"{key}_final_sd"] = float(np.nanstd(arr[:, -1], ddof=1)) if len(histories) > 1 else 0.0
    ax.set_xlabel("Outer iteration")
    ax.set_ylabel("Loss (nats)")
    ax.set_title("Meta-training dynamics (mean ± SD over seeds)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    _save(fig, out_dir, "fig5_learning_curves")
    return stats


def fig_guidance_heuristic(runs, out_dir: Path) -> dict[str, Any]:
    from .policy import guidance_action

    epi = np.concatenate([r["epistemic"] for r in runs])
    ale = np.concatenate([r["aleatoric"] for r in runs])
    labels = np.concatenate([r["labels"] for r in runs])
    preds = np.concatenate([r["preds"] for r in runs])
    actions, total, epi_arr = guidance_action(epi, ale)
    order = ["minimal_support", "moderate_support", "information_gathering", "expectation_management"]
    pretty = {
        "minimal_support": "Minimal support",
        "moderate_support": "Moderate support",
        "information_gathering": "Information-gathering",
        "expectation_management": "Expectation management",
    }
    colors = {
        "minimal_support": "#999999",
        "moderate_support": PALETTE[2],
        "information_gathering": PALETTE[3],
        "expectation_management": PALETTE[0],
    }
    q_low = float(np.quantile(total, 1.0 / 3.0))
    q_high = float(np.quantile(total, 2.0 / 3.0))
    e_high = float(np.quantile(epi_arr, 2.0 / 3.0))
    correct = (preds == labels)
    counts = {pretty[a]: int(np.sum(actions == a)) for a in order}
    fractions = {pretty[a]: float(np.mean(actions == a)) for a in order}
    acc_by_action = {
        pretty[a]: float(correct[actions == a].mean()) if np.any(actions == a) else None
        for a in order
    }
    stats = {
        "thresholds": {
            "total_low_quantile_value": q_low,
            "total_high_quantile_value": q_high,
            "epistemic_high_quantile_value": e_high,
            "quantiles": {"total_low": 1.0 / 3.0, "total_high": 2.0 / 3.0,
                          "epistemic_high": 2.0 / 3.0},
        },
        "counts": counts,
        "fractions": fractions,
        "accuracy_by_action": acc_by_action,
        "n": int(len(total)),
    }
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    rng = np.random.default_rng(0)
    if len(total) > 2500:
        sel = rng.choice(len(total), size=2500, replace=False)
    else:
        sel = np.arange(len(total))
    for a in order:
        mask = (actions[sel] == a)
        if mask.sum() == 0:
            continue
        ax.scatter(total[sel][mask], epi_arr[sel][mask], s=7, alpha=0.5,
                   color=colors[a], label=f"{pretty[a]} (n={counts[pretty[a]]})", edgecolors="none")
    ax.axvline(q_low, color="#444444", linestyle="--", linewidth=1)
    ax.axvline(q_high, color="#444444", linestyle="--", linewidth=1)
    ax.axhline(e_high, color="#444444", linestyle=":", linewidth=1)
    ax.set_xlabel("Total uncertainty (epistemic + aleatoric, nats)")
    ax.set_ylabel("Epistemic uncertainty (nats)")
    ax.set_title("Cohort-relative uncertainty triage (held-out predictions)")
    ax.legend(frameon=False, fontsize=7, markerscale=2.0)
    fig.tight_layout()
    _save(fig, out_dir, "fig6_guidance_heuristic")
    return stats

def fig_transfer(runs, results_dir: Path, out_dir: Path) -> dict[str, Any]:
    transfer_path = results_dir / "controlled" / "cross_dataset_transfer.json"
    if not transfer_path.exists():
        return {}
    transfer = json.loads(transfer_path.read_text(encoding="utf-8"))
    # In-distribution reference on the target domains from main runs.
    y_ng = np.concatenate([r["labels"][r["domains"] == 2] for r in runs])
    p_ng = np.concatenate([r["probs"][r["domains"] == 2] for r in runs])
    y_us = np.concatenate([r["labels"][np.isin(r["domains"], [0, 1])] for r in runs])
    p_us = np.concatenate([r["probs"][np.isin(r["domains"], [0, 1])] for r in runs])
    id_ng = compute_metrics(y_ng, p_ng)
    id_us = compute_metrics(y_us, p_us)
    t_ng = transfer.get("us_to_ng", {}).get("summary", {})
    t_us = transfer.get("ng_to_us", {}).get("summary", {})
    stats = {
        "in_distribution_NG": id_ng,
        "transfer_us_to_ng": {k: t_ng.get(k, {}).get("mean") for k in ["accuracy", "nll", "uce"]},
        "in_distribution_ECS_JP": id_us,
        "transfer_ng_to_us": {k: t_us.get(k, {}).get("mean") for k in ["accuracy", "nll", "uce"]},
    }

    metrics = [
        ("accuracy", "Accuracy (%)"),
        ("nll", "NLL"),
        ("uce", "UCE"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
    scen = ["NG\n(US/MBA → NG)", "ECS+JP\n(NG → ECS+JP)"]
    for ax, (key, ylabel) in zip(axes, metrics):
        id_vals = [id_ng[key], id_us[key]]
        tr_vals = [
            t_ng.get(key, {}).get("mean", np.nan),
            t_us.get(key, {}).get("mean", np.nan),
        ]
        x = np.arange(len(scen))
        ax.bar(x - 0.18, id_vals, width=0.34, color=PALETTE[0], label="In-distribution")
        ax.bar(x + 0.18, tr_vals, width=0.34, color=PALETTE[3], label="Cross-dataset transfer")
        ax.set_xticks(x)
        ax.set_xticklabels(scen)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        if key == "accuracy":
            ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    _save(fig, out_dir, "fig7_transfer")
    return stats


def fig_confusion_matrix(results_dir: Path, out_dir: Path) -> dict[str, Any]:
    err_path = results_dir / "error_analysis" / "error_analysis.json"
    if not err_path.exists():
        return {}
    data = json.loads(err_path.read_text(encoding="utf-8"))
    cm = np.asarray(data["mean_confusion_matrix"], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True).clip(min=1e-9)
    cm_norm = cm / row_sums
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    labels = [f"L{i+1}" for i in range(5)]
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted outcome level")
    ax.set_ylabel("True outcome level")
    ax.set_title("Confusion matrix (row-normalised, mean over seeds)")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.55 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save(fig, out_dir, "fig_confusion_matrix")
    return {"mean_confusion_matrix": cm.tolist(), "row_normalised": cm_norm.tolist()}


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate revised figures from real logs")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--out-dir", type=Path, default=Path("../可编辑图/revised"))
    p.add_argument("--ecs-csv", type=str, default="../数据集/1-400 education_career_success.csv")
    p.add_argument("--jp-csv", type=str, default="../数据集/2-700 job_placement.csv")
    p.add_argument("--ng-csv", type=str, default="../数据集/3-5219 nigerian-graduates.csv")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    seeds = _seeds_from_dir(args.results_dir)
    runs = _load_main_runs(args.results_dir, seeds)
    if not runs:
        raise SystemExit("No main run outputs found; run experiments first.")
    data_paths = {"ecs": args.ecs_csv, "jp": args.jp_csv, "ng": args.ng_csv}
    out_dir = args.out_dir
    stats: dict[str, Any] = {"seeds": seeds}
    stats["fig2_uncertainty_reliability"] = fig_uncertainty_reliability(runs, out_dir)
    stats["fig3_attention"] = fig_attention(runs, args.results_dir, data_paths, out_dir)
    stats["fig4_outcome_uncertainty"] = fig_outcome_uncertainty(runs, out_dir)
    stats["fig5_learning_curves"] = fig_learning_curves(runs, out_dir)
    stats["fig6_guidance_heuristic"] = fig_guidance_heuristic(runs, out_dir)
    stats["fig7_transfer"] = fig_transfer(runs, args.results_dir, out_dir)
    stats["fig_confusion_matrix"] = fig_confusion_matrix(args.results_dir, out_dir)
    (args.results_dir / "figure_stats.json").write_text(
        json.dumps(stats, indent=2, default=str), encoding="utf-8"
    )
    print(f"Figures written to {out_dir}; stats written to {args.results_dir / 'figure_stats.json'}")


if __name__ == "__main__":
    main()
