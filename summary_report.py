from __future__ import annotations

"""Compile all experiment logs into a human-readable markdown summary."""

import argparse
import json
from pathlib import Path


def _fmt(v, digits=2):
    if isinstance(v, dict) and "mean" in v:
        return f"{v['mean']:.{digits}f} ± {v.get('sd', 0):.{digits}f}"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    r = args.results_dir
    lines = ["# Experiment results summary", ""]

    main_path = r / "main" / "summary.json"
    if main_path.exists():
        s = json.loads(main_path.read_text())
        lines += ["## MLMUQ main results (5 seeds)", "", "| Split | Acc | Macro F1 | NLL | Brier | ECE | UCE | Epistemic | Aleatoric |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for split in ["pooled", "ECS", "JP", "NG"]:
            if split in s:
                d = s[split]
                lines.append(f"| {split} | " + " | ".join(
                    _fmt(d.get(k, {})) for k in ["accuracy", "macro_f1", "nll", "brier", "ece", "uce", "epistemic_mean", "aleatoric_mean"]
                ) + " |")
        lines.append("")

    base_path = r / "baselines" / "summary.json"
    if base_path.exists():
        s = json.loads(base_path.read_text())
        lines += ["## Baselines (5 seeds, pooled test)", "", "| Method | Acc | Macro F1 | NLL | Brier | ECE | UCE |",
                  "|---|---|---|---|---|---|---|"]
        for m, d in s.items():
            lines.append(f"| {m} | " + " | ".join(
                _fmt(d.get(k, {})) for k in ["accuracy", "macro_f1", "nll", "brier", "ece", "uce"]
            ) + " |")
        lines.append("")

    t1 = r / "stats" / "table1_summary.csv"
    if t1.exists():
        lines += ["## Table 1 summary CSV", "", t1.read_text(), ""]

    abl_path = r / "ablations" / "summary.json"
    if abl_path.exists():
        s = json.loads(abl_path.read_text())
        lines += ["## Ablations (5 seeds)", ""]
        for variant, entry in s.items():
            lines.append(f"### {variant}")
            for split in ["pooled", "ECS", "JP", "NG"]:
                if split in entry:
                    d = entry[split]
                    lines.append(f"- {split}: Acc {_fmt(d.get('accuracy', {}))}, Macro F1 {_fmt(d.get('macro_f1', {}))}, NLL {_fmt(d.get('nll', {}))}, UCE {_fmt(d.get('uce', {}))}")
            lines.append("")

    for name in ["coverage", "label_noise", "missing_modality", "cross_dataset_transfer"]:
        p = r / "controlled" / f"{name}.json"
        if p.exists():
            lines += [f"## Controlled: {name}", "", "```json", p.read_text()[:6000], "```", ""]

    fair = r / "fairness" / "fairness_audit_summary.csv"
    if fair.exists():
        lines += ["## Fairness summary (first 80 lines)", "", "```csv", "\n".join(fair.read_text().splitlines()[:80]), "```", ""]

    err = r / "error_analysis" / "per_class_summary.csv"
    if err.exists():
        lines += ["## Per-class summary", "", "```csv", err.read_text(), "```", ""]

    pt = r / "stats" / "paired_tests.json"
    if pt.exists():
        lines += ["## Paired tests (pooled vs baselines)", "", "```json", pt.read_text()[:12000], "```", ""]

    text = "\n".join(lines)
    out = args.out or (r / "RESULTS_SUMMARY.md")
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out} ({len(text)} chars)")


if __name__ == "__main__":
    main()
