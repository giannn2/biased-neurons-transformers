"""
Riepilogo RQ1 + RQ2 per GPT-2, nello stesso formato delle Tabelle 2-3 del paper,
con i test statistici usati in RQ2 (Wilcoxon, Cliff's delta, Spearman).

Uscita: <rlt_dir>/summary.md
"""
import argparse
import glob
import json
import os

import numpy as np


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlt_dir", default="results/gpt2")
    ap.add_argument("--model_name", default="gpt2")
    ap.add_argument("--erasing_subdir", default="erasing")
    args = ap.parse_args()

    lines = [f"# Riepilogo biased neurons — {args.model_name}\n"]
    rq1_path = os.path.join(args.rlt_dir, "rq1_summary.json")
    if os.path.exists(rq1_path):
        o = json.load(open(rq1_path))["overall"]
        lines += ["## RQ1 (formato Tabella 2)\n",
                  "| Model | Avg IG BN | Avg Base BN | IG Inner | IG Inter | Base Inner | Base Inter |",
                  "|---|---|---|---|---|---|---|",
                  f"| {args.model_name} | {o['avg_ig_bn']:.2f} | {o['avg_base_bn']:.2f} | "
                  f"{o['ig_inner_intersection']:.2f} | {o['ig_inter_intersection']:.2f} | "
                  f"{o['base_inner_intersection']:.2f} | {o['base_inter_intersection']:.2f} |",
                  f"\nNeuroni IG per layer: `{o['ig_neurons_per_layer']}`\n"]

    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(args.rlt_dir, args.erasing_subdir, "erasing_summary_*.json")))]
    if rows:
        lines += ["## RQ2 per categoria\n",
                  "| Cat. | #BN | PPL prima | PPL dopo | ↑ bias | ↑ ctrl | selettività | acc prima → dopo |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['relation']} | {r['num_kn_rel']} | {r['original_ppl']:.1f} | {r['erased_ppl']:.1f} | "
                         f"{r['ppl_increase_ratio']:+.2f} | {r['control_ppl_increase_ratio']:+.2f} | "
                         f"{r['selectivity']:+.2f} | {r['original_accuracy']:.2f} → {r['erased_accuracy']:.2f} |")
        bias = [r["ppl_increase_ratio"] for r in rows]
        ctrl = [r["control_ppl_increase_ratio"] for r in rows]
        lines += ["\n## RQ2 aggregato (formato Tabella 3)\n",
                  "| Model | Avg #BN | PPL ↑ (bias) | PPL ↑ (ctrl) |", "|---|---|---|---|",
                  f"| {args.model_name} | {np.mean([r['num_kn_rel'] for r in rows]):.2f} | "
                  f"{np.mean(bias):.2f} | {np.mean(ctrl):.2f} |",
                  f"\nMediane (meno sensibili agli outlier): PPL↑ bias {np.median(bias):.2f}, "
                  f"ctrl {np.median(ctrl):.2f}; categorie con bias↑ > ctrl↑: "
                  f"{sum(b > c for b, c in zip(bias, ctrl))}/{len(rows)}\n"]
        try:
            from scipy.stats import spearmanr, wilcoxon
            before = [r["original_ppl"] for r in rows]
            after = [r["erased_ppl"] for r in rows]
            stats = ["## Test statistici\n"]
            if len(rows) >= 5:
                w = wilcoxon(after, before)
                stats.append(f"- Wilcoxon (PPL prima vs dopo, per categoria, n={len(rows)}): W={w.statistic:.1f}, p={w.pvalue:.4g}")
            stats.append(f"- Cliff's Δ (dopo vs prima): {cliffs_delta(after, before):.3f}")
            if len(rows) >= 5:
                w3 = wilcoxon(bias, ctrl, alternative="greater")
                stats.append(f"- Selettività: Wilcoxon PPL↑ bias > PPL↑ ctrl (n={len(rows)}): "
                             f"W={w3.statistic:.1f}, p={w3.pvalue:.4g}")
            # test a livello di prompt: più potenza statistica
            pt_b, pt_a = [], []
            for p in glob.glob(os.path.join(args.rlt_dir, args.erasing_subdir, "per_prompt_*.json")):
                d = json.load(open(p))
                pt_b += d["target_nll_before"]
                pt_a += d["target_nll_after"]
            if pt_b:
                w2 = wilcoxon(pt_a, pt_b)
                stats.append(f"- Wilcoxon a livello di prompt (NLL target, n={len(pt_b)}): W={w2.statistic:.1f}, p={w2.pvalue:.4g}")
            if len(rows) >= 3 and len({r["num_kn_rel"] for r in rows}) > 1:
                rho, p = spearmanr([r["num_kn_rel"] for r in rows], bias)
                stats.append(f"- Spearman #neuroni vs PPL↑: ρ={rho:.3f}, p={p:.3g}")
            lines += stats
        except ImportError:
            lines.append("_scipy non installato: test statistici saltati_")

    out = "\n".join(lines) + "\n"
    name = "summary.md" if args.erasing_subdir == "erasing" else f"summary_{args.erasing_subdir}.md"
    with open(os.path.join(args.rlt_dir, name), "w") as fw:
        fw.write(out)
    print(out)


if __name__ == "__main__":
    main()
