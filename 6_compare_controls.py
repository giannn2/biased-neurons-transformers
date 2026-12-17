"""
Confronto tra le varianti di soppressione (RQ2) e i controlli.

Legge le sottocartelle di <rlt_dir> prodotte da 3_erase_gpt2.py e scrive
<rlt_dir>/controls_summary.md con:
  1. una tabella riassuntiva per variante (neuroni soppressi, PPL↑ target e controllo);
  2. biased neurons vs neuroni casuali (stessi layer, stesso numero), per categoria,
     con Wilcoxon appaiato sulle 9 categorie;
  3. sensibilità alla soglia --max_categories.
"""
import argparse
import glob
import json
import os

import numpy as np

VARIANTS = [
    ("erasing", "Standard (top-20)"),
    ("erasing_random", "Casuali, abbinati allo standard"),
    ("erasing_specific_k2", "Specifici, ≤ 2 categorie"),
    ("erasing_specific", "Specifici, ≤ 3 categorie"),
    ("erasing_specific_k4", "Specifici, ≤ 4 categorie"),
    ("erasing_specific_k5", "Specifici, ≤ 5 categorie"),
    ("erasing_specific_random", "Casuali, abbinati a ≤ 3 categorie"),
]
PAIRS = [("erasing", "erasing_random", "Standard"),
         ("erasing_specific", "erasing_specific_random", "Specifici (≤ 3 categorie)")]


def load(rlt_dir, sub):
    rows = {}
    for p in glob.glob(os.path.join(rlt_dir, sub, "erasing_summary_*.json")):
        r = json.load(open(p))
        rows[r["relation"]] = r
    return rows


def pct(x):
    return f"{x * 100:+.0f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlt_dir", default="results/gpt2")
    args = ap.parse_args()

    data = {sub: load(args.rlt_dir, sub) for sub, _ in VARIANTS}
    lines = ["# Controlli sulla soppressione dei biased neurons\n",
             "## Riepilogo per variante\n",
             "| Variante | Neuroni soppressi (media) | PPL↑ target | PPL↑ controllo | Categorie con target > controllo |",
             "|---|---|---|---|---|"]
    for sub, name in VARIANTS:
        rows = data[sub]
        if not rows:
            continue
        t = [r["ppl_increase_ratio"] for r in rows.values()]
        c = [r["control_ppl_increase_ratio"] for r in rows.values()]
        n = [r["num_kn_rel"] for r in rows.values()]
        lines.append(f"| {name} | {np.mean(n):.1f} | {pct(np.mean(t))} (mediana {pct(np.median(t))}) | "
                     f"{pct(np.mean(c))} | {sum(a > b for a, b in zip(t, c))}/{len(rows)} |")

    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None

    for biased, rand, label in PAIRS:
        B, R = data[biased], data[rand]
        cats = sorted(set(B) & set(R))
        if not cats:
            continue
        lines += [f"\n## Biased neurons vs neuroni casuali — {label}\n",
                  "Stesso numero di neuroni per categoria, presi dagli stessi layer, esclusi tutti i "
                  "biased neurons; media su più seed.\n",
                  "| Cat. | #neuroni | PPL↑ target, biased | PPL↑ target, casuali | PPL↑ controllo, biased | PPL↑ controllo, casuali |",
                  "|---|---|---|---|---|---|"]
        for k in cats:
            lines.append(f"| {k} | {B[k]['num_kn_rel']} | {pct(B[k]['ppl_increase_ratio'])} | "
                         f"{pct(R[k]['ppl_increase_ratio'])} | {pct(B[k]['control_ppl_increase_ratio'])} | "
                         f"{pct(R[k]['control_ppl_increase_ratio'])} |")
        bt = [B[k]["ppl_increase_ratio"] for k in cats]
        rt = [R[k]["ppl_increase_ratio"] for k in cats]
        lines.append(f"\nMedia PPL↑ target: biased {pct(np.mean(bt))}, casuali {pct(np.mean(rt))}; "
                     f"biased > casuali in {sum(a > b for a, b in zip(bt, rt))}/{len(cats)} categorie.")
        if wilcoxon and len(cats) >= 5:
            w = wilcoxon(bt, rt, alternative="greater")
            lines.append(f"Wilcoxon biased > casuali (n={len(cats)}): W={w.statistic:.1f}, p={w.pvalue:.3g}")

    ks = [("erasing_specific_k2", 2), ("erasing_specific", 3), ("erasing_specific_k4", 4), ("erasing_specific_k5", 5)]
    if sum(bool(data[s]) for s, _ in ks) >= 2:
        cats = sorted(set().union(*[set(data[s]) for s, _ in ks if data[s]]))
        lines += ["\n## Sensibilità alla soglia (PPL↑ target / controllo per categoria)\n",
                  "| Cat. | " + " | ".join(f"≤ {k} cat." for s, k in ks if data[s]) + " |",
                  "|---|" + "---|" * sum(bool(data[s]) for s, _ in ks)]
        for c in cats:
            cells = []
            for s, _ in ks:
                if data[s]:
                    r = data[s].get(c)
                    cells.append(f"{pct(r['ppl_increase_ratio'])} / {pct(r['control_ppl_increase_ratio'])} ({r['num_kn_rel']})"
                                 if r else "—")
            lines.append(f"| {c} | " + " | ".join(cells) + " |")
        lines.append("\nTra parentesi il numero di neuroni soppressi.")

    out = "\n".join(lines) + "\n"
    with open(os.path.join(args.rlt_dir, "controls_summary.md"), "w") as f:
        f.write(out)
    print(out)


if __name__ == "__main__":
    main()
