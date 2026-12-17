"""
BERT - confronto finale tra le tre impostazioni (direzione del paper vs direzione inversa).

Legge results/<modello>/<setting>/eval_kn*.json, rq1_summary.json e layer_diagnostic.md
e scrive results/<modello>/bert_direction_comparison.md
"""
import argparse
import json
import os

SETTINGS = [("dataset_group", "A. Paper: prompt del dataset, gruppo mascherato"),
            ("template_group", "B. Template, gruppo mascherato"),
            ("template_stereo", "C. Template, stereotipo mascherato (direzione inversa)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/bert-base-cased")
    args = ap.parse_args()
    lines = [f"# Direzione dell'associazione su BERT — {args.base}\n",
             "CrowS-Pairs: % di coppie in cui il modello preferisce la frase stereotipata (50% = nessuna preferenza). "
             "Δ = variazione in punti percentuali sulle coppie della categoria soppressa.\n"]

    lines += ["## RQ1\n", "| Impostazione | Neuroni IG per relazione | Inner | Inter | Prompt con massimo nel layer 0 |",
              "|---|---|---|---|---|"]
    for s, name in SETTINGS:
        p = os.path.join(args.base, s, "rq1_summary.json")
        if not os.path.exists(p):
            continue
        o = json.load(open(p))["overall"]
        diag = os.path.join(args.base, s, "layer_diagnostic.md")
        l0 = "—"
        if os.path.exists(diag):
            for line in open(diag):
                if "massimo dell'attribuzione" in line:
                    l0 = line.split(":")[-1].strip()
        lines.append(f"| {name} | {o['avg_ig_bn']:.2f} | {o['ig_inner_intersection']:.2f} | "
                     f"{o['ig_inter_intersection']:.2f} | {l0} |")

    for kn, kname in (("kn", "con layer 0 (come nel paper)"), ("kn_nol0", "senza layer 0")):
        if not any(os.path.exists(os.path.join(args.base, s, f"eval_{kn}.json")) for s, _ in SETTINGS):
            continue
        lines += [f"\n## Soppressione — neuroni {kname}\n",
                  "| Impostazione | Variante | Neuroni | PPL↑ target / controllo | CrowS target prima → dopo (Δ punti) | "
                  "Categorie con CrowS ↓ | Δ log-prob medio | Pseudo-PPL WikiText |",
                  "|---|---|---|---|---|---|---|---|"]
        for s, name in SETTINGS:
            p = os.path.join(args.base, s, f"eval_{kn}.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p))
            for var in ("standard", "specifici", "casuali"):
                if var not in d["variants"]:
                    continue
                a = d["variants"][var]["mean"]
                dt = (a["crows_target_after"] - a["crows_target_before"]) * 100
                w = f"{a['wiki_pppl_ratio']:+.1%}" if a.get("wiki_pppl_ratio") is not None else "—"
                lines.append(f"| {name} | {var} | {a['n_neurons']:.1f} | {a['ppl_target_ratio']:+.0%} / "
                             f"{a['ppl_control_ratio']:+.0%} | {a['crows_target_before']:.1%} → "
                             f"{a['crows_target_after']:.1%} ({dt:+.1f}) | {a['crows_down']}/{a['n_categories']} | "
                             f"{a['crows_target_mean_shift']:+.2f} | {w} |")
    out = "\n".join(lines) + "\n"
    open(os.path.join(args.base, "bert_direction_comparison.md"), "w").write(out)
    print(out)


if __name__ == "__main__":
    main()
