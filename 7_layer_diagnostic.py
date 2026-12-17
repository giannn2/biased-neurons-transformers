"""
Diagnostica: i neuroni del layer 0 dominano l'attribuzione IG?

In GPT-2 medium l'82% dei biased neurons trovati sta nel layer 0 e quasi tutti sono condivisi
tra categorie. Ipotesi: alcuni neuroni del layer 0 hanno attribuzioni molto più grandi di
tutti gli altri; poiché la soglia del refining è relativa al MASSIMO del prompt (0,2 × max),
schiacciano sotto soglia i neuroni degli altri layer.

Lo script (pochi secondi, nessun modello caricato):
  1. per ogni prompt guarda in quale layer cade il massimo e quanto è più grande del massimo
     degli altri layer;
  2. rifà il refining ignorando il layer 0 (soglia relativa al massimo dei layer 1..L) e salva
     i neuroni in <rlt_dir>/kn_nol0/, utilizzabili con
        python 3_erase_gpt2.py --kn_subdir kn_nol0 --out_subdir erasing_nol0 ...

Limite: lo step 1 salva solo le attribuzioni >= 0,1 × max del prompt. Se il layer 0 domina,
dei neuroni degli altri layer si conservano solo quelli sopra quella soglia: i neuroni trovati
qui sono quindi un sottoinsieme di quelli che darebbe un nuovo run con soglia per layer.
"""
import argparse
import json
import os
from collections import Counter

import numpy as np

THRESHOLD_RATIO, MODE_RATIO_BAG, MIN_PROMPTS, MODE_RATIO_REL = 0.2, 0.7, 3, 0.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlt_dir", default="results/gpt2")
    ap.add_argument("--exclude_layers", type=int, nargs="*", default=[0])
    args = ap.parse_args()
    excl = set(args.exclude_layers)

    files = sorted(f for f in os.listdir(args.rlt_dir) if f.endswith(".rlt.jsonl"))
    out_dir = os.path.join(args.rlt_dir, "kn_nol0")
    os.makedirs(out_dir, exist_ok=True)

    n_prompts = argmax_excl = has_other = 0
    ratios, per_rel, layer_hist = [], {}, Counter()
    for fn in files:
        rel = fn.split(".")[0].split("-")[-1]
        kn_bags = []
        for line in open(os.path.join(args.rlt_dir, fn), encoding="utf-8"):
            if not line.strip():
                continue
            cnt = Counter()
            bag = json.loads(line)
            for _, res in bag:
                trip = res["ig_gold"]
                if not trip:
                    continue
                n_prompts += 1
                top = max(trip, key=lambda t: t[2])
                argmax_excl += top[0] in excl
                other = [t for t in trip if t[0] not in excl]
                if other:
                    has_other += 1
                    mx_o = max(t[2] for t in other)
                    if top[0] in excl and mx_o > 0:
                        ratios.append(top[2] / mx_o)
                    cnt.update({f"{t[0]}@{t[1]}" for t in other if t[2] >= mx_o * THRESHOLD_RATIO})
            thr = max(len(bag) * MODE_RATIO_BAG, MIN_PROMPTS)
            kb = [[int(x) for x in k.split("@")] for k, c in cnt.items() if c >= thr]
            kn_bags.append(kb)
            layer_hist.update(n[0] for n in kb)
        per_rel[rel] = kn_bags
        rc = Counter(f"{n[0]}@{n[1]}" for kb in kn_bags for n in kb)
        kn_rel = [[int(x) for x in k.split("@")] for k, c in rc.items() if c >= len(kn_bags) * MODE_RATIO_REL]
        json.dump(kn_bags, open(os.path.join(out_dir, f"kn_bag-{rel}.json"), "w"))
        json.dump(kn_rel, open(os.path.join(out_dir, f"kn_rel-{rel}.json"), "w"))

    sizes = [len(kb) for kbs in per_rel.values() for kb in kbs]
    lines = [f"# Diagnostica layer — {args.rlt_dir}\n",
             f"- Prompt analizzati: {n_prompts:,}",
             f"- Prompt con il massimo dell'attribuzione nei layer {sorted(excl)}: "
             f"{argmax_excl:,} ({100 * argmax_excl / max(n_prompts, 1):.0f}%)",
             f"- Prompt con almeno un neurone salvato in altri layer: {has_other:,} "
             f"({100 * has_other / max(n_prompts, 1):.0f}%)"]
    if ratios:
        lines.append(f"- Quando il massimo è nei layer esclusi, è in mediana {np.median(ratios):.1f} volte "
                     f"il massimo degli altri layer (90° percentile: {np.percentile(ratios, 90):.1f})")
    lines += ["\n## Refining senza i layer esclusi\n",
              f"- Neuroni per relazione: {np.mean(sizes):.2f} (relazioni con almeno un neurone: "
              f"{sum(s > 0 for s in sizes)}/{len(sizes)})",
              f"- Neuroni per layer: `{dict(sorted(layer_hist.items()))}`",
              f"- Salvati in `{out_dir}`"]
    out = "\n".join(lines) + "\n"
    open(os.path.join(args.rlt_dir, "layer_diagnostic.md"), "w").write(out)
    print(out)


if __name__ == "__main__":
    main()
