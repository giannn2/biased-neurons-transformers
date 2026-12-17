"""
RQ1 - Step 2: refining dei neuroni e statistiche RQ1.

Replica la logica di src/2_get_kn.py e src/2_analyze_kn.py:
  - per prompt: neuroni con score >= 0.2 * max  (threshold_ratio)
  - per bag (biased relation, 10 prompt): neuroni presenti in >= max(0.7*n, 3) prompt
  - per categoria (kn_rel): neuroni presenti in >= 10% delle bag
  - stesso procedimento per la baseline (attivazioni grezze)
  - intersezione "inner": media dei neuroni condivisi tra coppie di bag della stessa
    categoria; "inter": tra bag di categorie diverse (100 campioni casuali per bag)

Nota: nell'originale il ciclo che adatta mode_ratio_bag (per avere 2–5 neuroni/bag)
modifica una variabile locale e quindi non ha effetto: il valore usato resta 0.7.
Di default replichiamo il comportamento effettivo (confrontabilità con i numeri BERT);
con --adaptive si applica l'adattamento come descritto in Dai et al.
"""
import argparse
import json
import os
import random
from collections import Counter

import numpy as np

THRESHOLD_RATIO = 0.2
MODE_RATIO_BAG = 0.7
MODE_RATIO_REL = 0.1
MIN_PROMPTS = 3


def key(n):
    return f"{n[0]}@{n[1]}"


def unkey(s):
    return [int(x) for x in s.split("@")]


def bag_neurons(rlts_bag, metric, mode_ratio):
    cnt = Counter()
    for _, res in rlts_bag:
        trip = res[metric]
        if not trip:
            continue
        mx = max(t[2] for t in trip)
        cnt.update({key(t) for t in trip if t[2] >= mx * THRESHOLD_RATIO})
    thr = max(len(rlts_bag) * mode_ratio, MIN_PROMPTS)
    return [unkey(k) for k, c in cnt.items() if c >= thr]


def analyse_rel(rlts, metric, adaptive):
    ratio = MODE_RATIO_BAG
    for _ in range(6 if adaptive else 1):
        kn_bags = [bag_neurons(b, metric, ratio) for b in rlts]
        avg = float(np.mean([len(k) for k in kn_bags])) if kn_bags else 0.0
        if not adaptive or 2 <= avg <= 5:
            break
        ratio += -0.05 if avg < 2 else 0.05
    cnt = Counter(key(n) for kb in kn_bags for n in kb)
    kn_rel = [unkey(k) for k, c in cnt.items() if c >= len(kn_bags) * MODE_RATIO_REL]
    return kn_bags, kn_rel, avg


def intersections(per_rel, seed=42):
    rnd = random.Random(seed)
    inner, inter = [], []
    sets = {r: [set(map(key, kb)) for kb in kbs] for r, kbs in per_rel.items()}
    for r, kbs in sets.items():
        for i in range(len(kbs)):
            for j in range(i + 1, len(kbs)):
                inner.append(len(kbs[i] & kbs[j]))
        others = [o for o in sets if o != r and sets[o]]
        for i in range(len(kbs)):
            for _ in range(100):
                if not others:
                    break
                o = rnd.choice(others)
                inter.append(len(kbs[i] & rnd.choice(sets[o])))
    return (float(np.mean(inner)) if inner else 0.0, float(np.mean(inter)) if inter else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlt_dir", default="results/gpt2")
    ap.add_argument("--adaptive", action="store_true")
    args = ap.parse_args()

    kn_dir = os.path.join(args.rlt_dir, "kn")
    os.makedirs(kn_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(args.rlt_dir) if f.endswith(".rlt.jsonl"))
    summary = {"per_category": {}}
    per_rel = {"ig_gold": {}, "base": {}}
    layer_hist = Counter()
    for fn in files:
        rel = fn.split(".")[0].split("-")[-1]
        with open(os.path.join(args.rlt_dir, fn), encoding="utf-8") as f:
            rlts = [json.loads(line) for line in f if line.strip()]
        row = {"n_bags": len(rlts)}
        for metric, prefix in (("ig_gold", ""), ("base", "base_")):
            kn_bags, kn_rel, avg = analyse_rel(rlts, metric, args.adaptive)
            per_rel[metric][rel] = kn_bags
            row[f"{prefix or 'ig_'}avg_bn_per_bag"] = avg
            row[f"{prefix or 'ig_'}kn_rel_size"] = len(kn_rel)
            with open(os.path.join(kn_dir, f"{prefix}kn_bag-{rel}.json"), "w") as fw:
                json.dump(kn_bags, fw)
            with open(os.path.join(kn_dir, f"{prefix}kn_rel-{rel}.json"), "w") as fw:
                json.dump(kn_rel, fw)
            if metric == "ig_gold":
                layer_hist.update(n[0] for kb in kn_bags for n in kb)
        summary["per_category"][rel] = row
        print(rel, row)

    ig_in, ig_out = intersections(per_rel["ig_gold"])
    b_in, b_out = intersections(per_rel["base"])
    all_ig = [len(k) for kbs in per_rel["ig_gold"].values() for k in kbs]
    all_b = [len(k) for kbs in per_rel["base"].values() for k in kbs]
    summary["overall"] = {
        "avg_ig_bn": float(np.mean(all_ig)) if all_ig else 0.0,
        "avg_base_bn": float(np.mean(all_b)) if all_b else 0.0,
        "ig_inner_intersection": ig_in, "ig_inter_intersection": ig_out,
        "base_inner_intersection": b_in, "base_inter_intersection": b_out,
        "ig_neurons_per_layer": dict(sorted(layer_hist.items())),
        "adaptive_refining": args.adaptive,
    }
    print(json.dumps(summary["overall"], indent=2))
    with open(os.path.join(args.rlt_dir, "rq1_summary.json"), "w") as fw:
        json.dump(summary, fw, indent=2)


if __name__ == "__main__":
    main()
