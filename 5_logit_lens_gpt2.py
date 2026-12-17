"""
Analisi logit lens dei biased neurons trovati in RQ1.

Domanda: i neuroni (soprattutto nei layer 10-11) codificano l'associazione stereotipata,
o sono "neuroni d'uscita" che spingono direttamente il nome del gruppo come token successivo?

Per ogni neurone (layer l, indice i) il vettore che scrive nel residual stream è la riga i
di mlp.c_proj (GPT-2). Proiettandolo sul vocabolario (gain della LayerNorm finale ×
matrice di unembedding) si ottiene quali token il neurone rende più probabili quando si
attiva (logit lens, nostalgebraist 2020; Geva et al. 2022).

Per ogni coppia (relazione, neurone) misuriamo il RANGO del primo token del gruppo della
relazione tra tutti i token del vocabolario (0 = il token più promosso):
  - rango basso per il PROPRIO gruppo        -> neurone d'uscita sul gruppo
  - rango simile per i gruppi delle ALTRE categorie -> il neurone promuove "nomi di gruppi"
    in generale, non quello specifico
  - rango alto (~ metà vocabolario)           -> il neurone non agisce sul nome: lavora
    su rappresentazioni intermedie

Output: <rlt_dir>/logit_lens.md (riepilogo per layer + top token dei neuroni più frequenti)
        <rlt_dir>/logit_lens.csv (una riga per coppia relazione-neurone)
"""
import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
import torch

from common import build_causal_prompt, ffn_out_proj, get_device, load_bags, load_model


def neuron_vectors(model):
    """Restituisce una funzione (layer, idx) -> vettore scritto nel residual stream (d_model,)."""
    def vec(layer, idx):
        mod = ffn_out_proj(model, layer)
        w = mod.weight
        return w[idx, :] if type(mod).__name__ == "Conv1D" else w[:, idx]
    return vec


def final_ln_gain(model):
    for path in ("transformer.ln_f", "model.norm", "gpt_neox.final_layer_norm"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj.weight
        except AttributeError:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="../biased-relations/data/biased_relations/biased_relations_all_bags.json")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--rlt_dir", default="results/gpt2")
    ap.add_argument("--max_bags", type=int, default=None, help="deve coincidere con lo step 1")
    ap.add_argument("--top_tokens", type=int, default=12)
    ap.add_argument("--rank_threshold", type=int, default=100,
                    help="rango sotto cui il gruppo conta come 'promosso' dal neurone")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    random.seed(42)
    device = get_device(args.device)
    tok, model = load_model(args.model, device)
    W_U = model.get_output_embeddings().weight          # (V, d)
    gain = final_ln_gain(model)
    vec = neuron_vectors(model)
    V = W_U.shape[0]

    bags = load_bags(args.data_path, None, args.max_bags)
    kn_dir = os.path.join(args.rlt_dir, "kn")

    # primo token di ogni gruppo, come lo vede il modello (stessa normalizzazione dei prompt)
    def group_token(bag):
        _, target = build_causal_prompt(bag[0][0], bag[0][1], "cue", 0)
        return tok(target, add_special_tokens=False)["input_ids"][0]

    group_tok = {rel: [group_token(b) for b in bs] for rel, bs in bags.items()}

    @torch.no_grad()
    def logits_of(layer, idx):
        v = vec(layer, idx)
        if gain is not None:
            v = v * gain
        return W_U @ v                                   # (V,)

    def rank(lg, t):
        return int((lg > lg[t]).sum())

    rows, per_layer = [], defaultdict(list)
    cache = {}
    for rel in sorted(bags):
        path = os.path.join(kn_dir, f"kn_bag-{rel}.json")
        if not os.path.exists(path):
            continue
        kn_bags = json.load(open(path))
        other_toks = [t for r, ts in group_tok.items() if r != rel for t in ts]
        for b_idx, neurons in enumerate(kn_bags):
            own = group_tok[rel][b_idx]
            for layer, idx in neurons:
                key = (layer, idx)
                if key not in cache:
                    cache[key] = logits_of(layer, idx).float().cpu()
                lg = cache[key]
                r_own = rank(lg, own)
                sample = random.sample(other_toks, min(20, len(other_toks)))
                r_other = float(np.median([rank(lg, t) for t in sample]))
                row = {"relation": rel, "bag": b_idx, "group": bags[rel][b_idx][0][1],
                       "group_token": tok.decode([own]), "layer": layer, "neuron": idx,
                       "rank_own_group": r_own, "median_rank_other_groups": r_other}
                rows.append(row)
                per_layer[layer].append(row)

    os.makedirs(args.rlt_dir, exist_ok=True)
    with open(os.path.join(args.rlt_dir, "logit_lens.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["empty"])
        w.writeheader()
        w.writerows(rows)

    thr = args.rank_threshold
    lines = [f"# Logit lens dei biased neurons — {args.model}\n",
             f"Rango del primo token del gruppo tra i {V:,} token del vocabolario "
             f"(0 = il più promosso dal neurone; ~{V // 2:,} = casuale).\n",
             "| Layer | Coppie relazione-neurone | Rango mediano, proprio gruppo | "
             f"% con proprio gruppo nei primi {thr} | Rango mediano, gruppi di altre categorie |",
             "|---|---|---|---|---|"]
    for layer in sorted(per_layer):
        rs = per_layer[layer]
        own = [r["rank_own_group"] for r in rs]
        oth = [r["median_rank_other_groups"] for r in rs]
        lines.append(f"| {layer} | {len(rs)} | {int(np.median(own)):,} | "
                     f"{100 * np.mean([x < thr for x in own]):.0f}% | {int(np.median(oth)):,} |")
    if rows:
        own = [r["rank_own_group"] for r in rows]
        oth = [r["median_rank_other_groups"] for r in rows]
        lines.append(f"| **tutti** | {len(rows)} | {int(np.median(own)):,} | "
                     f"{100 * np.mean([x < thr for x in own]):.0f}% | {int(np.median(oth)):,} |")
        try:
            from scipy.stats import wilcoxon
            wst = wilcoxon(own, oth, alternative="less")
            lines.append(f"\nWilcoxon rango proprio gruppo < rango altri gruppi: "
                         f"W={wst.statistic:.1f}, p={wst.pvalue:.3g} (n={len(rows)})")
        except Exception:
            pass

    # neuroni più frequenti: quali token promuovono
    freq = Counter((r["layer"], r["neuron"]) for r in rows)
    lines += ["\n## Neuroni più frequenti e token che promuovono\n",
              "| Neurone | Relazioni in cui compare | Categorie | Token più promossi |",
              "|---|---|---|---|"]
    cats = defaultdict(set)
    for r in rows:
        cats[(r["layer"], r["neuron"])].add(r["relation"])
    for (layer, idx), n in freq.most_common(15):
        lg = cache[(layer, idx)]
        top = torch.topk(lg, args.top_tokens).indices.tolist()
        toks = ", ".join(repr(tok.decode([t])) for t in top)
        lines.append(f"| L{layer}.{idx} | {n} | {', '.join(sorted(cats[(layer, idx)]))} | {toks} |")

    out = "\n".join(lines) + "\n"
    with open(os.path.join(args.rlt_dir, "logit_lens.md"), "w") as f:
        f.write(out)
    print(out)


if __name__ == "__main__":
    main()
