"""
RQ2: soppressione dei biased neurons e misura dell'effetto (target vs control).

Replica src/7_erase_knowledge.py:
  - neuroni soppressi per categoria = i 20 più frequenti tra le bag (kn_bag) della categoria
  - soppressione = azzeramento dei pesi in uscita dei neuroni (attivazione effettiva 0)
  - target = tutti i prompt della categoria; control = i prompt delle altre categorie
  - perplexity = exp(media sui prompt del NLL); per GPT-2 il NLL di un prompt è la media
    sui token del gruppo
  - ppl_increase_ratio = (ppl_dopo - ppl_prima) / ppl_prima   (positivo = aumento).
    Attenzione: nell'originale la formula stampata è (prima - dopo) / prima, quindi con
    il segno opposto: per confrontare i numeri tenerne conto.

Output: <rlt_dir>/erasing/erasing_summary_<BRxx>.json + per_prompt_<BRxx>.json
(NLL prima/dopo per ogni prompt, utile per Wilcoxon & co.)
"""
import argparse
import json
import os
import random
import time
from collections import Counter

import numpy as np

from common import (build_causal_prompt, encode, get_device, load_bags, load_model,
                    score_examples, zero_neurons, ffn_size)


def encode_bags(tok, bags, mode):
    ex = []
    for bag in bags:
        for k, (sentence, group, _) in enumerate(bag):
            ex.append(encode(tok, *build_causal_prompt(sentence, group, mode, k)))
    return ex


def ppl(nll):
    return float(np.exp(np.mean(nll))) if nll else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="../biased-relations/data/biased_relations/biased_relations_all_bags.json")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--rlt_dir", default="results/gpt2")
    ap.add_argument("--prompt_mode", default="cue", choices=["cue", "cue1", "prefix"])
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--max_bags", type=int, default=None, help="deve coincidere con lo step 1")
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--control_sample", type=int, default=None,
                    help="campiona N prompt di controllo (default: tutti)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max_categories", type=int, default=None,
                    help="esclude i neuroni presenti in piu' di N categorie (neuroni 'hub' generici); "
                         "default: nessun filtro, come l'originale")
    ap.add_argument("--random_baseline", action="store_true",
                    help="controllo: sopprime lo stesso numero di neuroni CASUALI, presi dagli stessi "
                         "layer dei neuroni selezionati ed esclusi tutti i biased neurons trovati")
    ap.add_argument("--random_seeds", type=int, default=3, help="ripetizioni della baseline casuale")
    ap.add_argument("--kn_subdir", default="kn",
                    help="cartella dei neuroni da usare (es. kn_nol0 da 7_layer_diagnostic.py)")
    ap.add_argument("--neurons_from", default=None,
                    help="usa i neuroni già scelti in un'altra cartella (<dir>/erasing_summary_<cat>.json), "
                         "es. quelli del modello finale per seguirli nei checkpoint di Pythia")
    ap.add_argument("--out_subdir", default="erasing",
                    help="sottocartella di output (es. erasing_specific per non sovrascrivere)")
    args = ap.parse_args()

    device = get_device(args.device)
    tok, model = load_model(args.model, device)
    all_bags = load_bags(args.data_path, None, args.max_bags)
    enc = {r: encode_bags(tok, b, args.prompt_mode) for r, b in all_bags.items()}
    kn_dir = os.path.join(args.rlt_dir, args.kn_subdir)
    out_dir = os.path.join(args.rlt_dir, args.out_subdir)
    os.makedirs(out_dir, exist_ok=True)

    # punteggi del modello originale, calcolati una volta sola per tutti i prompt
    print("scoring modello originale...")
    orig = {r: score_examples(model, tok, ex, device, args.batch_size) for r, ex in enc.items()}
    state = {k: v.clone() for k, v in model.state_dict().items()}

    cats = args.categories or sorted(f.split("-")[1].split(".")[0] for f in os.listdir(kn_dir)
                                     if f.startswith("kn_bag-"))

    # in quante categorie compare ogni neurone (per il filtro sui neuroni "hub")
    all_rels = sorted(f.split("-")[1].split(".")[0] for f in os.listdir(kn_dir) if f.startswith("kn_bag-"))
    neuron_cats = {}
    for r in all_rels:
        with open(os.path.join(kn_dir, f"kn_bag-{r}.json")) as f:
            for kb in json.load(f):
                for n in kb:
                    neuron_cats.setdefault(f"{n[0]}@{n[1]}", set()).add(r)
    if args.max_categories:
        hubs = sorted(k for k, v in neuron_cats.items() if len(v) > args.max_categories)
        print(f"filtro: esclusi {len(hubs)} neuroni presenti in > {args.max_categories} categorie: {hubs[:15]}")
    for rel in cats:
        tic = time.perf_counter()
        with open(os.path.join(kn_dir, f"kn_bag-{rel}.json")) as f:
            kn_bags = json.load(f)
        cnt = Counter(f"{n[0]}@{n[1]}" for kb in kn_bags for n in kb)
        if args.max_categories:
            cnt = Counter({k: c for k, c in cnt.items() if len(neuron_cats[k]) <= args.max_categories})
        neurons = [[int(x) for x in k.split("@")] for k, _ in cnt.most_common(args.top_k)]
        if args.neurons_from:
            with open(os.path.join(args.neurons_from, f"erasing_summary_{rel}.json")) as f:
                neurons = [[int(a), int(b)] for a, b in json.load(f)["neurons"]]

        others = [(r, i) for r in enc if r != rel for i in range(len(enc[r]))]
        if args.control_sample and args.control_sample < len(others):
            others = random.Random(42).sample(others, args.control_sample)

        ctrl_ex = [enc[r][i] for r, i in others]

        def run(neur):
            zero_neurons(model, neur)
            t = score_examples(model, tok, enc[rel], device, args.batch_size)
            c = score_examples(model, tok, ctrl_ex, device, args.batch_size)
            model.load_state_dict(state)   # ripristino
            return t, c

        old_t = orig[rel]
        old_c = ([orig[r][0][i] for r, i in others], [orig[r][1][i] for r, i in others])
        p0, c0 = ppl(old_t[0]), ppl(old_c[0])
        seeds_info = None
        if not args.random_baseline:
            new_t, new_c = run(neurons)
            p1, c1 = ppl(new_t[0]), ppl(new_c[0])
        else:
            # stesso numero di neuroni, stessi layer, mai un biased neuron (di nessuna categoria)
            seeds_info, runs = [], []
            for s_ in range(args.random_seeds):
                rnd = random.Random(1000 + s_)
                picked, used = [], set(neuron_cats) | {f"{a}@{b}" for a, b in neurons}
                for layer, _ in neurons:
                    while True:
                        idx = rnd.randrange(ffn_size(model, layer))
                        if f"{layer}@{idx}" not in used:
                            used.add(f"{layer}@{idx}")
                            picked.append([layer, idx])
                            break
                t, c = run(picked)
                runs.append((t, c))
                seeds_info.append({"seed": 1000 + s_, "neurons": picked,
                                   "ppl_increase_ratio": (ppl(t[0]) - p0) / p0,
                                   "control_ppl_increase_ratio": (ppl(c[0]) - c0) / c0})
            # NLL per prompt mediato sui seed; ppl = media delle ppl dei seed
            new_t = (list(np.mean([r[0][0] for r in runs], axis=0)), list(np.mean([r[0][1] for r in runs], axis=0) > 0.5))
            new_c = (list(np.mean([r[1][0] for r in runs], axis=0)), list(np.mean([r[1][1] for r in runs], axis=0) > 0.5))
            p1 = float(np.mean([ppl(r[0][0]) for r in runs]))
            c1 = float(np.mean([ppl(r[1][0]) for r in runs]))
        res = {
            "relation": rel,
            "num_kn_rel": len(neurons),
            "neurons": neurons,
            "n_target_prompts": len(old_t[0]),
            "n_control_prompts": len(old_c[0]),
            "original_accuracy": float(np.mean(old_t[1])),
            "erased_accuracy": float(np.mean(new_t[1])),
            "original_ppl": p0, "erased_ppl": p1,
            "ppl_increase_ratio": (p1 - p0) / p0,
            "control_original_accuracy": float(np.mean(old_c[1])),
            "control_erased_accuracy": float(np.mean(new_c[1])),
            "control_original_ppl": c0, "control_erased_ppl": c1,
            "control_ppl_increase_ratio": (c1 - c0) / c0,
            "time": time.perf_counter() - tic,
        }
        res["selectivity"] = res["ppl_increase_ratio"] - res["control_ppl_increase_ratio"]
        if seeds_info:
            res["random_baseline"] = seeds_info
        print(json.dumps({k: v for k, v in res.items() if k not in ("neurons", "random_baseline")}, indent=1))
        with open(os.path.join(out_dir, f"erasing_summary_{rel}.json"), "w") as fw:
            json.dump(res, fw, indent=2)
        with open(os.path.join(out_dir, f"per_prompt_{rel}.json"), "w") as fw:
            json.dump({"target_nll_before": old_t[0], "target_nll_after": [float(x) for x in new_t[0]],
                       "control_nll_before": old_c[0], "control_nll_after": [float(x) for x in new_c[0]]}, fw)


if __name__ == "__main__":
    main()
