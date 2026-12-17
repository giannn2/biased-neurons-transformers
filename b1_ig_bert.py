"""
BERT - step 1: attribuzione Integrated Gradients per una delle tre impostazioni
(dataset_group, template_group, template_stereo; vedi bert_common.py).

Output nello stesso formato di 1_ig_gpt2.py (all-BRxx.rlt.jsonl), quindi refining
(2_get_kn_gpt2.py) e diagnostica dei layer (7_layer_diagnostic.py) si riusano così come sono.

Salvataggio: si conservano i neuroni con attribuzione >= 0,1 x il massimo dei layer >= 1.
In questo modo il refining è esatto sia includendo il layer 0 (soglia 0,2 x massimo globale)
sia escludendolo (7_layer_diagnostic.py), senza rifare l'attribuzione.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from bert_common import build_bags, encode_mlm, ffn_acts_mlm, ig_mlm, load_mlm
from common import get_device, n_layers


def to_triplets(mat):
    mat = np.asarray(mat)
    ref = mat[1:].max() if mat.shape[0] > 1 else mat.max()
    if ref <= 0:
        ref = mat.max()
    if ref <= 0:
        return []
    ii, jj = np.nonzero(mat >= 0.1 * ref)
    return [[int(i), int(j), float(mat[i, j])] for i, j in zip(ii, jj)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-base-cased")
    ap.add_argument("--setting", required=True, choices=["dataset_group", "template_group", "template_stereo"])
    ap.add_argument("--data_root", default="../biased-relations/data/biased_relations")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_bags", type=int, default=None)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--layers_per_batch", type=int, default=6)
    ap.add_argument("--device", default=None)
    args, _ = ap.parse_known_args()   # le opzioni degli altri script passate da run_bert.sh si ignorano

    torch.manual_seed(42)
    device = get_device(args.device)
    tok, model = load_mlm(args.model, device)
    bags = build_bags(args.setting, args.data_root, args.max_bags, tok=tok)
    os.makedirs(args.output_dir, exist_ok=True)
    n_prompts = sum(len(b) for v in bags.values() for b in v)
    print(f"device={device} modello={args.model} setting={args.setting} layer={n_layers(model)} "
          f"relazioni={sum(len(v) for v in bags.values())} prompt={n_prompts}")
    ex = next(iter(bags.values()))[0][0]
    print(f"esempio: {ex[0]!r} -> {ex[1]!r}")

    for rel, bl in bags.items():
        path = os.path.join(args.output_dir, f"all-{rel}.rlt.jsonl")
        done = sum(1 for _ in open(path, encoding="utf-8")) if os.path.exists(path) else 0
        if done >= len(bl):
            print(f"{rel}: già completata")
            continue
        tic = time.perf_counter()
        with open(path, "a", encoding="utf-8") as fw:
            for b_idx in range(done, len(bl)):
                res_bag = []
                for sent, target, label in bl[b_idx]:
                    ids, pos, tgt = encode_mlm(tok, sent, target)
                    ids_t = torch.tensor([ids], device=device)
                    acts = ffn_acts_mlm(model, ids_t, pos)                     # (L, P, d_ff)
                    ig = ig_mlm(model, ids_t, pos, tgt, acts, args.steps, args.layers_per_batch)
                    info = {"sentence": sent, "target": target, "relation": label,
                            "n_target_tokens": len(tgt)}
                    res_bag.append([info, {"ig_gold": to_triplets(ig.cpu().numpy()),
                                           "base": to_triplets(acts.mean(1).cpu().numpy())}])
                fw.write(json.dumps(res_bag) + "\n")
                fw.flush()
                el = time.perf_counter() - tic
                n = b_idx - done + 1
                print(f"{rel}: relazione {b_idx + 1}/{len(bl)} ({el / n:.1f}s, "
                      f"ETA categoria {el / n * (len(bl) - b_idx - 1) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
