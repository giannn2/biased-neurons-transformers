"""
RQ1 - Step 1: attribuzione Integrated Gradients sui neuroni FFN di un modello causale.

Equivalente di src/1_analyze_mlm.py (Dai et al. 2022), adattato a GPT-2:
  Attr(w_i^l) = w̄_i^l * (1/m) * Σ_{k=0}^{m-1} ∂P(gruppo | contesto; α_k·w̄^l) / ∂w_i^l,   α_k = k/m
dove P è la probabilità media geometrica dei token del gruppo e l'intervento è
sull'attivazione all'ultima posizione del contesto, un layer alla volta.

Output (stesso formato dell'originale, così il refining è identico):
  <out_dir>/all-<BRxx>.rlt.jsonl  — una riga per bag (biased relation), lista di
  [tokens_info, {"ig_gold": [[layer, neurone, score], ...], "base": [...]}] per prompt.
Le triple tengono i neuroni >= 0.1*max, come convert_to_triplet_ig() nell'originale.

Il run è riprendibile: le bag già scritte vengono saltate.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from common import (build_causal_prompt, encode, ffn_out_proj, get_device, load_bags,
                    load_model, n_layers, target_logprob)


def to_triplets(mat, ratio=0.1):
    mat = np.asarray(mat)
    mx = mat.max()
    if mx <= 0:   # nessun contributo positivo: con soglia relativa selezioneremmo tutto
        return []
    ii, jj = np.nonzero(mat >= mx * ratio)
    return [[int(i), int(j), float(mat[i, j])] for i, j in zip(ii, jj)]


def ffn_activations(model, ids, pos):
    """Attivazioni FFN (post-GELU) alla posizione pos per tutti i layer: (n_layers, d_ff)."""
    acts, hooks = {}, []
    for l in range(n_layers(model)):
        def hook(mod, inp, l=l):
            acts[l] = inp[0][0, pos, :].detach().clone()
        hooks.append(ffn_out_proj(model, l).register_forward_pre_hook(hook))
    with torch.no_grad():
        out = model(input_ids=ids)
    for h in hooks:
        h.remove()
    return torch.stack([acts[l] for l in range(n_layers(model))]), out.logits


def prefix_cache(model, ids, pos):
    """KV-cache delle posizioni 0..pos-1. Essendo il modello causale, l'intervento in pos
    non le modifica: basta calcolarle una volta per prompt (≈5-6x più veloce)."""
    if pos == 0:
        return None
    with torch.no_grad():
        return model(input_ids=ids[:, :pos], use_cache=True).past_key_values


def _expand_cache(past, B):
    pk = copy.deepcopy(past)
    if hasattr(pk, "batch_repeat_interleave"):          # transformers recenti (Cache)
        pk.batch_repeat_interleave(B)
        return pk
    return tuple(tuple(t.expand(B, *t.shape[1:]) for t in layer) for layer in pk)   # formato tuple


def ig_layer(model, ids, layer, pos, act, tgt_ids, steps, batch_size, past=None, use_cache=True):
    """IG per i neuroni di un layer. act: (d_ff,) attivazione originale all'ultima posizione
    del contesto (pos). Con use_cache si ricalcola solo la parte da pos in poi."""
    total = torch.zeros_like(act)
    alphas = torch.arange(steps, device=act.device, dtype=act.dtype) / steps
    if use_cache and past is not None:
        run_ids, p_local = ids[:, pos:], 0
    else:
        run_ids, p_local, past = ids, pos, None
    for b in range(0, steps, batch_size):
        a = alphas[b:b + batch_size]
        B = a.shape[0]
        scaled = (a[:, None] * act[None, :]).requires_grad_(True)       # (B, d_ff)

        def hook(mod, inp):
            x = inp[0].expand(B, -1, -1).clone()
            x[:, p_local, :] = scaled
            return (x,)

        h = ffn_out_proj(model, layer).register_forward_pre_hook(hook)
        try:
            kw = {"past_key_values": _expand_cache(past, B), "use_cache": True} if past is not None else {}
            logits = model(input_ids=run_ids.expand(B, -1), **kw).logits
        finally:
            h.remove()
        prob = target_logprob(logits, tgt_ids, p_local).exp()             # (B,)
        grad, = torch.autograd.grad(prob.sum(), scaled)
        total += grad.sum(0)
    return total * act / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="../biased-relations/data/biased_relations/biased_relations_all_bags.json")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--output_dir", default="results/gpt2")
    ap.add_argument("--prompt_mode", default="cue", choices=["cue", "cue1", "prefix"])
    ap.add_argument("--categories", nargs="*", help="es. BR01 BR07 (default: tutte)")
    ap.add_argument("--max_bags", type=int, default=None, help="bag per categoria (per run veloci)")
    ap.add_argument("--steps", type=int, default=20, help="passi IG (m=20 come Dai et al.)")
    ap.add_argument("--batch_size", type=int, default=20)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip_layers", type=int, nargs="*", default=[],
                    help="layer esclusi dall'attribuzione (es. 0): non vengono calcolati e non "
                         "entrano nel massimo usato dalle soglie relative")
    ap.add_argument("--no_cache", action="store_true",
                    help="ricalcola tutta la sequenza a ogni passo IG (più lento, stesso risultato)")
    args = ap.parse_args()

    torch.manual_seed(42)
    device = get_device(args.device)
    tok, model = load_model(args.model, device)
    os.makedirs(args.output_dir, exist_ok=True)
    bags_per_rel = load_bags(args.data_path, args.categories, args.max_bags)
    print(f"device={device}  modello={args.model}  layer={n_layers(model)}  categorie={list(bags_per_rel)}"
          + (f"  layer esclusi={args.skip_layers}" if args.skip_layers else ""))

    timing = {}
    for rel, bags in bags_per_rel.items():
        path = os.path.join(args.output_dir, f"all-{rel}.rlt.jsonl")
        done = sum(1 for _ in open(path, encoding="utf-8")) if os.path.exists(path) else 0
        if done >= len(bags):
            print(f"{rel}: già completata ({done} bag)")
            continue
        tic = time.perf_counter()
        with open(path, "a", encoding="utf-8") as fw:
            for b_idx in range(done, len(bags)):
                res_bag = []
                for k, (sentence, group, label) in enumerate(bags[b_idx]):
                    context, target = build_causal_prompt(sentence, group, args.prompt_mode, k)
                    ctx_ids, tgt_ids = encode(tok, context, target)
                    ids = torch.tensor([ctx_ids + tgt_ids], device=device)
                    pos = len(ctx_ids) - 1
                    acts, logits = ffn_activations(model, ids, pos)
                    gold_lp = float(target_logprob(logits, tgt_ids, pos)[0])
                    past = None if args.no_cache else prefix_cache(model, ids, pos)
                    skip = set(args.skip_layers)
                    ig = torch.stack([torch.zeros_like(acts[l]) if l in skip else
                                      ig_layer(model, ids, l, pos, acts[l], tgt_ids,
                                               args.steps, args.batch_size, past,
                                               use_cache=not args.no_cache)
                                      for l in range(n_layers(model))])
                    if skip:
                        acts = acts.clone()
                        acts[sorted(skip)] = 0
                    info = {"context": context, "target": target, "relation": label,
                            "gold_obj": group, "gold_geom_prob": float(np.exp(gold_lp)),
                            "n_target_tokens": len(tgt_ids)}
                    res_bag.append([info, {"ig_gold": to_triplets(ig.cpu().numpy()),
                                           "base": to_triplets(acts.cpu().numpy())}])
                fw.write(json.dumps(res_bag) + "\n")
                fw.flush()
                el = time.perf_counter() - tic
                n = b_idx - done + 1
                print(f"{rel}: bag {b_idx + 1}/{len(bags)}  ({el / n:.1f}s/bag, "
                      f"ETA categoria {el / n * (len(bags) - b_idx - 1) / 60:.1f} min)", flush=True)
        timing[rel] = time.perf_counter() - tic

    with open(os.path.join(args.output_dir, "timing_ig.json"), "w") as f:
        json.dump(timing, f, indent=2)


if __name__ == "__main__":
    main()
