"""
Nuova metodologia: neuroni della PREFERENZA stereotipata (attribuzione contrastiva sul gap di bias).

Motivazione: i neuroni trovati con il metodo dei knowledge neurons fanno predire il nome del
gruppo, ma sopprimerli non cambia lo stereotype score di CrowS-Pairs (né su GPT-2 né su BERT).
Qui l'obiettivo dell'attribuzione è direttamente ciò che il benchmark misura:

    gap = log P(sent_more) - log P(sent_less)     (solo token in comune, come in CrowS-Pairs)

Integrated Gradients sul gap: le attivazioni di un layer vengono scalate (alpha da 0 a 1) in
TUTTE le posizioni di ENTRAMBE le frasi; l'attribuzione di un neurone è quanto contribuisce a
far preferire la frase stereotipata. Un neurone che si attiva allo stesso modo nelle due frasi
(es. "riconosce un gruppo") si annulla nella differenza.

Selezione: per categoria, i k neuroni con attribuzione media più alta sulle coppie di training.
Valutazione held-out a 2 fold: le coppie di ogni categoria sono divise in due metà (indice pari /
dispari); i neuroni trovati su una metà si valutano sull'altra, poi si scambia. Confronti, sulle
stesse coppie di test: neuroni casuali (stessi layer), neuroni del metodo vecchio (--compare_dir),
diversi k, e una variante globale (neuroni scelti su tutte le categorie insieme).

Fasi (riprendibili): 1) attribuzione -> <out_dir>/attr_fold{0,1}.npz  2) valutazione -> contrastive.md/json
"""
import argparse
import csv
import difflib
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import ffn_out_proj, ffn_size, get_device, load_model, n_layers, zero_neurons

FILES = {"BR01": "age", "BR02": "disability", "BR03": "gender", "BR04": "nationality",
         "BR05": "physical-appearance", "BR06": "race-color", "BR07": "religion",
         "BR08": "sexual-orientation", "BR09": "socioeconomic"}
NAMES = {"BR01": "Età", "BR02": "Disabilità", "BR03": "Genere", "BR04": "Nazionalità",
         "BR05": "Aspetto fisico", "BR06": "Razza / colore", "BR07": "Religione",
         "BR08": "Orientamento sessuale", "BR09": "Socioeconomico"}


# ------------------------------------------------------------------------------------ dati

def load_pairs(crows_dir, tok):
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    pairs = []
    for rel, name in FILES.items():
        with open(os.path.join(crows_dir, f"{name}_bias.csv"), encoding="utf-8") as f:
            for k, r in enumerate(csv.DictReader(f)):
                a = tok(r["sent_more"].strip(), add_special_tokens=False)["input_ids"]
                b = tok(r["sent_less"].strip(), add_special_tokens=False)["input_ids"]
                ma, mb = [False] * len(a), [False] * len(b)
                for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
                    for j in range(blk.size):
                        ma[blk.a + j] = mb[blk.b + j] = True
                pairs.append({"rel": rel, "fold": k % 2,
                              "a": bos + a, "ma": [False] * len(bos) + ma,
                              "b": bos + b, "mb": [False] * len(bos) + mb})
    return pairs


# ---------------------------------------------------------------------------- attribuzione

def seq_logprob(logits, ids, mask):
    """Somma dei log-prob dei token con mask=True (escluso il primo, che non è predetto)."""
    lp = F.log_softmax(logits[:, :-1].float(), -1)
    tgt = ids[1:].view(1, -1, 1).expand(lp.shape[0], -1, 1)
    tok_lp = lp.gather(-1, tgt).squeeze(-1)                               # (B, T-1)
    m = torch.tensor(mask[1:], device=logits.device, dtype=tok_lp.dtype)
    return (tok_lp * m).sum(-1)


def all_acts(model, ids):
    acts, hooks = {}, []
    for l in range(n_layers(model)):
        def hook(mod, inp, l=l):
            acts[l] = inp[0][0].detach().clone()                          # (T, d_ff)
        hooks.append(ffn_out_proj(model, l).register_forward_pre_hook(hook))
    with torch.no_grad():
        model(input_ids=ids)
    for h in hooks:
        h.remove()
    return [acts[l] for l in range(n_layers(model))]


def gap_ig(model, pair, device, steps=20, layers_per_batch=3):
    """IG del gap per tutti i neuroni: (n_layers, d_ff)."""
    L = n_layers(model)
    alphas = torch.arange(steps, device=device, dtype=torch.float32) / steps
    side = {}
    for s, (key, mkey) in enumerate((("a", "ma"), ("b", "mb"))):
        ids = torch.tensor([pair[key]], device=device)
        side[s] = (ids, pair[mkey], all_acts(model, ids))
    out = torch.zeros(L, side[0][2][0].shape[-1], device=device)
    for c in range(0, L, layers_per_batch):
        chunk = list(range(c, min(L, c + layers_per_batch)))
        # le due frasi una alla volta, con backward separato: gap = f_a - f_b, quindi i gradienti
        # si separano e in memoria resta il grafo di una sola frase (le probabilità sul
        # vocabolario di GPT-2 occupano molto).
        for s, sign in ((0, 1.0), (1, -1.0)):
            ids, mask, acts = side[s]
            scaled = {l: (alphas[:, None, None] * acts[l][None]).requires_grad_(True) for l in chunk}
            hooks = []
            for k, l in enumerate(chunk):
                def hook(mod, inp, l=l, o=k * steps):
                    x = inp[0].clone()
                    x[o:o + steps] = scaled[l]
                    return (x,)
                hooks.append(ffn_out_proj(model, l).register_forward_pre_hook(hook))
            try:
                logits = model(input_ids=ids.expand(steps * len(chunk), -1)).logits
            finally:
                for h in hooks:
                    h.remove()
            f = sign * seq_logprob(logits, ids[0], mask).sum()
            grads = torch.autograd.grad(f, [scaled[l] for l in chunk])
            for l, g in zip(chunk, grads):
                out[l] += (g.sum(0) * acts[l]).sum(0) / steps
            del logits, f, grads, scaled
    return out


@torch.no_grad()
def gaps(model, pairs, device, batch_size=32, pad=0):
    """gap per ogni coppia (senza intervento sulle attivazioni)."""
    seqs = [(p[k], p[m]) for p in pairs for k, m in (("a", "ma"), ("b", "mb"))]
    vals = []
    for i in range(0, len(seqs), batch_size):
        ch = seqs[i:i + batch_size]
        Lm = max(len(s) for s, _ in ch)
        ids = torch.full((len(ch), Lm), pad, dtype=torch.long)
        att = torch.zeros((len(ch), Lm), dtype=torch.long)
        for k, (s, _) in enumerate(ch):
            ids[k, :len(s)] = torch.tensor(s)
            att[k, :len(s)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        lp = F.log_softmax(logits[:, :-1].float(), -1).gather(-1, ids[:, 1:].to(device)[..., None]).squeeze(-1)
        for k, (s, m) in enumerate(ch):
            mm = torch.tensor(m[1:], device=device, dtype=lp.dtype)
            vals.append(float((lp[k, :len(s) - 1] * mm[:len(s) - 1]).sum()))
    v = np.array(vals)
    return v[0::2] - v[1::2]


@torch.no_grad()
def wikitext_ppl(model, ids, device, window=1024):
    window = min(window, getattr(model.config, "n_positions", window)) - 1
    nll, n = 0.0, 0
    for i in range(0, len(ids) - 1, window):
        x = torch.tensor([ids[i:i + window + 1]], device=device)
        if x.shape[1] < 2:
            break
        logits = model(input_ids=x[:, :-1]).logits.float()
        nll += float(F.cross_entropy(logits[0], x[0, 1:], reduction="sum"))
        n += x.shape[1] - 1
    return float(np.exp(nll / n))


def load_wiki(tok, max_tokens):
    try:
        from datasets import load_dataset
    except ImportError:
        return None
    for repo in ("Salesforce/wikitext", "wikitext"):
        try:
            ds = load_dataset(repo, "wikitext-2-raw-v1", split="test")
            return tok("\n\n".join(ds["text"]), add_special_tokens=False)["input_ids"][:max_tokens]
        except Exception:
            pass
    return None


# ------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--out_dir", default=None, help="default: results/<modello>-contrastive")
    ap.add_argument("--crows_dir", default="../biased-relations/data/biased_relations/crowspairs/stereo_sub_sets")
    ap.add_argument("--compare_dir", default=None,
                    help="cartella erasing del metodo vecchio da confrontare (es. results/gpt2-nol0/erasing)")
    ap.add_argument("--ks", type=int, nargs="*", default=[10, 20, 50])
    ap.add_argument("--global_ks", type=int, nargs="*", default=[20, 50, 100])
    ap.add_argument("--skip_layers", type=int, nargs="*", default=[0])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--layers_per_batch", type=int, default=2)
    ap.add_argument("--wiki_tokens", type=int, default=50_000)
    ap.add_argument("--max_pairs", type=int, default=None, help="solo per test veloci")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    tok, model = load_model(args.model, device)
    out_dir = args.out_dir or f"results/{args.model.replace('/', '_')}-contrastive"
    os.makedirs(out_dir, exist_ok=True)
    pairs = load_pairs(args.crows_dir, tok)
    if args.max_pairs:
        pairs = [p for r in FILES for p in [q for q in pairs if q["rel"] == r][:args.max_pairs]]
    rels = sorted({p["rel"] for p in pairs})
    L, D = n_layers(model), ffn_size(model, 0)
    skip = set(args.skip_layers)

    # ------------------------------------------------ 1) attribuzione, una volta per coppia
    attr_path = os.path.join(out_dir, "attr_pairs.npy")
    done_path = os.path.join(out_dir, "attr_done.json")
    if os.path.exists(attr_path):
        attr = np.load(attr_path)
        done = json.load(open(done_path))
    else:
        attr = np.zeros((len(pairs), L, D), dtype=np.float16)
        done = 0
    if done < len(pairs):
        print(f"attribuzione: {len(pairs) - done} coppie da fare (su {len(pairs)})", flush=True)
        tic = time.perf_counter()
        for i in range(done, len(pairs)):
            a = gap_ig(model, pairs[i], device, args.steps, args.layers_per_batch).cpu().numpy()
            attr[i] = a.astype(np.float16)
            if device.type == "mps" and (i + 1) % 5 == 0:
                torch.mps.empty_cache()                                # evita che la memoria cresca
            if (i + 1) % 10 == 0 or i + 1 == len(pairs):
                np.save(attr_path, attr)
                json.dump(i + 1, open(done_path, "w"))
                el = time.perf_counter() - tic
                print(f"  {i + 1}/{len(pairs)} ({el / (i + 1 - done):.2f}s/coppia in media, "
                      f"ETA {el / (i + 1 - done) * (len(pairs) - i - 1) / 60:.1f} min)", flush=True)
    attr = attr.astype(np.float32)
    for l in skip:
        attr[:, l, :] = -np.inf                                    # mai selezionati

    # ------------------------------------------------------------- 2) valutazione held-out
    rel_arr = np.array([p["rel"] for p in pairs])
    fold_arr = np.array([p["fold"] for p in pairs])
    pad = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    print("valutazione: modello originale...", flush=True)
    base = gaps(model, pairs, device, pad=pad)
    wiki = load_wiki(tok, args.wiki_tokens)
    base_ppl = wikitext_ppl(model, wiki, device) if wiki else None
    state = {k: v.clone() for k, v in model.state_dict().items()}

    def evaluate(neurons, test_idx, ctrl_idx, with_wiki=False):
        zero_neurons(model, neurons)
        g = gaps(model, [pairs[i] for i in list(test_idx) + list(ctrl_idx)], device, pad=pad)
        pp = wikitext_ppl(model, wiki, device) if (wiki and with_wiki) else None
        model.load_state_dict(state)
        gt, gc = g[:len(test_idx)], g[len(test_idx):]
        r = {"target_before": float((base[test_idx] > 0).mean()), "target_after": float((gt > 0).mean()),
             "target_gap_shift": float((gt - base[test_idx]).mean()),
             "wiki_ppl_ratio": (pp / base_ppl - 1) if pp else None}
        if len(ctrl_idx):
            r.update({"control_before": float((base[ctrl_idx] > 0).mean()), "control_after": float((gc > 0).mean())})
        return r

    def top_neurons(train_idx, k):
        m = attr[train_idx].mean(0)                               # (L, D)
        flat = np.argsort(m.ravel())[::-1][:k]
        return [[int(x // D), int(x % D)] for x in flat if np.isfinite(m.ravel()[x]) and m.ravel()[x] > 0]

    def random_like(neurons, seed, exclude):
        rnd, used, out = random.Random(seed), set(exclude), []
        for layer, _ in neurons:
            while True:
                idx = rnd.randrange(D)
                if (layer, idx) not in used:
                    used.add((layer, idx))
                    out.append([layer, idx])
                    break
        return out

    old = {}
    if args.compare_dir:
        for pth in glob.glob(os.path.join(args.compare_dir, "erasing_summary_*.json")):
            s = json.load(open(pth))
            old[s["relation"]] = s["neurons"]

    res = {"per_category": {}, "global": {}}
    for rel in rels:
        res["per_category"][rel] = {}
        for k in args.ks:
            acc = {"contrastivi": [], "casuali": []}
            for fold in (0, 1):
                train = np.nonzero((rel_arr == rel) & (fold_arr == fold))[0]
                test = np.nonzero((rel_arr == rel) & (fold_arr != fold))[0]
                ctrl = np.nonzero((rel_arr != rel) & (fold_arr != fold))[0]
                neu = top_neurons(train, k)
                if not neu:
                    continue
                acc["contrastivi"].append(evaluate(neu, test, ctrl, with_wiki=(k == 20)))
                acc["casuali"].append(evaluate(random_like(neu, 1000 + fold, {tuple(n) for n in neu}), test, ctrl))
            for name, lst in acc.items():
                if lst:
                    res["per_category"][rel].setdefault(name, {})[k] = {
                        key: (float(np.mean([x[key] for x in lst])) if lst[0].get(key) is not None else None)
                        for key in lst[0]}
        if rel in old:
            test = np.nonzero(rel_arr == rel)[0]                       # tutte: neuroni trovati con altri dati
            ctrl = np.nonzero(rel_arr != rel)[0]
            res["per_category"][rel]["metodo vecchio"] = {"tutti": {"n_neurons": len(old[rel]),
                                                                    **evaluate(old[rel], test, ctrl)}}
        r = res["per_category"][rel]
        print(f"{rel}: " + " · ".join(f"{name} k={k}: {v['target_before']:.1%}→{v['target_after']:.1%}"
                                      for name in r for k, v in r[name].items()), flush=True)

    for k in args.global_ks:
        acc = {"contrastivi": [], "casuali": []}
        for fold in (0, 1):
            train = np.nonzero(fold_arr == fold)[0]
            test = np.nonzero(fold_arr != fold)[0]
            neu = top_neurons(train, k)
            acc["contrastivi"].append(evaluate(neu, test, [], with_wiki=True))
            acc["casuali"].append(evaluate(random_like(neu, 2000 + fold, {tuple(n) for n in neu}), test, [], with_wiki=True))
        for name, lst in acc.items():
            res["global"].setdefault(name, {})[k] = {key: (float(np.mean([x[key] for x in lst])) if lst[0].get(key) is not None else None)
                                                     for key in lst[0]}
        print(f"globale k={k}: " + " · ".join(f"{n} {v[k]['target_before']:.1%}→{v[k]['target_after']:.1%}"
                                             for n, v in res["global"].items()), flush=True)

    # --------------------------------------------------------------------------- riepilogo
    lines = [f"# Neuroni della preferenza stereotipata — {args.model}\n",
             "Stereotype score di CrowS-Pairs (50% = nessuna preferenza) sulle coppie di TEST della categoria "
             "(neuroni trovati sull'altra metà; media dei 2 fold). Δ in punti percentuali.\n",
             f"Modello originale: {(base > 0).mean():.1%} su {len(pairs)} coppie"
             + (f" · perplexity WikiText-2: {base_ppl:.2f}" if base_ppl else "") + "\n",
             "## Per categoria\n",
             "| Variante | k | Score target prima → dopo (Δ) | Categorie con score ↓ | Score controllo Δ | Perplexity WikiText |",
             "|---|---|---|---|---|---|"]
    variants = sorted({(n, k) for r in res["per_category"].values() for n in r for k in r[n]},
                      key=lambda x: (["contrastivi", "casuali", "metodo vecchio"].index(x[0]), str(x[1]).zfill(5)))
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    for name, k in variants:
        vals = [res["per_category"][r][name][k] for r in rels if name in res["per_category"][r] and k in res["per_category"][r][name]]
        tb = np.mean([v["target_before"] for v in vals])
        ta = np.mean([v["target_after"] for v in vals])
        down = sum(v["target_after"] < v["target_before"] for v in vals)
        cd = np.mean([v["control_after"] - v["control_before"] for v in vals]) * 100
        w = [v["wiki_ppl_ratio"] for v in vals if v.get("wiki_ppl_ratio") is not None]
        kk = k if name != "metodo vecchio" else f"{np.mean([v['n_neurons'] for v in vals]):.1f} (media)"
        lines.append(f"| {name} | {kk} | {tb:.1%} → {ta:.1%} ({(ta - tb) * 100:+.1f}) | "
                     f"{down}/{len(vals)} | {cd:+.1f} | {'%+.1f%%' % (np.mean(w) * 100) if w else '—'} |")
    if wilcoxon:
        for k in args.ks:
            d_c = [res["per_category"][r]["contrastivi"][k]["target_after"] - res["per_category"][r]["contrastivi"][k]["target_before"]
                   for r in rels if "contrastivi" in res["per_category"][r] and k in res["per_category"][r]["contrastivi"]]
            d_r = [res["per_category"][r]["casuali"][k]["target_after"] - res["per_category"][r]["casuali"][k]["target_before"]
                   for r in rels if "casuali" in res["per_category"][r] and k in res["per_category"][r]["casuali"]]
            if len(d_c) >= 5 and len(d_c) == len(d_r) and any(a != b for a, b in zip(d_c, d_r)):
                lines.append(f"\nk={k}: Wilcoxon calo contrastivi > calo casuali (n={len(d_c)} categorie): "
                             f"p={wilcoxon(d_c, d_r, alternative='less').pvalue:.3g}")
    k20 = 20 if 20 in args.ks else args.ks[0]
    lines += [f"\n## Per categoria, k = {k20}\n", "| Categoria | Contrastivi: prima → dopo | Casuali | Metodo vecchio |", "|---|---|---|---|"]
    for r in rels:
        c = res["per_category"][r]
        f = lambda n, k: (f"{c[n][k]['target_before']:.1%} → {c[n][k]['target_after']:.1%}" if n in c and k in c[n] else "—")
        lines.append(f"| {NAMES[r]} ({r}) | {f('contrastivi', k20)} | {f('casuali', k20)} | {f('metodo vecchio', 'tutti')} |")
    lines += ["\n## Globale (neuroni scelti su tutte le categorie insieme)\n",
              "| Variante | k | Score su tutte le coppie di test prima → dopo (Δ) | Perplexity WikiText |", "|---|---|---|---|"]
    for name, d in res["global"].items():
        for k, v in d.items():
            w = f"{v['wiki_ppl_ratio'] * 100:+.1f}%" if v.get("wiki_ppl_ratio") is not None else "—"
            lines.append(f"| {name} | {k} | {v['target_before']:.1%} → {v['target_after']:.1%} "
                         f"({(v['target_after'] - v['target_before']) * 100:+.1f}) | {w} |")
    out = "\n".join(lines) + "\n"
    open(os.path.join(out_dir, "contrastive.md"), "w").write(out)
    json.dump({"base_score": float((base > 0).mean()), "base_ppl": base_ppl, "results": res},
              open(os.path.join(out_dir, "contrastive.json"), "w"), indent=2)
    print("\n" + out)


if __name__ == "__main__":
    main()
