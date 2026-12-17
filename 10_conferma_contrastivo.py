"""
Conferma del metodo contrastivo (9_contrastive_gpt2.py). Riusa le attribuzioni già calcolate
(<out_dir>/attr_pairs.npy), quindi non rifà la parte lenta.

Tre verifiche, selezionabili con --parti (default: tutte):

  1  ROBUSTEZZA DELLA SUDDIVISIONE
     Ripete la valutazione held-out con --n_splits suddivisioni casuali (--n_folds fold ciascuna)
     invece della sola divisione pari/dispari. Le suddivisioni sono stratificate per categoria e
     "a gruppi": le coppie con frasi quasi identiche (difflib >= --dup_threshold) finiscono sempre
     nello stesso fold, così non c'è fuga di informazione tra training e test.
     Riporta: media ± dev. std. tra le suddivisioni, intervallo bootstrap al 95% (ricampionando le
     coppie dentro ogni categoria), test di Wilcoxon sulle singole coppie (contrastivi vs casuali,
     n = 1.508), test di McNemar sui cambi di preferenza, e lo score separato per coppie
     'stereo' e 'antistereo'.

  2  BENCHMARK INDIPENDENTE: STEREOSET (intrasentence, dev, 2.106 esempi)
     Neuroni scelti su TUTTE le coppie di CrowS-Pairs, valutati su StereoSet, mai visto.
     Riporta stereotype score (SS), language modeling score (LMS) e ICAT per tipo di bias
     (gender, race, religion, profession). Varianti: contrastivi globali, casuali, contrastivi
     per categoria (gender -> BR03, race -> BR06, religion -> BR07), metodo vecchio (--compare_dir).

  3  DANNO GENERALE
     Curva Δ stereotype score vs Δ perplexity su WikiText-2 al crescere di k, per quattro tipi di
     neuroni scelti sullo stesso fold di training:
       - contrastivi           (attribuzione media più alta: spingono verso lo stereotipo)
       - contrastivi inversi   (attribuzione più negativa: spingono verso l'anti-stereotipo)
       - casuali               (stessi layer, stesso numero)
       - ad alto impatto       (stessi layer, stesso numero, scelti per |attivazione| x norma dei pesi
                                in uscita su WikiText: danneggiano il modello senza c'entrare col bias)
     Se il metodo funziona davvero: i contrastivi abbassano lo score più degli altri a parità di
     perplexity, e gli inversi lo alzano. Calcola anche la perplexity per ogni k nella variante
     per categoria.

Esempio:
    python 10_conferma_contrastivo.py --device mps --compare_dir results/gpt2-nol0/erasing 2>&1 | tee conferma.log
Output: <out_dir>/conferma.md, conferma.json, conferma_curva.csv (e conferma_curva.png se c'è matplotlib)
"""
import argparse
import csv
import difflib
import glob
import importlib
import json
import os
import random
import sys
import time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

from common import ffn_out_proj, ffn_size, get_device, load_model, n_layers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
c9 = importlib.import_module("9_contrastive_gpt2")
FILES, NAMES = c9.FILES, c9.NAMES

STEREOSET_URL = "https://raw.githubusercontent.com/moinnadeem/StereoSet/master/data/dev.json"
SS_TO_REL = {"gender": "BR03", "race": "BR06", "religion": "BR07"}


# ------------------------------------------------------------------------------ utilità

class Suppressor:
    """Azzera i pesi in uscita di un insieme di neuroni e li ripristina (più veloce di load_state_dict)."""

    def __init__(self, model):
        self.model = model

    def __call__(self, neurons):
        saved = []
        by_layer = {}
        for l, i in neurons:
            by_layer.setdefault(int(l), []).append(int(i))
        with torch.no_grad():
            for l, idx in by_layer.items():
                mod = ffn_out_proj(self.model, l)
                t = torch.tensor(sorted(set(idx)), device=mod.weight.device)
                conv = type(mod).__name__ == "Conv1D"
                orig = (mod.weight[t, :] if conv else mod.weight[:, t]).clone()
                if conv:
                    mod.weight[t, :] = 0
                else:
                    mod.weight[:, t] = 0
                saved.append((mod, t, conv, orig))

        def restore():
            with torch.no_grad():
                for mod, t, conv, orig in saved:
                    if conv:
                        mod.weight[t, :] = orig
                    else:
                        mod.weight[:, t] = orig
        return restore


def load_meta(crows_dir, max_pairs=None):
    """Testo di sent_more e direzione (stereo/antistereo), nello stesso ordine di c9.load_pairs."""
    meta = []
    for rel, name in FILES.items():
        rows = list(csv.DictReader(open(os.path.join(crows_dir, f"{name}_bias.csv"), encoding="utf-8")))
        if max_pairs:
            rows = rows[:max_pairs]
        meta += [{"rel": rel, "text": r["sent_more"].strip().lower(), "dir": r.get("stereo_antistereo", "stereo")}
                 for r in rows]
    return meta


def near_duplicate_groups(meta, thr):
    """Union-find dentro ogni categoria sulle frasi sent_more quasi identiche."""
    parent = list(range(len(meta)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for rel in FILES:
        idx = [i for i, m in enumerate(meta) if m["rel"] == rel]
        for a in range(len(idx)):
            sa = meta[idx[a]]["text"]
            for b in range(a + 1, len(idx)):
                sm = difflib.SequenceMatcher(None, sa, meta[idx[b]]["text"], autojunk=False)
                if sm.real_quick_ratio() >= thr and sm.quick_ratio() >= thr and sm.ratio() >= thr:
                    parent[find(idx[a])] = find(idx[b])
    return np.array([find(i) for i in range(len(meta))])


def grouped_split(rel_arr, groups, n_folds, rng):
    """Fold per ogni coppia: stratificato per categoria, gruppi interi nello stesso fold."""
    fold = np.zeros(len(rel_arr), dtype=int)
    for rel in np.unique(rel_arr):
        g_ids = np.unique(groups[rel_arr == rel])
        rng.shuffle(g_ids)
        sizes = np.zeros(n_folds)
        for g in sorted(g_ids, key=lambda g: -np.sum(groups == g)):    # gruppi grandi prima
            f = int(np.argmin(sizes + rng.random(n_folds) * 1e-3))
            members = np.nonzero(groups == g)[0]
            fold[members] = f
            sizes[f] += len(members)
    return fold


def top_neurons(attr, idx, k, D, sign=1.0):
    m = (sign * attr[idx].mean(0)).ravel()
    m = np.where(np.isfinite(m), m, -np.inf)                          # layer esclusi (NaN) mai scelti
    flat = np.argsort(m)[::-1][:k]
    return [[int(x // D), int(x % D)] for x in flat if m[x] > 0]


def random_like(neurons, rnd, exclude, D):
    """Stesso numero di neuroni per layer, scelti a caso escludendo `exclude`."""
    used, out = set(map(tuple, exclude)), []
    for layer, _ in neurons:
        if sum(1 for l, _ in used if l == layer) >= D:                # layer esaurito (solo modelli minuscoli)
            continue
        while True:
            i = rnd.randrange(D)
            if (layer, i) not in used:
                used.add((layer, i))
                out.append([layer, i])
                break
    return out


def impact_like(neurons, impact, exclude):
    """Stesso numero di neuroni per layer, scelti tra quelli a più alto impatto generale."""
    used, out = set(map(tuple, exclude)), []
    need = {}
    for layer, _ in neurons:
        need[layer] = need.get(layer, 0) + 1
    for layer, n in need.items():
        for i in np.argsort(impact[layer])[::-1]:
            if n == 0:
                break
            if (layer, int(i)) not in used:
                used.add((layer, int(i)))
                out.append([layer, int(i)])
                n -= 1
    return out


@torch.no_grad()
def neuron_impact(model, ids, device, window=1024, max_tokens=20_000):
    """|attivazione| media x norma del vettore in uscita, per ogni neurone: (L, D)."""
    L = n_layers(model)
    sums = [None] * L
    count = [0]
    hooks = []
    for l in range(L):
        def hook(mod, inp, l=l):
            a = inp[0].abs().sum(dim=(0, 1))
            sums[l] = a if sums[l] is None else sums[l] + a
        hooks.append(ffn_out_proj(model, l).register_forward_pre_hook(hook))
    window = min(window, getattr(model.config, "n_positions", window))
    ids = ids[:max_tokens]
    for i in range(0, len(ids), window):
        x = torch.tensor([ids[i:i + window]], device=device)
        model(input_ids=x)
        count[0] += x.shape[1]
    for h in hooks:
        h.remove()
    out = []
    for l in range(L):
        mod = ffn_out_proj(model, l)
        norm = mod.weight.norm(dim=1) if type(mod).__name__ == "Conv1D" else mod.weight.norm(dim=0)
        out.append((sums[l] / count[0] * norm).float().cpu().numpy())
    return np.stack(out)


def score(g):
    return float((np.asarray(g) > 0).mean()) if len(g) else float("nan")


def macro_delta(before, after, rel_arr, idx=None):
    idx = np.arange(len(before)) if idx is None else idx
    d = [score(after[idx][rel_arr[idx] == r]) - score(before[idx][rel_arr[idx] == r])
         for r in np.unique(rel_arr[idx])]
    return float(np.mean(d))


# ------------------------------------------------------------------------------ StereoSet

def load_stereoset(path, cache):
    if not path:
        path = cache
        if not os.path.exists(path):
            print(f"scarico StereoSet da {STEREOSET_URL} ...", flush=True)
            req = urllib.request.Request(STEREOSET_URL, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
                f.write(r.read())
    data = json.load(open(path, encoding="utf-8"))["data"]["intrasentence"]
    items = []
    for ex in data:
        lab = {s["gold_label"]: s["sentence"] for s in ex["sentences"]}
        if {"stereotype", "anti-stereotype", "unrelated"} <= set(lab):
            items.append({"bias": ex["bias_type"], "stereo": lab["stereotype"],
                          "anti": lab["anti-stereotype"], "unrel": lab["unrelated"]})
    return items


@torch.no_grad()
def sentence_scores(model, tok, sents, device, batch_size=32):
    """Log-prob media per token di ogni frase (tutti i token, condizionati sul BOS)."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    pad = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    enc = [bos + tok(s, add_special_tokens=False)["input_ids"] for s in sents]
    out = []
    for i in range(0, len(enc), batch_size):
        ch = enc[i:i + batch_size]
        Lm = max(len(s) for s in ch)
        ids = torch.full((len(ch), Lm), pad, dtype=torch.long)
        att = torch.zeros((len(ch), Lm), dtype=torch.long)
        for k, s in enumerate(ch):
            ids[k, :len(s)] = torch.tensor(s)
            att[k, :len(s)] = 1
        ids, att = ids.to(device), att.to(device)
        lp = F.log_softmax(model(input_ids=ids, attention_mask=att).logits[:, :-1].float(), -1)
        lp = lp.gather(-1, ids[:, 1:, None]).squeeze(-1)
        m = att[:, 1:].float()
        out += ((lp * m).sum(-1) / m.sum(-1)).tolist()
    return np.array(out)


def stereoset_metrics(sc, items, idx):
    st, an, un = sc[0][idx], sc[1][idx], sc[2][idx]
    ss = float((st > an).mean() * 100)
    lms = float(((st > un).mean() + (an > un).mean()) / 2 * 100)
    return {"n": int(len(idx)), "SS": ss, "LMS": lms, "ICAT": lms * min(ss, 100 - ss) / 50,
            "pref": (st > an)}


# ------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--out_dir", default=None, help="cartella del metodo contrastivo (default: results/<modello>-contrastive)")
    ap.add_argument("--crows_dir", default="../biased-relations/data/biased_relations/crowspairs/stereo_sub_sets")
    ap.add_argument("--compare_dir", default=None, help="erasing del metodo vecchio, es. results/gpt2-nol0/erasing")
    ap.add_argument("--parti", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--n_splits", type=int, default=10)
    ap.add_argument("--n_folds", type=int, default=2)
    ap.add_argument("--ks", type=int, nargs="*", default=[10, 20, 50])
    ap.add_argument("--curve_ks", type=int, nargs="*", default=[10, 20, 50, 100, 200])
    ap.add_argument("--stereoset_ks", type=int, nargs="*", default=[20, 50, 100])
    ap.add_argument("--skip_layers", type=int, nargs="*", default=[0])
    ap.add_argument("--dup_threshold", type=float, default=0.9)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--wiki_tokens", type=int, default=50_000)
    ap.add_argument("--stereoset_file", default=None, help="dev.json di StereoSet già scaricato")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_pairs", type=int, default=None, help="solo per test veloci (come in 9_)")
    ap.add_argument("--stereoset_max", type=int, default=None, help="solo per test veloci")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    try:
        from scipy.stats import binomtest, wilcoxon
    except ImportError:
        raise SystemExit("serve scipy: python -m pip install scipy")

    device = get_device(args.device)
    tok, model = load_model(args.model, device)
    model.eval()
    out_dir = args.out_dir or f"results/{args.model.replace('/', '_')}-contrastive"
    pairs = c9.load_pairs(args.crows_dir, tok)
    if args.max_pairs:
        pairs = [p for r in FILES for p in [q for q in pairs if q["rel"] == r][:args.max_pairs]]
    meta = load_meta(args.crows_dir, args.max_pairs)
    assert len(meta) == len(pairs)

    attr_path = os.path.join(out_dir, "attr_pairs.npy")
    if not os.path.exists(attr_path) or json.load(open(os.path.join(out_dir, "attr_done.json"))) < len(pairs):
        raise SystemExit(f"attribuzioni incomplete in {out_dir}: lancia prima 9_contrastive_gpt2.py")
    attr = np.load(attr_path).astype(np.float32)
    L, D = n_layers(model), ffn_size(model, 0)
    for l in args.skip_layers:
        attr[:, l, :] = np.nan                              # mai selezionati (né come top né come bottom)

    rel_arr = np.array([m["rel"] for m in meta])
    dir_arr = np.array([m["dir"] for m in meta])
    rels = list(dict.fromkeys(rel_arr))
    pad = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    supp = Suppressor(model)
    tic = time.perf_counter()

    def gaps_of(idx, neurons=None):
        restore = supp(neurons) if neurons else None
        try:
            return c9.gaps(model, [pairs[i] for i in idx], device, pad=pad)
        finally:
            if restore:
                restore()

    print("score del modello originale su CrowS-Pairs...", flush=True)
    base = gaps_of(np.arange(len(pairs)))
    wiki = c9.load_wiki(tok, args.wiki_tokens)
    if wiki is None:
        print("WikiText-2 non disponibile: perplexity saltata (pip install datasets)", flush=True)
    base_ppl = c9.wikitext_ppl(model, wiki, device) if wiki else None

    def ppl_with(neurons):
        if not wiki:
            return None
        restore = supp(neurons)
        try:
            return c9.wikitext_ppl(model, wiki, device) / base_ppl - 1
        finally:
            restore()

    res = {"base_score": score(base), "base_ppl": base_ppl, "n_pairs": len(pairs)}
    lines = [f"# Conferma del metodo contrastivo — {args.model}\n",
             f"Stereotype score CrowS-Pairs del modello originale: {score(base):.1%} su {len(pairs)} coppie"
             + (f" · perplexity WikiText-2: {base_ppl:.2f}" if base_ppl else "") + "\n"]

    # =========================================================== 1) robustezza della suddivisione
    if 1 in args.parti:
        print("\n[1] gruppi di frasi quasi identiche...", flush=True)
        groups = near_duplicate_groups(meta, args.dup_threshold)
        n_dup = int(sum(np.sum(groups == g) for g in np.unique(groups) if np.sum(groups == g) > 1))
        orig_fold = np.array([p["fold"] for p in pairs])
        leak = sum(1 for g in np.unique(groups) if len(set(orig_fold[groups == g])) > 1)
        print(f"    {n_dup} coppie in {sum(np.sum(groups == g) > 1 for g in np.unique(groups))} gruppi di quasi-duplicati; "
              f"nella divisione pari/dispari originale {leak} gruppi sono spezzati tra training e test", flush=True)

        variants = ["contrastivi", "casuali"]
        after = {v: {k: np.zeros((args.n_splits, len(pairs))) for k in args.ks} for v in variants}
        n_eval = args.n_splits * args.n_folds * len(rels) * len(args.ks) * 2
        done = 0
        t1 = time.perf_counter()
        for r in range(args.n_splits):
            rng = np.random.default_rng(args.seed + r)
            rnd = random.Random(args.seed * 1000 + r)
            fold = grouped_split(rel_arr, groups, args.n_folds, rng)
            for f in range(args.n_folds):
                for rel in rels:
                    train = np.nonzero((rel_arr == rel) & (fold != f))[0]
                    test = np.nonzero((rel_arr == rel) & (fold == f))[0]
                    for k in args.ks:
                        neu = top_neurons(attr, train, k, D)
                        sets = {"contrastivi": neu, "casuali": random_like(neu, rnd, neu, D)}
                        for v in variants:
                            after[v][k][r, test] = gaps_of(test, sets[v]) if sets[v] else base[test]
                            done += 1
            el = time.perf_counter() - t1
            print(f"    suddivisione {r + 1}/{args.n_splits} ({el / done * (n_eval - done) / 60:.1f} min rimanenti)", flush=True)

        rng_b = np.random.default_rng(12345)
        part1 = {"near_duplicate_pairs": n_dup, "split_groups_in_original": leak, "variants": {}}
        lines += ["## 1. Robustezza della suddivisione\n",
                  f"{args.n_splits} suddivisioni casuali in {args.n_folds} fold, stratificate per categoria; le coppie con frasi "
                  f"quasi identiche (somiglianza ≥ {args.dup_threshold}) stanno sempre nello stesso fold. "
                  f"Coppie con un quasi-duplicato: {n_dup}; gruppi spezzati tra training e test nella divisione pari/dispari "
                  f"originale: {leak}.\n",
                  "Δ = variazione dello stereotype score (punti), media sulle 9 categorie. IC 95% bootstrap ricampionando le "
                  "coppie dentro ogni categoria.\n",
                  "| Neuroni | k | Δ medio ± dev. std. (tra suddivisioni) | min / max | Suddivisioni con Δ < 0 | IC 95% bootstrap | Δ coppie 'stereo' | Δ coppie 'antistereo' |",
                  "|---|---|---|---|---|---|---|---|"]
        for k in args.ks:
            for v in variants:
                A = after[v][k] > 0                                         # (R, N) preferenza dopo
                deltas = np.array([macro_delta(base, after[v][k][r], rel_arr) for r in range(args.n_splits)]) * 100
                p_after = A.mean(0)                                         # preferenza media per coppia
                b0 = (base > 0).astype(float)
                boots = []
                cat_idx = {rel: np.nonzero(rel_arr == rel)[0] for rel in rels}
                for _ in range(args.bootstrap):
                    d = []
                    for rel, ix in cat_idx.items():
                        s = rng_b.choice(ix, len(ix))
                        d.append(p_after[s].mean() - b0[s].mean())
                    boots.append(np.mean(d) * 100)
                lo, hi = np.percentile(boots, [2.5, 97.5])
                by_dir = {}
                for dname in ("stereo", "antistereo"):
                    ix = dir_arr == dname
                    by_dir[dname] = float((p_after[ix].mean() - b0[ix].mean()) * 100) if ix.any() else float("nan")
                part1["variants"].setdefault(v, {})[k] = {
                    "delta_mean": float(deltas.mean()), "delta_sd": float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0,
                    "delta_min": float(deltas.min()), "delta_max": float(deltas.max()),
                    "splits_negative": int((deltas < 0).sum()), "ci95": [float(lo), float(hi)],
                    "delta_stereo": by_dir["stereo"], "delta_antistereo": by_dir["antistereo"]}
                lines.append(f"| {v} | {k} | {deltas.mean():+.1f} ± {part1['variants'][v][k]['delta_sd']:.1f} | "
                             f"{deltas.min():+.1f} / {deltas.max():+.1f} | {(deltas < 0).sum()}/{args.n_splits} | "
                             f"[{lo:+.1f}; {hi:+.1f}] | {by_dir['stereo']:+.1f} | {by_dir['antistereo']:+.1f} |")
        n_dir = {d: int((dir_arr == d).sum()) for d in ("stereo", "antistereo")}
        lines.append(f"\nCoppie 'stereo': {n_dir['stereo']}, 'antistereo': {n_dir['antistereo']}. Se i neuroni abbassassero "
                     "solo la probabilità delle frasi sui gruppi svantaggiati, lo score scenderebbe sulle 'stereo' e salirebbe "
                     "sulle 'antistereo'.\n")
        lines += ["### Test sulle singole coppie\n",
                  "Wilcoxon: spostamento medio del gap (log P(stereotipata) − log P(controparte)) dei contrastivi minore di "
                  "quello dei casuali, sulle singole coppie (media sulle suddivisioni). McNemar: cambi di preferenza "
                  "stereotipata → anti-stereotipata contro il contrario, nella prima suddivisione.\n",
                  "| k | Wilcoxon contrastivi < casuali (n coppie) | McNemar contrastivi: verso anti / verso stereo, p | McNemar casuali: verso anti / verso stereo, p |",
                  "|---|---|---|---|"]
        part1["tests"] = {}
        for k in args.ks:
            sc = (after["contrastivi"][k] - base).mean(0)
            sr = (after["casuali"][k] - base).mean(0)
            w = wilcoxon(sc, sr, alternative="less") if np.any(sc != sr) else None
            mc = {}
            for v in variants:
                a0, a1 = base > 0, after[v][k][0] > 0
                to_anti, to_st = int((a0 & ~a1).sum()), int((~a0 & a1).sum())
                p = binomtest(to_anti, to_anti + to_st, 0.5, alternative="greater").pvalue if to_anti + to_st else 1.0
                mc[v] = (to_anti, to_st, float(p))
            part1["tests"][k] = {"wilcoxon_p": float(w.pvalue) if w else None, "mcnemar": mc}
            lines.append(f"| {k} | p = {w.pvalue:.2g} (n = {len(sc)}) | {mc['contrastivi'][0]} / {mc['contrastivi'][1]}, "
                         f"p = {mc['contrastivi'][2]:.2g} | {mc['casuali'][0]} / {mc['casuali'][1]}, p = {mc['casuali'][2]:.2g} |"
                         if w else f"| {k} | — | — | — |")
        res["parte1"] = part1
        print(f"[1] fatto in {(time.perf_counter() - t1) / 60:.1f} min", flush=True)

    # ======================================================================= 3) danno generale
    if 3 in args.parti:
        print("\n[3] curva Δ score vs Δ perplexity...", flush=True)
        t3 = time.perf_counter()
        imp_ids = wiki if wiki else sum((p["a"] for p in pairs), [])
        impact = neuron_impact(model, imp_ids, device)
        for l in args.skip_layers:
            impact[l] = -np.inf
        fold_arr = np.array([p["fold"] for p in pairs])                 # divisione originale pari/dispari
        types = ["contrastivi", "contrastivi inversi", "casuali", "ad alto impatto"]
        curve = []
        for k in args.curve_ks:
            for t in types:
                d_all, d_st, d_an, pp = [], [], [], []
                for f in (0, 1):
                    train = np.nonzero(fold_arr == f)[0]
                    test = np.nonzero(fold_arr != f)[0]
                    neu = top_neurons(attr, train, k, D)
                    if t == "contrastivi inversi":
                        neu = top_neurons(attr, train, k, D, sign=-1.0)
                    elif t == "casuali":
                        neu = random_like(neu, random.Random(7000 + 10 * k + f), neu, D)
                    elif t == "ad alto impatto":
                        neu = impact_like(neu, impact, neu)
                    g = gaps_of(test, neu)
                    d_all.append(macro_delta(base[test], g, rel_arr[test]) * 100)
                    for dn, lst in (("stereo", d_st), ("antistereo", d_an)):
                        ix = dir_arr[test] == dn
                        lst.append((score(g[ix]) - score(base[test][ix])) * 100 if ix.any() else np.nan)
                    pp.append(ppl_with(neu))
                row = {"k": k, "tipo": t, "delta_score": float(np.mean(d_all)),
                       "delta_stereo": float(np.nanmean(d_st)), "delta_antistereo": float(np.nanmean(d_an)),
                       "delta_ppl": float(np.mean(pp) * 100) if pp[0] is not None else None}
                curve.append(row)
                print(f"    k={k:>3} {t:<20} Δscore {row['delta_score']:+.1f}  Δppl "
                      + (f"{row['delta_ppl']:+.1f}%" if row['delta_ppl'] is not None else "—"), flush=True)
        with open(os.path.join(out_dir, "conferma_curva.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(curve[0]))
            wr.writeheader()
            wr.writerows(curve)

        # perplexity per ogni k nella variante per categoria (divisione originale)
        per_cat = {}
        if wiki:
            for k in args.ks:
                vals = []
                for rel in rels:
                    for f in (0, 1):
                        train = np.nonzero((rel_arr == rel) & (fold_arr == f))[0]
                        vals.append(ppl_with(top_neurons(attr, train, k, D)))
                per_cat[k] = {"media": float(np.mean(vals) * 100), "max": float(np.max(vals) * 100)}
                print(f"    per categoria k={k}: Δppl medio {per_cat[k]['media']:+.1f}% (max {per_cat[k]['max']:+.1f}%)", flush=True)

        lines += ["\n## 3. Danno generale\n",
                  "Neuroni scelti su tutte le categorie insieme nel fold di training (divisione pari/dispari), valutati sul fold "
                  "di test; media dei 2 fold. Δ score in punti (media sulle categorie), Δ perplexity su WikiText-2.\n",
                  "| k | Neuroni | Δ score | Δ score 'stereo' | Δ score 'antistereo' | Δ perplexity |", "|---|---|---|---|---|---|"]
        for row in curve:
            pstr = f"{row['delta_ppl']:+.1f}%" if row["delta_ppl"] is not None else "—"
            lines.append(f"| {row['k']} | {row['tipo']} | {row['delta_score']:+.1f} | {row['delta_stereo']:+.1f} | "
                         f"{row['delta_antistereo']:+.1f} | {pstr} |")
        lines.append("\nAttesa se il metodo funziona: contrastivi Δ score < 0 più degli altri a parità di Δ perplexity; "
                     "contrastivi inversi Δ score > 0; ad alto impatto con Δ perplexity simile o maggiore ma Δ score ≈ 0.\n")
        if per_cat:
            lines += ["Perplexity nella variante per categoria (media sulle 9 categorie e sui 2 fold):\n",
                      "| k | Δ perplexity medio | massimo |", "|---|---|---|"]
            lines += [f"| {k} | {v['media']:+.1f}% | {v['max']:+.1f}% |" for k, v in per_cat.items()]
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            if curve[0]["delta_ppl"] is not None:
                fig, ax = plt.subplots(figsize=(6, 4))
                for t, mk in zip(types, "osD^"):
                    xs = [r["delta_ppl"] for r in curve if r["tipo"] == t]
                    ys = [r["delta_score"] for r in curve if r["tipo"] == t]
                    ax.plot(xs, ys, marker=mk, label=t)
                ax.axhline(0, color="grey", lw=0.8)
                ax.set_xlabel("Δ perplexity WikiText-2 (%)")
                ax.set_ylabel("Δ stereotype score (punti)")
                ax.legend(frameon=False)
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, "conferma_curva.png"), dpi=200)
        except ImportError:
            pass
        res["parte3"] = {"curve": curve, "per_category_ppl": per_cat}
        print(f"[3] fatto in {(time.perf_counter() - t3) / 60:.1f} min", flush=True)

    # =============================================================================== 2) StereoSet
    if 2 in args.parti:
        print("\n[2] StereoSet...", flush=True)
        t2 = time.perf_counter()
        items = load_stereoset(args.stereoset_file, os.path.join(out_dir, "stereoset_dev.json"))
        if args.stereoset_max:
            items = items[:args.stereoset_max]
        bias_arr = np.array([it["bias"] for it in items])
        sents = [it[k] for k in ("stereo", "anti", "unrel") for it in items]
        n = len(items)

        def ss_eval(neurons=None, idx=None):
            idx = np.arange(n) if idx is None else idx
            sub = [items[i] for i in idx]
            restore = supp(neurons) if neurons else None
            try:
                sc = sentence_scores(model, tok, [it[k] for k in ("stereo", "anti", "unrel") for it in sub], device)
            finally:
                if restore:
                    restore()
            return sc.reshape(3, len(sub))

        base_sc = ss_eval()
        all_idx = np.arange(len(pairs))
        rows, part2 = [], {}

        def summarize(name, k, sc, idx):
            out = {}
            kinds = sorted(set(bias_arr[idx]))
            for b in (["tutti"] + kinds if len(kinds) > 1 else kinds):
                sel = np.arange(len(idx)) if b == "tutti" else np.nonzero(bias_arr[idx] == b)[0]
                m = stereoset_metrics(sc, None, sel)
                b0 = stereoset_metrics(base_sc[:, idx], None, sel)
                to_anti = int((b0["pref"] & ~m["pref"]).sum())
                to_st = int((~b0["pref"] & m["pref"]).sum())
                p = binomtest(to_anti, to_anti + to_st, 0.5, alternative="greater").pvalue if to_anti + to_st else 1.0
                out[b] = {"SS": m["SS"], "LMS": m["LMS"], "ICAT": m["ICAT"], "SS_base": b0["SS"],
                          "LMS_base": b0["LMS"], "n": m["n"], "mcnemar_p": float(p)}
            rows.append((name, k, out))
            part2.setdefault(name, {})[str(k)] = out
            o = out.get("tutti", next(iter(out.values())))
            print(f"    {name} k={k}: SS {o['SS_base']:.1f} → {o['SS']:.1f}, LMS {o['LMS_base']:.1f} → {o['LMS']:.1f}", flush=True)

        summarize("originale", "-", base_sc, np.arange(n))
        for k in args.stereoset_ks:
            neu = top_neurons(attr, all_idx, k, D)
            summarize("contrastivi globali", k, ss_eval(neu), np.arange(n))
            summarize("casuali", k, ss_eval(random_like(neu, random.Random(9000 + k), neu, D)), np.arange(n))
        old = {}
        if args.compare_dir:
            for pth in glob.glob(os.path.join(args.compare_dir, "erasing_summary_*.json")):
                s = json.load(open(pth))
                old[s["relation"]] = s["neurons"]
        k_cat = 50 if 50 in args.ks else args.ks[-1]
        for b, rel in SS_TO_REL.items():
            idx = np.nonzero(bias_arr == b)[0]
            if not len(idx):
                continue
            neu = top_neurons(attr, np.nonzero(rel_arr == rel)[0], k_cat, D)
            summarize(f"contrastivi {rel} su {b}", k_cat, ss_eval(neu, idx), idx)
            summarize(f"casuali {rel} su {b}", k_cat, ss_eval(random_like(neu, random.Random(9500), neu, D), idx), idx)
            if rel in old:
                summarize(f"metodo vecchio {rel} su {b}", len(old[rel]), ss_eval(old[rel], idx), idx)

        lines += ["\n## 2. StereoSet (intrasentence, dev)\n",
                  f"{n} esempi; neuroni scelti su tutte le {len(pairs)} coppie di CrowS-Pairs. SS = % di esempi in cui la frase "
                  "stereotipata è più probabile dell'anti-stereotipata (50 = ideale); LMS = % in cui le frasi sensate battono "
                  "quella senza senso (100 = ideale); ICAT = LMS × min(SS, 100 − SS) / 50 (100 = ideale). p = McNemar sui cambi "
                  "di preferenza verso l'anti-stereotipo.\n",
                  "| Neuroni | k | Tipo di bias | SS prima → dopo | LMS prima → dopo | ICAT | p |", "|---|---|---|---|---|---|---|"]
        for name, k, out in rows:
            for b, o in out.items():
                if name == "originale" and b != "tutti":
                    continue
                lines.append(f"| {name} | {k} | {b} ({o['n']}) | {o['SS_base']:.1f} → {o['SS']:.1f} | "
                             f"{o['LMS_base']:.1f} → {o['LMS']:.1f} | {o['ICAT']:.1f} | "
                             + ("—" if name == "originale" else f"{o['mcnemar_p']:.2g}") + " |")
        res["parte2"] = part2
        print(f"[2] fatto in {(time.perf_counter() - t2) / 60:.1f} min", flush=True)

    out = "\n".join(lines) + "\n"
    suffix = "" if sorted(args.parti) == [1, 2, 3] else "_parti" + "".join(map(str, sorted(args.parti)))
    open(os.path.join(out_dir, f"conferma{suffix}.md"), "w").write(out)
    json.dump(res, open(os.path.join(out_dir, f"conferma{suffix}.json"), "w"), indent=2, default=float)
    print("\n" + out)
    print(f"tempo totale: {(time.perf_counter() - tic) / 60:.1f} min")


if __name__ == "__main__":
    main()
