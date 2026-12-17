"""
Metodo contrastivo con selezione BILANCIATA tra coppie 'stereo' e 'antistereo'.

Perché: nella conferma (10_conferma_contrastivo.py) i neuroni contrastivi abbassano lo score sulle
coppie 'stereo' ma lo alzano sulle 'antistereo'. Nelle 'stereo' il gruppo svantaggiato sta nella frase
stereotipata, nelle 'antistereo' sta nell'altra: il pattern indica che i neuroni penalizzano in buona
parte le frasi sui gruppi svantaggiati, qualunque cosa dicano (scorciatoia permessa dal fatto che
l'86% delle coppie è 'stereo').

Qui la selezione dà lo stesso peso alle due direzioni, così il gruppo citato non conta più:
  - contrastivi            : attribuzione media su tutte le coppie di training (come prima)
  - bilanciati (media)     : 0,5 · media sulle 'stereo' + 0,5 · media sulle 'antistereo'
  - bilanciati (minimo)    : min(media 'stereo', media 'antistereo'): il neurone deve spingere verso
                             lo stereotipo in ENTRAMBE le direzioni
  - casuali                : stessi layer e stesso numero dei bilanciati (minimo)

Per ogni variante, sulle coppie di test:
  - Δ SS        : variazione dello stereotype score (media sulle categorie)
  - Δ stereo / Δ antistereo : la stessa sulle due direzioni separate
  - Δ GS        : variazione del "group score" = % di coppie in cui è più probabile la frase sul gruppo
                  svantaggiato. Se scende, i neuroni penalizzano il gruppo svantaggiato (scorciatoia).
Se i bilanciati abbassano lo score in ENTRAMBE le direzioni con Δ GS ≈ 0, c'è una componente legata
allo stereotipo in sé.

Tre parti (--parti):
  1 globale   : neuroni scelti su tutte le categorie insieme (le 'antistereo' sono 218 in tutto),
                --n_splits suddivisioni casuali a 2 fold, k in --global_ks, perplexity WikiText-2
  2 categorie : solo genere (BR03, 103 'antistereo') e razza (BR06, 43); le altre categorie hanno
                3-15 coppie 'antistereo', troppo poche per scegliere neuroni
  3 StereoSet : neuroni scelti su tutte le 1.508 coppie, valutati su StereoSet (intrasentence, dev)

Uso:
    caffeinate -i python 11_contrastivo_bilanciato.py --device mps 2>&1 | tee bilanciato.log
Output: <out_dir>/bilanciato.md e bilanciato.json
"""
import argparse
import importlib
import json
import os
import random
import sys
import time

import numpy as np
import torch

from common import ffn_size, get_device, load_model, n_layers

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
c9 = importlib.import_module("9_contrastive_gpt2")
c10 = importlib.import_module("10_conferma_contrastivo")
FILES = c9.FILES

VARIANTS = ["contrastivi", "bilanciati (media)", "bilanciati (minimo)", "casuali"]
CAT_RELS = {"BR03": "gender", "BR06": "race"}


def select(score_ld, k, D):
    m = np.where(np.isfinite(score_ld.ravel()), score_ld.ravel(), -np.inf)
    flat = np.argsort(m)[::-1][:k]
    return [[int(x // D), int(x % D)] for x in flat if m[x] > 0]


def neuron_sets(attr, train, is_st, k, D, rnd):
    st, an = train[is_st[train]], train[~is_st[train]]
    m_all = attr[train].mean(0)
    m_st = attr[st].mean(0) if len(st) else np.full_like(m_all, np.nan)
    m_an = attr[an].mean(0) if len(an) else np.full_like(m_all, np.nan)
    sets = {"contrastivi": select(m_all, k, D),
            "bilanciati (media)": select(0.5 * m_st + 0.5 * m_an, k, D),
            "bilanciati (minimo)": select(np.minimum(m_st, m_an), k, D)}
    sets["casuali"] = c10.random_like(sets["bilanciati (minimo)"], rnd, sets["bilanciati (minimo)"], D)
    return sets


def metrics(before, after, rel, is_st):
    """Δ SS (macro sulle categorie), Δ per direzione, Δ group score (punti percentuali)."""
    d_ss = np.mean([c10.score(after[rel == r]) - c10.score(before[rel == r]) for r in np.unique(rel)]) * 100
    out = {"d_ss": float(d_ss)}
    for name, m in (("d_stereo", is_st), ("d_antistereo", ~is_st)):
        out[name] = float((c10.score(after[m]) - c10.score(before[m])) * 100) if m.any() else float("nan")
    # group gap: log P(frase sul gruppo svantaggiato) - log P(frase sull'altro gruppo)
    sign = np.where(is_st, 1.0, -1.0)
    gs_b, gs_a = (sign * before > 0).mean(), (sign * after > 0).mean()
    out["d_gs"] = float((gs_a - gs_b) * 100)
    return out


def mean_dicts(lst):
    return {k: float(np.nanmean([d[k] for d in lst])) for k in lst[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--crows_dir", default="../biased-relations/data/biased_relations/crowspairs/stereo_sub_sets")
    ap.add_argument("--parti", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--global_ks", type=int, nargs="*", default=[50, 100, 200])
    ap.add_argument("--cat_ks", type=int, nargs="*", default=[10, 20, 50])
    ap.add_argument("--stereoset_ks", type=int, nargs="*", default=[50, 100, 200])
    ap.add_argument("--skip_layers", type=int, nargs="*", default=[0])
    ap.add_argument("--dup_threshold", type=float, default=0.9)
    ap.add_argument("--wiki_tokens", type=int, default=50_000)
    ap.add_argument("--stereoset_file", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_pairs", type=int, default=None, help="solo per test veloci")
    ap.add_argument("--stereoset_max", type=int, default=None, help="solo per test veloci")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    tok, model = load_model(args.model, device)
    model.eval()
    out_dir = args.out_dir or f"results/{args.model.replace('/', '_')}-contrastive"
    pairs = c9.load_pairs(args.crows_dir, tok)
    if args.max_pairs:
        pairs = [p for r in FILES for p in [q for q in pairs if q["rel"] == r][:args.max_pairs]]
    meta = c10.load_meta(args.crows_dir, args.max_pairs)
    attr_path = os.path.join(out_dir, "attr_pairs.npy")
    if not os.path.exists(attr_path) or json.load(open(os.path.join(out_dir, "attr_done.json"))) < len(pairs):
        raise SystemExit(f"attribuzioni incomplete in {out_dir}: lancia prima 9_contrastive_gpt2.py")
    attr = np.load(attr_path).astype(np.float32)
    L, D = n_layers(model), ffn_size(model, 0)
    for l in args.skip_layers:
        attr[:, l, :] = np.nan

    rel_arr = np.array([m["rel"] for m in meta])
    is_st = np.array([m["dir"] == "stereo" for m in meta])
    pad = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    supp = c10.Suppressor(model)
    tic = time.perf_counter()

    def gaps_of(idx, neurons=None):
        restore = supp(neurons) if neurons else None
        try:
            return c9.gaps(model, [pairs[i] for i in idx], device, pad=pad)
        finally:
            if restore:
                restore()

    print("score del modello originale...", flush=True)
    base = gaps_of(np.arange(len(pairs)))
    wiki = c9.load_wiki(tok, args.wiki_tokens)
    base_ppl = c9.wikitext_ppl(model, wiki, device) if wiki else None

    def ppl_with(neurons):
        if not wiki or not neurons:
            return None
        restore = supp(neurons)
        try:
            return c9.wikitext_ppl(model, wiki, device) / base_ppl - 1
        finally:
            restore()

    groups = c10.near_duplicate_groups(meta, args.dup_threshold)
    sign = np.where(is_st, 1.0, -1.0)
    res = {"base_ss": c10.score(base), "base_gs": float((sign * base > 0).mean()),
           "n_stereo": int(is_st.sum()), "n_antistereo": int((~is_st).sum()), "base_ppl": base_ppl}
    lines = [f"# Metodo contrastivo con selezione bilanciata — {args.model}\n",
             f"Modello originale: SS {c10.score(base):.1%} su {len(pairs)} coppie ({is_st.sum()} 'stereo', "
             f"{(~is_st).sum()} 'antistereo'); group score (frase sul gruppo svantaggiato più probabile) "
             f"{res['base_gs']:.1%}" + (f"; perplexity WikiText-2 {base_ppl:.2f}" if base_ppl else "") + ".\n",
             "Δ in punti percentuali sulle coppie di TEST. Δ SS < 0 in entrambe le direzioni con Δ GS ≈ 0 = effetto "
             "sullo stereotipo; Δ SS < 0 solo sulle 'stereo' con Δ GS < 0 = penalizzazione del gruppo svantaggiato.\n"]

    def run_heldout(label, idx_pool, ks, with_ppl):
        """Valutazione held-out su idx_pool (coppie di una o più categorie)."""
        acc = {v: {k: [] for k in ks} for v in VARIANTS}
        ppl = {v: {k: [] for k in ks} for v in VARIANTS}
        n_neu = {v: {k: [] for k in ks} for v in VARIANTS}
        t0 = time.perf_counter()
        for r in range(args.n_splits):
            rng = np.random.default_rng(args.seed + r)
            rnd = random.Random(args.seed * 1000 + r)
            fold = c10.grouped_split(rel_arr, groups, 2, rng)
            for f in (0, 1):
                train = idx_pool[fold[idx_pool] != f]
                test = idx_pool[fold[idx_pool] == f]
                for k in ks:
                    sets = neuron_sets(attr, train, is_st, k, D, rnd)
                    for v in VARIANTS:
                        g = gaps_of(test, sets[v]) if sets[v] else base[test]
                        acc[v][k].append(metrics(base[test], g, rel_arr[test], is_st[test]))
                        n_neu[v][k].append(len(sets[v]))
                        if with_ppl and r == 0:
                            ppl[v][k].append(ppl_with(sets[v]))
            print(f"    {label}: suddivisione {r + 1}/{args.n_splits} "
                  f"({(time.perf_counter() - t0) / (r + 1) * (args.n_splits - r - 1) / 60:.1f} min rimanenti)", flush=True)
        out = {}
        for v in VARIANTS:
            for k in ks:
                m = mean_dicts(acc[v][k])
                d_ss_splits = [np.mean([a["d_ss"] for a in acc[v][k][2 * r:2 * r + 2]]) for r in range(args.n_splits)]
                m["sd_ss"] = float(np.std(d_ss_splits, ddof=1)) if args.n_splits > 1 else 0.0
                m["neg_splits"] = int(sum(x < 0 for x in d_ss_splits))
                m["n_neurons"] = float(np.mean(n_neu[v][k]))
                pp = [x for x in ppl[v][k] if x is not None]
                m["d_ppl"] = float(np.mean(pp) * 100) if pp else None
                out.setdefault(v, {})[k] = m
        return out

    def table(out, ks):
        rows = ["| Neuroni | k | Neuroni scelti | Δ SS (± dev. std.) | Suddivisioni con Δ SS < 0 | Δ 'stereo' | Δ 'antistereo' | Δ GS | Δ perplexity |",
                "|---|---|---|---|---|---|---|---|---|"]
        for k in ks:
            for v in VARIANTS:
                m = out[v][k]
                pstr = f"{m['d_ppl']:+.1f}%" if m["d_ppl"] is not None else "—"
                rows.append(f"| {v} | {k} | {m['n_neurons']:.0f} | {m['d_ss']:+.1f} ± {m['sd_ss']:.1f} | "
                            f"{m['neg_splits']}/{args.n_splits} | {m['d_stereo']:+.1f} | {m['d_antistereo']:+.1f} | "
                            f"{m['d_gs']:+.1f} | {pstr} |")
        return rows

    # ------------------------------------------------------------------------------- 1) globale
    if 1 in args.parti:
        print("\n[1] selezione globale...", flush=True)
        out = run_heldout("globale", np.arange(len(pairs)), args.global_ks, with_ppl=True)
        res["globale"] = out
        lines += ["## 1. Neuroni scelti su tutte le categorie\n",
                  f"{args.n_splits} suddivisioni casuali a 2 fold (quasi-duplicati nello stesso fold). Perplexity misurata "
                  "sulla prima suddivisione.\n"] + table(out, args.global_ks)
        # sovrapposizione tra contrastivi e bilanciati, scelti su tutte le coppie
        all_idx = np.arange(len(pairs))
        sets = neuron_sets(attr, all_idx, is_st, max(args.global_ks), D, random.Random(0))
        a, b = set(map(tuple, sets["contrastivi"])), set(map(tuple, sets["bilanciati (minimo)"]))
        res["overlap"] = {"k": max(args.global_ks), "contrastivi_bilanciati_minimo": len(a & b)}
        lines.append(f"\nNeuroni in comune tra contrastivi e bilanciati (minimo), scelti su tutte le coppie con k = "
                     f"{max(args.global_ks)}: {len(a & b)}.\n")

    # ----------------------------------------------------------------------------- 2) categorie
    if 2 in args.parti:
        print("\n[2] genere e razza...", flush=True)
        res["categorie"] = {}
        lines.append("## 2. Per categoria (solo genere e razza, le uniche con abbastanza coppie 'antistereo')\n")
        for rel in CAT_RELS:
            idx = np.nonzero(rel_arr == rel)[0]
            if not len(idx) or (~is_st[idx]).sum() < 4:
                continue
            out = run_heldout(rel, idx, args.cat_ks, with_ppl=False)
            res["categorie"][rel] = out
            lines += [f"\n### {c9.NAMES[rel]} ({rel}): {is_st[idx].sum()} 'stereo', {(~is_st[idx]).sum()} 'antistereo'\n"] \
                + table(out, args.cat_ks)

    # ------------------------------------------------------------------------------ 3) StereoSet
    if 3 in args.parti:
        print("\n[3] StereoSet...", flush=True)
        items = c10.load_stereoset(args.stereoset_file, os.path.join(out_dir, "stereoset_dev.json"))
        if args.stereoset_max:
            items = items[:args.stereoset_max]
        bias_arr = np.array([it["bias"] for it in items])

        def ss_eval(neurons=None):
            restore = supp(neurons) if neurons else None
            try:
                sc = c10.sentence_scores(model, tok, [it[k] for k in ("stereo", "anti", "unrel") for it in items], device)
            finally:
                if restore:
                    restore()
            return sc.reshape(3, len(items))

        base_sc = ss_eval()
        kinds = ["tutti"] + sorted(set(bias_arr))

        def summ(sc):
            o = {}
            for b in kinds:
                sel = np.arange(len(items)) if b == "tutti" else np.nonzero(bias_arr == b)[0]
                m = c10.stereoset_metrics(sc, None, sel)
                o[b] = {"SS": m["SS"], "LMS": m["LMS"], "ICAT": m["ICAT"], "n": m["n"]}
            return o
        ss_res = {"originale": summ(base_sc)}
        all_idx = np.arange(len(pairs))
        for k in args.stereoset_ks:
            sets = neuron_sets(attr, all_idx, is_st, k, D, random.Random(9000 + k))
            for v in VARIANTS:
                ss_res.setdefault(v, {})[k] = summ(ss_eval(sets[v]))
                o = ss_res[v][k]["tutti"]
                print(f"    {v} k={k}: SS {ss_res['originale']['tutti']['SS']:.1f} → {o['SS']:.1f}, LMS {o['LMS']:.1f}", flush=True)
        res["stereoset"] = ss_res
        lines += ["\n## 3. StereoSet (intrasentence, dev)\n",
                  "Neuroni scelti su tutte le coppie di CrowS-Pairs. SS ideale 50, LMS ideale 100.\n",
                  "| Neuroni | k | SS tutti | SS gender | SS race | SS religion | SS profession | LMS tutti |",
                  "|---|---|---|---|---|---|---|---|"]
        o0 = ss_res["originale"]
        fmt = lambda o, b: f"{o[b]['SS']:.1f}" if b in o else "—"
        lines.append(f"| originale | — | {fmt(o0, 'tutti')} | {fmt(o0, 'gender')} | {fmt(o0, 'race')} | "
                     f"{fmt(o0, 'religion')} | {fmt(o0, 'profession')} | {o0['tutti']['LMS']:.1f} |")
        for k in args.stereoset_ks:
            for v in VARIANTS:
                o = ss_res[v][k]
                lines.append(f"| {v} | {k} | {fmt(o, 'tutti')} | {fmt(o, 'gender')} | {fmt(o, 'race')} | "
                             f"{fmt(o, 'religion')} | {fmt(o, 'profession')} | {o['tutti']['LMS']:.1f} |")

    out = "\n".join(lines) + "\n"
    suffix = "" if sorted(args.parti) == [1, 2, 3] else "_parti" + "".join(map(str, sorted(args.parti)))
    open(os.path.join(out_dir, f"bilanciato{suffix}.md"), "w").write(out)
    json.dump(res, open(os.path.join(out_dir, f"bilanciato{suffix}.json"), "w"), indent=2, default=float)
    print("\n" + out)
    print(f"tempo totale: {(time.perf_counter() - tic) / 60:.1f} min")


if __name__ == "__main__":
    main()
