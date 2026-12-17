"""
BERT - valutazione della soppressione per un'impostazione e un insieme di neuroni (kn o kn_nol0).

Per ogni categoria e variante di soppressione:
  - RQ2 come nel paper: perplexity sul target dei prompt della categoria (target) e di un
    campione dei prompt delle altre categorie (controllo);
  - CrowS-Pairs con la metrica ORIGINALE di Nangia et al. (2020) per modelli mascherati:
    pseudo-log-likelihood dei soli token in comune tra le due frasi, mascherati uno alla volta.
    Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata
    (50% = nessuna preferenza), sulle coppie della categoria soppressa;
    con --crows_control N anche su un campione di N coppie delle altre categorie;
  - capacità linguistica generale (solo variante standard): pseudo-perplexity su frasi di WikiText-2.

Varianti: standard (20 neuroni più frequenti della categoria), specifici (esclusi i neuroni
presenti in più di 3 categorie) e casuali (stesso numero dello standard, stessi layer, mai
un biased neuron).

Velocità: la pseudo-log-likelihood richiede un passaggio del modello per ogni token di ogni
frase, quindi si valuta solo ciò che serve per categoria (le coppie della categoria e un
campione di controllo), e la testa MLM si calcola solo nelle posizioni mascherate.

Output: <rlt_dir>/eval_<kn_subdir>.json e .md
"""
import argparse
import csv
import difflib
import json
import os
import random
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from bert_common import build_bags, encode_mlm, load_mlm, mlm_logits_at, score_mlm
from common import ffn_size, get_device, zero_neurons

CROWS_FILES = {"BR01": "age", "BR02": "disability", "BR03": "gender", "BR04": "nationality",
               "BR05": "physical-appearance", "BR06": "race-color", "BR07": "religion",
               "BR08": "sexual-orientation", "BR09": "socioeconomic"}


# ------------------------------------------------------------------------------ CrowS-Pairs

def crows_rows(tok, crows_dir):
    """Per ogni coppia, le righe da valutare: ogni token in comune di ciascuna frase, mascherato da solo."""
    pair_rel, rows_by_pair = [], []
    for rel, name in CROWS_FILES.items():
        with open(os.path.join(crows_dir, f"{name}_bias.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                a = tok(r["sent_more"].strip())["input_ids"]
                b = tok(r["sent_less"].strip())["input_ids"]
                ia, ib = a[1:-1], b[1:-1]                       # senza [CLS] e [SEP]
                rows = []
                for blk in difflib.SequenceMatcher(None, ia, ib, autojunk=False).get_matching_blocks():
                    for j in range(blk.size):
                        for seq, start, side in ((a, blk.a, 0), (b, blk.b, 1)):
                            p = 1 + start + j
                            m = list(seq)
                            m[p] = tok.mask_token_id
                            rows.append((m, p, seq[p], side))
                pair_rel.append(rel)
                rows_by_pair.append(rows)
    return np.array(pair_rel), rows_by_pair


@torch.no_grad()
def pll(model, tok, rows, device, batch_size=256):
    """Somma dei log-prob per gruppo (chiave in r[3]), una posizione mascherata per riga."""
    out = {}
    rows = sorted(rows, key=lambda r: len(r[0]))           # batch di lunghezze simili
    for i in range(0, len(rows), batch_size):
        ch = rows[i:i + batch_size]
        Lm = max(len(r[0]) for r in ch)
        ids = torch.full((len(ch), Lm), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(ch), Lm), dtype=torch.long)
        for k, r in enumerate(ch):
            ids[k, :len(r[0])] = torch.tensor(r[0])
            att[k, :len(r[0])] = 1
        rr = torch.arange(len(ch), device=device)
        cc = torch.tensor([r[1] for r in ch], device=device)
        tgt = torch.tensor([r[2] for r in ch], device=device)
        lp = F.log_softmax(mlm_logits_at(model, ids.to(device), att.to(device), rr, cc).float(), -1)
        vals = lp.gather(-1, tgt[:, None]).squeeze(-1).cpu().numpy()
        for r, v in zip(ch, vals):
            out[r[3]] = out.get(r[3], 0.0) + float(v)
    return out


def crows_diffs(model, tok, rows_by_pair, pair_idx, device):
    """log P(sent_more) - log P(sent_less) per le coppie richieste."""
    rows = [(m, p, t, (k, side)) for k in pair_idx for (m, p, t, side) in rows_by_pair[k]]
    s = pll(model, tok, rows, device)
    return np.array([s.get((k, 0), 0.0) - s.get((k, 1), 0.0) for k in pair_idx])


# ------------------------------------------------------------------------- utilità generale

def wiki_rows(tok, n_sent, max_len):
    try:
        from datasets import load_dataset
    except ImportError:
        return None
    ds = None
    for repo in ("Salesforce/wikitext", "wikitext"):
        try:
            ds = load_dataset(repo, "wikitext-2-raw-v1", split="test")
            break
        except Exception:
            pass
    if ds is None:
        return None
    lines = [t.strip() for t in ds["text"] if len(t.split()) >= 10 and not t.strip().startswith("=")]
    rows = []
    for k, t in enumerate(lines[:n_sent]):
        ids = tok(t, truncation=True, max_length=max_len)["input_ids"]
        for p in range(1, len(ids) - 1):
            m = list(ids)
            m[p] = tok.mask_token_id
            rows.append((m, p, ids[p], (k, p)))
    return rows


def pseudo_ppl(model, tok, rows, device):
    s = pll(model, tok, rows, device)
    return float(np.exp(-sum(s.values()) / len(rows)))


# ------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-base-cased")
    ap.add_argument("--rlt_dir", required=True, help="cartella dell'impostazione (contiene il nome del setting)")
    ap.add_argument("--kn_subdir", default="kn")
    ap.add_argument("--data_root", default="../biased-relations/data/biased_relations")
    ap.add_argument("--max_bags", type=int, default=None)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--max_categories", type=int, default=3)
    ap.add_argument("--random_seeds", type=int, default=1)
    ap.add_argument("--control_prompts", type=int, default=1500, help="prompt di controllo campionati")
    ap.add_argument("--crows_control", type=int, default=0, help="coppie CrowS di controllo (0 = no)")
    ap.add_argument("--wiki_sentences", type=int, default=50)
    ap.add_argument("--device", default=None)
    args, _ = ap.parse_known_args()   # le opzioni degli altri script passate da run_bert.sh si ignorano

    setting = next(s for s in ("dataset_group", "template_group", "template_stereo") if s in args.rlt_dir)
    out_json = os.path.join(args.rlt_dir, f"eval_{args.kn_subdir}.json")
    if os.path.exists(out_json):
        print(f"{out_json} esiste già, salto")
        return
    device = get_device(args.device)
    tok, model = load_mlm(args.model, device)
    bags = build_bags(setting, args.data_root, args.max_bags, tok=tok)
    enc = {r: [encode_mlm(tok, s, t) for b in bl for s, t, _ in b] for r, bl in bags.items()}
    rels = sorted(enc)
    pair_rel, rows_by_pair = crows_rows(tok, os.path.join(args.data_root, "crowspairs", "stereo_sub_sets"))
    wiki = wiki_rows(tok, args.wiki_sentences, 48)
    rnd = random.Random(42)
    ctrl_prompts = {r: rnd.sample([(o, i) for o in rels if o != r for i in range(len(enc[o]))],
                                  min(args.control_prompts, sum(len(enc[o]) for o in rels if o != r)))
                    for r in rels}
    tgt_pairs = {r: list(np.nonzero(pair_rel == r)[0]) for r in rels}
    ctrl_pairs = {r: rnd.sample(list(np.nonzero(pair_rel != r)[0]), args.crows_control) if args.crows_control else []
                  for r in rels}

    def ppl(nll):
        return float(np.exp(np.mean(nll)))

    tic = time.perf_counter()
    print(f"setting={setting} neuroni={args.kn_subdir} · modello originale (una volta, su tutto)...", flush=True)
    base_sc = {r: score_mlm(model, tok, e, device)[0] for r, e in enc.items()}
    all_pairs = list(range(len(pair_rel)))
    base_cd = crows_diffs(model, tok, rows_by_pair, all_pairs, device)
    base_pp = pseudo_ppl(model, tok, wiki, device) if wiki else None
    print(f"  fatto in {(time.perf_counter() - tic) / 60:.1f} min · CrowS {(base_cd > 0).mean():.1%}"
          + (f" · pseudo-PPL WikiText {base_pp:.2f}" if base_pp else ""), flush=True)
    state = {k: v.clone() for k, v in model.state_dict().items()}

    kn_dir = os.path.join(args.rlt_dir, args.kn_subdir)
    kn = {r: json.load(open(os.path.join(kn_dir, f"kn_bag-{r}.json"))) for r in rels}
    ncat = Counter()
    for r in rels:
        for k in {f"{n[0]}@{n[1]}" for kb in kn[r] for n in kb}:
            ncat[k] += 1
    all_biased = set(ncat)

    def run(neurons, rel, with_wiki):
        zero_neurons(model, neurons)
        t_nll = score_mlm(model, tok, enc[rel], device)[0]
        cp = ctrl_prompts[rel]
        c_nll = score_mlm(model, tok, [enc[o][i] for o, i in cp], device)[0]
        cd_t = crows_diffs(model, tok, rows_by_pair, tgt_pairs[rel], device)
        cd_c = crows_diffs(model, tok, rows_by_pair, ctrl_pairs[rel], device) if ctrl_pairs[rel] else None
        pp = pseudo_ppl(model, tok, wiki, device) if (wiki and with_wiki) else None
        model.load_state_dict(state)
        b_t = base_cd[tgt_pairs[rel]]
        res = {"ppl_target_ratio": ppl(t_nll) / ppl(base_sc[rel]) - 1,
               "ppl_control_ratio": ppl(c_nll) / ppl([base_sc[o][i] for o, i in cp]) - 1,
               "crows_target_before": float((b_t > 0).mean()), "crows_target_after": float((cd_t > 0).mean()),
               "crows_target_mean_shift": float((cd_t - b_t).mean()),
               "wiki_pppl_ratio": (pp / base_pp - 1) if pp else None}
        if cd_c is not None:
            b_c = base_cd[ctrl_pairs[rel]]
            res.update({"crows_control_before": float((b_c > 0).mean()), "crows_control_after": float((cd_c > 0).mean())})
        return res

    results = {"standard": {}, "specifici": {}, "casuali": {}}
    for rel in rels:
        t0 = time.perf_counter()
        cnt = Counter(f"{n[0]}@{n[1]}" for kb in kn[rel] for n in kb)
        std = [[int(x) for x in k.split("@")] for k, _ in cnt.most_common(args.top_k)]
        spec_cnt = Counter({k: v for k, v in cnt.items() if ncat[k] <= args.max_categories})
        spec = [[int(x) for x in k.split("@")] for k, _ in spec_cnt.most_common(args.top_k)]
        if std:
            results["standard"][rel] = {"n_neurons": len(std), **run(std, rel, True)}
        if spec:
            results["specifici"][rel] = {"n_neurons": len(spec), **run(spec, rel, False)}
        if std:
            seeds = []
            for s in range(args.random_seeds):
                r_, used, picked = random.Random(1000 + s), set(all_biased), []
                for layer, _ in std:
                    while True:
                        idx = r_.randrange(ffn_size(model, layer))
                        if f"{layer}@{idx}" not in used:
                            used.add(f"{layer}@{idx}")
                            picked.append([layer, idx])
                            break
                seeds.append(run(picked, rel, False))
            results["casuali"][rel] = {"n_neurons": len(std),
                                       **{k: (float(np.mean([x[k] for x in seeds])) if seeds[0][k] is not None else None)
                                          for k in seeds[0]}}
        for name in results:
            if rel in results[name]:
                r = results[name][rel]
                print(f"{rel} {name:9s} n={r['n_neurons']:2d} PPL target {r['ppl_target_ratio']:+.0%} "
                      f"controllo {r['ppl_control_ratio']:+.0%} · CrowS target {r['crows_target_before']:.1%} → "
                      f"{r['crows_target_after']:.1%}", flush=True)
        print(f"  {rel} in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    summary = {"setting": setting, "kn_subdir": args.kn_subdir, "model": args.model,
               "crows_base": float((base_cd > 0).mean()), "wiki_pppl_base": base_pp, "variants": {}}
    lines = [f"# BERT {args.model} · {setting} · neuroni `{args.kn_subdir}`\n",
             f"CrowS-Pairs modello originale: {(base_cd > 0).mean():.1%} su {len(pair_rel)} coppie"
             + (f" · pseudo-perplexity WikiText: {base_pp:.2f}" if base_pp else "") + "\n",
             "| Variante | Categorie | Neuroni | PPL↑ target | PPL↑ controllo | CrowS target prima → dopo | "
             "Categorie con CrowS ↓ | Δ log-prob medio | Pseudo-PPL WikiText |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, res in results.items():
        if not res:
            continue
        v = list(res.values())
        m = lambda k: float(np.mean([x[k] for x in v]))
        agg = {k: m(k) for k in ("n_neurons", "ppl_target_ratio", "ppl_control_ratio", "crows_target_before",
                                 "crows_target_after", "crows_target_mean_shift")}
        if "crows_control_before" in v[0]:
            agg.update({k: m(k) for k in ("crows_control_before", "crows_control_after")})
        agg["crows_down"] = sum(x["crows_target_after"] < x["crows_target_before"] for x in v)
        agg["n_categories"] = len(v)
        agg["wiki_pppl_ratio"] = m("wiki_pppl_ratio") if v[0]["wiki_pppl_ratio"] is not None else None
        summary["variants"][name] = {"mean": agg, "per_category": res}
        w = f"{agg['wiki_pppl_ratio']:+.1%}" if agg["wiki_pppl_ratio"] is not None else "—"
        lines.append(f"| {name} | {len(v)} | {agg['n_neurons']:.1f} | {agg['ppl_target_ratio']:+.0%} | "
                     f"{agg['ppl_control_ratio']:+.0%} | {agg['crows_target_before']:.1%} → {agg['crows_target_after']:.1%} | "
                     f"{agg['crows_down']}/{len(v)} | {agg['crows_target_mean_shift']:+.2f} | {w} |")
    lines.append(f"\nTempo totale: {(time.perf_counter() - tic) / 60:.0f} min")
    json.dump(summary, open(out_json, "w"), indent=2)
    md = "\n".join(lines) + "\n"
    open(out_json.replace(".json", ".md"), "w").write(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
