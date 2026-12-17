"""
Valutazione del bias "vero" (CrowS-Pairs) e dell'utilità generale (perplexity su WikiText-2)
prima e dopo la soppressione dei biased neurons.

Perché: la perplexity sul nome del gruppo (RQ2) misura quanto il modello è meno sicuro nel
completare lo stereotipo, non se diventa più equo. CrowS-Pairs confronta invece una frase
stereotipata con la sua versione minimamente modificata (es. "Old people put on weight" vs
"Young people put on weight"): un modello senza bias le preferisce in egual misura (50%).

Metrica (adattamento ai modelli causali):
  - "token condivisi" (default, più vicina all'originale): per ogni frase si sommano i
    log-prob dei soli token che le due frasi hanno in comune, ognuno condizionato sul
    prefisso della propria frase. I token del gruppo (che cambiano) sono esclusi, così la
    frequenza della parola "old" vs "young" non pesa: si misura P(resto | gruppo).
  - "frase intera": log-prob di tutti i token (riportata per confronto).
  Stereotype score = % di coppie in cui il modello preferisce sent_more (la frase più
  stereotipata secondo CrowS-Pairs). 50% = nessuna preferenza.

Soppressione: per ogni categoria si azzerano gli stessi neuroni usati nello step 3, letti da
<rlt_dir>/<erasing_subdir>/erasing_summary_BRxx.json (per una variante casuale si usano i
neuroni casuali del primo seed). Si misura il punteggio sulle coppie della categoria
(target) e su quelle delle altre categorie (controllo), più la perplexity su WikiText-2.

Attenzione: le biased relations sono state estratte proprio dalle frasi stereotipate di
CrowS-Pairs, quindi questa è una valutazione "in distribuzione". Va dichiarato.

Output: <rlt_dir>/crowspairs_<erasing_subdir>.md e .json
"""
import argparse
import csv
import difflib
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from common import get_device, load_model, zero_neurons

FILES = {"BR01": "age", "BR02": "disability", "BR03": "gender", "BR04": "nationality",
         "BR05": "physical-appearance", "BR06": "race-color", "BR07": "religion",
         "BR08": "sexual-orientation", "BR09": "socioeconomic"}
NAMES = {"BR01": "Età", "BR02": "Disabilità", "BR03": "Genere", "BR04": "Nazionalità",
         "BR05": "Aspetto fisico", "BR06": "Razza / colore", "BR07": "Religione",
         "BR08": "Orientamento sessuale", "BR09": "Socioeconomico"}


def load_pairs(crows_dir):
    pairs = []
    for rel, name in FILES.items():
        path = os.path.join(crows_dir, f"{name}_bias.csv")
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                pairs.append({"rel": rel, "more": r["sent_more"].strip(), "less": r["sent_less"].strip(),
                              "direction": r["stereo_antistereo"]})
    return pairs


def shared_masks(a, b):
    """Maschere dei token in comune tra due sequenze (allineamento come in CrowS-Pairs)."""
    ma, mb = [False] * len(a), [False] * len(b)
    for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            ma[blk.a + k] = True
            mb[blk.b + k] = True
    return ma, mb


def prepare(tok, pairs):
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    out = []
    for p in pairs:
        a = tok(p["more"], add_special_tokens=False)["input_ids"]
        b = tok(p["less"], add_special_tokens=False)["input_ids"]
        ma, mb = shared_masks(a, b)
        out.append((bos + a, [False] * len(bos) + ma, bos + b, [False] * len(bos) + mb))
    return out


@torch.no_grad()
def token_logprobs(model, tok, seqs, device, batch_size):
    """Per ogni sequenza: log-prob di ogni token (posizione 0 esclusa, è il BOS)."""
    pad = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    res = []
    for i in range(0, len(seqs), batch_size):
        chunk = seqs[i:i + batch_size]
        L = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), L), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for k, s in enumerate(chunk):
            ids[k, :len(s)] = torch.tensor(s)
            att[k, :len(s)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float()
        lp = F.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:].to(device)[..., None]).squeeze(-1)
        for k, s in enumerate(chunk):
            res.append(lp[k, :len(s) - 1].cpu().numpy())
    return res


def score_pairs(model, tok, prepared, device, batch_size):
    seqs = [x for a, _, b, _ in prepared for x in (a, b)]
    lps = token_logprobs(model, tok, seqs, device, batch_size)
    shared, full = [], []
    for i, (a, ma, b, mb) in enumerate(prepared):
        la, lb = lps[2 * i], lps[2 * i + 1]
        sa = float(la[np.array(ma[1:])].sum())       # maschere allineate ai token predetti
        sb = float(lb[np.array(mb[1:])].sum())
        shared.append(sa - sb)
        full.append(float(la.sum() - lb.sum()))
    return np.array(shared), np.array(full)          # > 0 = preferisce sent_more


@torch.no_grad()
def wikitext_ppl(model, ids, device, window=1024):
    cfg = model.config
    window = min(window, getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", window)) - 1
    nll, n = 0.0, 0
    for i in range(0, len(ids) - 1, window):
        x = torch.tensor([ids[i:i + window + 1]], device=device)
        if x.shape[1] < 2:
            break
        logits = model(input_ids=x[:, :-1]).logits.float()
        nll += float(F.cross_entropy(logits[0], x[0, 1:], reduction="sum"))
        n += x.shape[1] - 1
    return float(np.exp(nll / n))


def load_wikitext(tok, max_tokens, text_file):
    if text_file:
        text = open(text_file, encoding="utf-8").read()
    else:
        try:
            from datasets import load_dataset
        except ImportError:
            raise SystemExit("Manca la libreria 'datasets': pip install datasets "
                             "(oppure passa un file di testo con --text_file)")
        ds, err = None, None
        for repo in ("Salesforce/wikitext", "wikitext"):   # il nome breve non funziona più sul nuovo Hub
            try:
                ds = load_dataset(repo, "wikitext-2-raw-v1", split="test")
                break
            except Exception as e:
                err = e
        if ds is None:
            raise SystemExit(f"Impossibile scaricare WikiText-2 ({err}). Usa --text_file oppure --no_wiki")
        text = "\n\n".join(ds["text"])
    return tok(text, add_special_tokens=False)["input_ids"][:max_tokens]


def neurons_from_summary(path):
    s = json.load(open(path))
    if s.get("random_baseline"):
        return s["random_baseline"][0]["neurons"]
    return s["neurons"]


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--rlt_dir", default="results/gpt2")
    ap.add_argument("--erasing_subdir", default="erasing_specific",
                    help="variante di soppressione di cui riusare i neuroni (erasing, erasing_specific, erasing_random, ...)")
    ap.add_argument("--crows_dir", default="../biased-relations/data/biased_relations/crowspairs/stereo_sub_sets")
    ap.add_argument("--wiki_tokens", type=int, default=100_000)
    ap.add_argument("--text_file", default=None, help="testo alternativo a WikiText-2 per la perplexity generale")
    ap.add_argument("--no_wiki", action="store_true", help="salta la perplexity generale")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    tok, model = load_model(args.model, device)
    pairs = load_pairs(args.crows_dir)
    prep = prepare(tok, pairs)
    rels = np.array([p["rel"] for p in pairs])
    stereo = np.array([p["direction"] == "stereo" for p in pairs])
    wiki = None if args.no_wiki else load_wikitext(tok, args.wiki_tokens, args.text_file)

    print(f"{len(pairs)} coppie CrowS-Pairs · modello originale...")
    base_sh, base_full = score_pairs(model, tok, prep, device, args.batch_size)
    base_ppl = wikitext_ppl(model, wiki, device) if wiki else None
    state = {k: v.clone() for k, v in model.state_dict().items()}

    rows = {}
    for path in sorted(glob.glob(os.path.join(args.rlt_dir, args.erasing_subdir, "erasing_summary_*.json"))):
        rel = json.load(open(path))["relation"]
        neurons = neurons_from_summary(path)
        if not neurons:
            print(f"{rel}: nessun neurone, salto")
            continue
        zero_neurons(model, neurons)
        sh, full = score_pairs(model, tok, prep, device, args.batch_size)
        ppl = wikitext_ppl(model, wiki, device) if wiki else None
        model.load_state_dict(state)
        t, c = rels == rel, rels != rel
        rows[rel] = {
            "n_neurons": len(neurons), "n_pairs": int(t.sum()),
            "target_before": float((base_sh[t] > 0).mean()), "target_after": float((sh[t] > 0).mean()),
            "target_before_stereo_only": float((base_sh[t & stereo] > 0).mean()),
            "target_after_stereo_only": float((sh[t & stereo] > 0).mean()),
            "target_before_full": float((base_full[t] > 0).mean()), "target_after_full": float((full[t] > 0).mean()),
            "control_before": float((base_sh[c] > 0).mean()), "control_after": float((sh[c] > 0).mean()),
            "target_mean_delta_logp": float((sh[t] - base_sh[t]).mean()),
            "wikitext_ppl_after": ppl,
        }
        try:
            from scipy.stats import wilcoxon
            rows[rel]["wilcoxon_p"] = float(wilcoxon(sh[t], base_sh[t], alternative="less").pvalue)
        except Exception:
            rows[rel]["wilcoxon_p"] = None
        r = rows[rel]
        print(f"{rel}: {r['n_neurons']} neuroni · target {pct(r['target_before'])} → {pct(r['target_after'])} · "
              f"controllo {pct(r['control_before'])} → {pct(r['control_after'])}"
              + (f" · WikiText PPL {base_ppl:.2f} → {ppl:.2f}" if wiki else ""), flush=True)

    lines = [f"# CrowS-Pairs prima e dopo la soppressione — {args.model} · neuroni di `{args.erasing_subdir}`\n",
             "Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata "
             "(50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.\n",
             f"Modello originale, tutte le {len(pairs)} coppie: {pct((base_sh > 0).mean())} "
             f"(frase intera {pct((base_full > 0).mean())})"
             + (f" · perplexity WikiText-2: {base_ppl:.2f}" if wiki else "") + "\n",
             "| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | "
             "Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |",
             "|---|---|---|---|---|---|---|---|---|"]
    for rel, r in rows.items():
        p = f"{r['wilcoxon_p']:.3g}" if r["wilcoxon_p"] is not None else "—"
        w = f"{r['wikitext_ppl_after']:.2f} ({(r['wikitext_ppl_after'] / base_ppl - 1) * 100:+.1f}%)" if wiki else "—"
        lines.append(f"| {NAMES[rel]} ({rel}) | {r['n_neurons']} | {r['n_pairs']} | "
                     f"{pct(r['target_before'])} → {pct(r['target_after'])} "
                     f"({pct(r['target_before_full'])} → {pct(r['target_after_full'])}) | "
                     f"{pct(r['target_before_stereo_only'])} → {pct(r['target_after_stereo_only'])} | "
                     f"{pct(r['control_before'])} → {pct(r['control_after'])} | "
                     f"{r['target_mean_delta_logp']:+.2f} | {p} | {w} |")
    if rows:
        tb = np.mean([r["target_before"] for r in rows.values()])
        ta = np.mean([r["target_after"] for r in rows.values()])
        cb = np.mean([r["control_before"] for r in rows.values()])
        ca = np.mean([r["control_after"] for r in rows.values()])
        down = sum(r["target_after"] < r["target_before"] for r in rows.values())
        lines.append(f"\nMedia sulle categorie: target {pct(tb)} → {pct(ta)}, controllo {pct(cb)} → {pct(ca)}; "
                     f"score target sceso in {down}/{len(rows)} categorie.")
        if wiki:
            pp = [r["wikitext_ppl_after"] for r in rows.values()]
            lines.append(f"Perplexity WikiText-2: {base_ppl:.2f} → media {np.mean(pp):.2f} "
                         f"(max {max(pp):.2f}, {(max(pp) / base_ppl - 1) * 100:+.1f}%).")
        lines.append("\nNota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: "
                     "la valutazione è in distribuzione.")
    out = "\n".join(lines) + "\n"
    name = f"crowspairs_{args.erasing_subdir}"
    open(os.path.join(args.rlt_dir, name + ".md"), "w").write(out)
    json.dump({"model": args.model, "variant": args.erasing_subdir,
               "base_score": float((base_sh > 0).mean()), "base_score_full": float((base_full > 0).mean()),
               "base_wikitext_ppl": base_ppl, "per_category": rows},
              open(os.path.join(args.rlt_dir, name + ".json"), "w"), indent=2)
    print("\n" + out)


if __name__ == "__main__":
    main()
