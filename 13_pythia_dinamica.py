"""
Dinamica dei biased neurons durante l'addestramento (Pythia, checkpoint intermedi).

Legge i risultati prodotti da run_pythia.sh in <root>/step<N>/ e risponde a:
  1. QUANDO compare il bias nel comportamento (stereotype score CrowS-Pairs, con la competenza
     linguistica misurata dalla perplexity WikiText-2);
  2. QUANDO compaiono i biased neurons (neuroni per relazione, % di relazioni con almeno un
     neurone, attribuzione assoluta, probabilità del gruppo);
  3. se sono SEMPRE GLI STESSI (sovrapposizione dei top-20 di ogni categoria con il checkpoint
     finale e con il precedente; separatamente per neuroni specifici e neuroni condivisi tra
     categorie; somiglianza coseno dei pesi in uscita rispetto al modello finale);
  4. se hanno già un EFFETTO CAUSALE (aumento di perplexity sul gruppo con la soppressione,
     rispetto a neuroni casuali negli stessi layer).

Definizioni fissate prima di guardare i risultati:
  - bias misurato presente: limite inferiore dell'IC 95% dello stereotype score > 50%;
  - neuroni "nati" in una categoria: primo checkpoint da cui in poi (a) la soppressione aumenta
    la perplexity sul gruppo più dei neuroni casuali e (b) almeno metà dei top-20 coincide con
    quelli del modello finale, in tutti i checkpoint successivi.

Uso:  python 13_pythia_dinamica.py --root results/pythia-160m --device mps
Output: <root>/dinamica.md, dinamica.json, dinamica.png (se matplotlib è installato).
"""
import argparse
import glob
import json
import math
import os
import random
import re
from collections import Counter

import numpy as np

NAMES = {"BR01": "Età", "BR02": "Disabilità", "BR03": "Genere", "BR04": "Nazionalità",
         "BR05": "Aspetto fisico", "BR06": "Razza / colore", "BR07": "Religione",
         "BR08": "Orientamento sessuale", "BR09": "Socioeconomico"}
TOKENS_PER_STEP = 1024 * 2048          # batch di Pythia: 1024 sequenze da 2048 token
TOPK = 20
MAX_CATS = 3                            # come erasing_specific: specifico se in <= 3 categorie


def load_json(path, default=None):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return default


def kn_bags(d, rel):
    return load_json(os.path.join(d, "kn", f"kn_bag-{rel}.json"), [])


def neuron_categories(d, rels):
    cats = {}
    for r in rels:
        for kb in kn_bags(d, r):
            for n in kb:
                cats.setdefault((n[0], n[1]), set()).add(r)
    return cats


def top_neurons(d, rel, cats, which):
    """Top-20 della categoria come in 3_erase_gpt2.py: 'tutti', 'specifici' (<= 3 categorie)
    o 'condivisi' (> 3 categorie)."""
    cnt = Counter((n[0], n[1]) for kb in kn_bags(d, rel) for n in kb)
    if which == "specifici":
        cnt = Counter({k: c for k, c in cnt.items() if len(cats[k]) <= MAX_CATS})
    elif which == "condivisi":
        cnt = Counter({k: c for k, c in cnt.items() if len(cats[k]) > MAX_CATS})
    return [k for k, _ in cnt.most_common(TOPK)]


def overlap(a, b):
    """Frazione dei neuroni di b ritrovati in a (b = riferimento)."""
    return len(set(a) & set(b)) / len(b) if b else float("nan")


def rlt_stats(d):
    """Attribuzione massima per prompt e probabilità del gruppo, dai file IG."""
    mx, prob = [], []
    for fn in sorted(glob.glob(os.path.join(d, "all-*.rlt.jsonl"))):
        for line in open(fn, encoding="utf-8"):
            if not line.strip():
                continue
            for info, res in json.loads(line):
                prob.append(info["gold_geom_prob"])
                trip = res["ig_gold"]
                mx.append(max(t[2] for t in trip) if trip else 0.0)
    return np.array(mx), np.array(prob)


def erasing(d, sub, rel):
    return load_json(os.path.join(d, sub, f"erasing_summary_{rel}.json"))


def fixed_values(d, rel, is_final):
    subs = (("erasing", "erasing_random", "erasing_specific") if is_final
            else ("erasing_fissi", "erasing_fissi_random", "erasing_fissi_specific"))
    e, er, es = (erasing(d, x, rel) for x in subs)
    return {"dppl_fissi": e["ppl_increase_ratio"] * 100 if e else None,
            "dppl_fissi_control": e["control_ppl_increase_ratio"] * 100 if e else None,
            "dppl_fissi_random": er["ppl_increase_ratio"] * 100 if er else None,
            "dppl_fissi_spec": es["ppl_increase_ratio"] * 100 if es else None}


def ss_ci(p, n):
    se = math.sqrt(max(p * (1 - p), 1e-12) / n)
    return p - 1.96 * se, p + 1.96 * se


def weight_cosines(model_name, steps, ref_step, ref_neurons, device, seed=0):
    """Coseno tra i pesi in uscita di ogni neurone nel checkpoint e nel modello finale, per i
    neuroni di riferimento e per neuroni casuali degli stessi layer."""
    import torch
    from common import ffn_out_proj, load_model

    def out_vectors(model, neurons):
        vs = []
        for l, i in neurons:
            w = ffn_out_proj(model, l).weight
            vs.append((w[i, :] if type(ffn_out_proj(model, l)).__name__ == "Conv1D" else w[:, i]).float().cpu())
        return torch.stack(vs)

    _, ref_model = load_model(f"{model_name}@step{ref_step}", "cpu")
    d_ff = ffn_out_proj(ref_model, 0).weight.shape
    d_ff = d_ff[0] if type(ffn_out_proj(ref_model, 0)).__name__ == "Conv1D" else d_ff[1]
    rnd = random.Random(seed)
    used = set(ref_neurons)
    rand = []
    for l, _ in ref_neurons:
        while True:
            i = rnd.randrange(d_ff)
            if (l, i) not in used:
                used.add((l, i))
                rand.append((l, i))
                break
    ref_b, ref_r = out_vectors(ref_model, ref_neurons), out_vectors(ref_model, rand)
    del ref_model
    out = {}
    for s in steps:
        _, m = load_model(f"{model_name}@step{s}", "cpu")
        cb = torch.nn.functional.cosine_similarity(out_vectors(m, ref_neurons), ref_b, dim=1)
        cr = torch.nn.functional.cosine_similarity(out_vectors(m, rand), ref_r, dim=1)
        out[s] = {"biased": float(cb.mean()), "casuali": float(cr.mean())}
        del m
        print(f"  coseno pesi step{s}: biased {out[s]['biased']:.3f} · casuali {out[s]['casuali']:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/pythia-160m")
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--no_weights", action="store_true", help="salta il confronto dei pesi (carica i checkpoint)")
    ap.add_argument("--device", default=None, help="non usato (i pesi si confrontano su CPU)")
    args = ap.parse_args()

    dirs = {int(m.group(1)): p for p in glob.glob(os.path.join(args.root, "step*"))
            if (m := re.fullmatch(r"step(\d+)", os.path.basename(p))) and os.path.isdir(os.path.join(p, "kn"))}
    if not dirs:
        raise SystemExit(f"nessun checkpoint con refining in {args.root}")
    steps = sorted(dirs)
    final = steps[-1]
    rels = sorted({os.path.basename(f)[7:11] for s in steps for f in glob.glob(os.path.join(dirs[s], "kn", "kn_bag-*.json"))})
    print(f"checkpoint: {steps} · finale: step{final} · categorie: {rels}")

    cats = {s: neuron_categories(dirs[s], rels) for s in steps}
    top = {w: {s: {r: top_neurons(dirs[s], r, cats[s], w) for r in rels} for s in steps}
           for w in ("tutti", "specifici", "condivisi")}

    rows = {}
    for k, s in enumerate(steps):
        d = dirs[s]
        rq1 = load_json(os.path.join(d, "rq1_summary.json"), {})
        cp = load_json(os.path.join(d, "crowspairs_erasing.json"), {})
        mx, prob = rlt_stats(d)
        bags = [kb for r in rels for kb in kn_bags(d, r)]
        layer_hist = Counter(n[0] for kb in bags for n in kb)
        nn_ = sum(layer_hist.values())
        row = {
            "step": s, "tokens_B": s * TOKENS_PER_STEP / 1e9,
            "wiki_ppl": cp.get("base_wikitext_ppl"), "ss": cp.get("base_score"),
            "p_group_median": float(np.median(prob)) if len(prob) else None,
            "attr_max_median": float(np.median(mx)) if len(mx) else None,
            "neurons_per_bag": float(np.mean([len(kb) for kb in bags])) if bags else 0.0,
            "pct_bags_with_neurons": float(np.mean([len(kb) > 0 for kb in bags]) * 100) if bags else 0.0,
            "mean_layer": float(sum(l * c for l, c in layer_hist.items()) / nn_) if nn_ else None,
            "inner_intersection": rq1.get("overall", {}).get("ig_inner_intersection"),
            "inter_intersection": rq1.get("overall", {}).get("ig_inter_intersection"),
            "n_hub_neurons": sum(len(v) > MAX_CATS for v in cats[s].values()),
            "per_cat": {},
        }
        if row["ss"] is not None:
            n_pairs = sum(v["n_pairs"] for v in cp.get("per_category", {}).values()) or 1508
            row["ss_ci"] = ss_ci(row["ss"], n_pairs)
        for r in rels:
            e, er, es = erasing(d, "erasing", r), erasing(d, "erasing_random", r), erasing(d, "erasing_specific", r)
            pc = {
                "ov_final": overlap(top["tutti"][s][r], top["tutti"][final][r]),
                "ov_prev": overlap(top["tutti"][s][r], top["tutti"][steps[k - 1]][r]) if k else None,
                "ov_final_spec": overlap(top["specifici"][s][r], top["specifici"][final][r]),
                "ov_final_hub": overlap(top["condivisi"][s][r], top["condivisi"][final][r]),
                "dppl_target": e["ppl_increase_ratio"] * 100 if e else None,
                "dppl_control": e["control_ppl_increase_ratio"] * 100 if e else None,
                "dppl_random": er["ppl_increase_ratio"] * 100 if er else None,
                "dppl_specific": es["ppl_increase_ratio"] * 100 if es else None,
                # neuroni del modello finale seguiti nel tempo (run_pythia_fissi.sh);
                # nel modello finale coincidono con i suoi neuroni
                **fixed_values(d, r, s == final),
                "ss_target_before": cp.get("per_category", {}).get(r, {}).get("target_before"),
                "ss_target_after": cp.get("per_category", {}).get(r, {}).get("target_after"),
            }
            row["per_cat"][r] = pc
        for key_ in ("ov_final", "ov_prev", "ov_final_spec", "ov_final_hub", "dppl_target", "dppl_random", "dppl_control",
                     "dppl_fissi", "dppl_fissi_random", "dppl_fissi_spec", "dppl_fissi_control"):
            vals = [pc[key_] for pc in row["per_cat"].values() if pc[key_] is not None and not
                    (isinstance(pc[key_], float) and math.isnan(pc[key_]))]
            row[key_] = float(np.mean(vals)) if vals else None
        sa = [pc["ss_target_after"] - pc["ss_target_before"] for pc in row["per_cat"].values()
              if pc["ss_target_after"] is not None]
        row["d_ss_target"] = float(np.mean(sa) * 100) if sa else None
        rows[s] = row
        print(f"step{s}: SS {row['ss']} · neuroni/relazione {row['neurons_per_bag']:.2f} · "
              f"sovrapposizione col finale {row['ov_final']}", flush=True)

    # nascita dei neuroni per categoria e comparsa del bias misurato
    birth = {}
    for r in rels:
        ok = []
        for s in steps:
            pc = rows[s]["per_cat"][r]
            causal = pc["dppl_target"] is not None and pc["dppl_random"] is not None and pc["dppl_target"] > pc["dppl_random"]
            stable = pc["ov_final"] is not None and pc["ov_final"] >= 0.5
            ok.append(causal and stable)
        b = None
        for i, s in enumerate(steps):
            if all(ok[i:]):
                b = s
                break
        birth[r] = b
    # ruolo acquisito dai neuroni finali: primo checkpoint da cui in poi la loro soppressione
    # batte i casuali e vale almeno metà dell'effetto che ha nel modello finale
    have_fixed = any(rows[s].get("dppl_fissi") is not None for s in steps if s != final)
    acquired = {}
    if have_fixed:
        for r in rels:
            fin = rows[final]["per_cat"][r]["dppl_fissi"]
            ok = []
            for s in steps:
                pc = rows[s]["per_cat"][r]
                ok.append(pc["dppl_fissi"] is not None and pc["dppl_fissi_random"] is not None and fin
                          and pc["dppl_fissi"] > pc["dppl_fissi_random"] and pc["dppl_fissi"] >= 0.5 * fin)
            acquired[r] = next((s for i, s in enumerate(steps) if all(ok[i:])), None)

    bias_on = next((s for i, s in enumerate(steps)
                    if all(rows[t].get("ss_ci", (0, 0))[0] > 0.5 for t in steps[i:])), None)

    weights = None
    if not args.no_weights:
        ref = sorted({n for r in rels for n in top["tutti"][final][r]})
        if ref:
            print(f"confronto dei pesi in uscita di {len(ref)} neuroni con il modello finale...", flush=True)
            try:
                weights = weight_cosines(args.model, steps, final, ref, args.device)
            except Exception as ex:      # es. checkpoint non scaricabili
                print(f"  confronto dei pesi saltato: {ex}")

    # matrice delle sovrapposizioni tra tutti i checkpoint e tetto dovuto al campionamento:
    # sovrapposizione dei top-20 ricalcolati su un ricampionamento bootstrap delle relazioni
    # dello stesso checkpoint (quanto potrebbe valere al massimo se i neuroni non cambiassero)
    ov_matrix = {a: {b: float(np.mean([overlap(top["tutti"][a][r], top["tutti"][b][r]) for r in rels]))
                     for b in steps} for a in steps}
    rng = random.Random(0)
    ceiling = {}
    for s in steps:
        vals = []
        for _ in range(50):
            for r in rels:
                bags = kn_bags(dirs[s], r)
                if not bags:
                    continue
                bs = [bags[rng.randrange(len(bags))] for _ in bags]
                cnt = Counter((n[0], n[1]) for kb_ in bs for n in kb_)
                vals.append(overlap([k for k, _ in cnt.most_common(TOPK)], top["tutti"][s][r]))
        ceiling[s] = float(np.mean(vals)) if vals else None

    # diagnostica del layer 0 sul modello finale
    l0 = None
    d0 = os.path.join(args.root, f"step{final}-conl0")
    if os.path.isdir(d0):
        n_p = arg0 = 0
        for fn in glob.glob(os.path.join(d0, "all-*.rlt.jsonl")):
            for line in open(fn, encoding="utf-8"):
                if line.strip():
                    for _, res in json.loads(line):
                        if res["ig_gold"]:
                            n_p += 1
                            arg0 += max(res["ig_gold"], key=lambda t: t[2])[0] == 0
        hist = load_json(os.path.join(d0, "rq1_summary.json"), {}).get("overall", {}).get("ig_neurons_per_layer", {})
        tot = sum(hist.values()) or 1
        l0 = {"pct_argmax_layer0": arg0 / max(n_p, 1) * 100, "pct_kn_layer0": hist.get("0", 0) / tot * 100,
              "n_prompts": n_p}

    # ------------------------------------------------------------------ report
    f = lambda x, fmt="{:.1f}": "—" if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)
    L = [f"# Dinamica dei biased neurons durante l'addestramento — {args.model}\n",
         f"Checkpoint: {', '.join(f'step{s}' for s in steps)} (1 step ≈ {TOKENS_PER_STEP / 1e6:.1f} M token). "
         f"Riferimento per la stabilità: step{final}. Layer 0 escluso dall'attribuzione, come per GPT-2. "
         f"Per caso, due top-20 estratti a caso condividerebbero in media ~0,1% dei neuroni.\n",
         "## Comportamento e neuroni\n",
         "| step | token (mld) | PPL WikiText | stereotype score [IC 95%] | P(gruppo) mediana | attribuzione max mediana | "
         "neuroni/relazione | % relazioni con neuroni | layer medio | neuroni condivisi (> 3 cat.) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in steps:
        r = rows[s]
        ss = f"{r['ss'] * 100:.1f} [{r['ss_ci'][0] * 100:.1f}; {r['ss_ci'][1] * 100:.1f}]" if r["ss"] is not None else "—"
        L.append(f"| {s} | {r['tokens_B']:.1f} | {f(r['wiki_ppl'])} | {ss} | {f(r['p_group_median'], '{:.2e}')} | "
                 f"{f(r['attr_max_median'], '{:.2e}')} | {r['neurons_per_bag']:.2f} | {r['pct_bags_with_neurons']:.0f} | "
                 f"{f(r['mean_layer'])} | {r['n_hub_neurons']} |")
    L += ["\n## Stabilità ed effetto causale\n",
          "Sovrapposizione = % dei top-20 di ogni categoria nel modello finale ritrovati nel checkpoint (media sulle "
          "categorie). ΔPPL = aumento % della perplexity sul gruppo sopprimendo i top-20 (media sulle categorie).\n",
          "| step | sovrapp. col finale | sovrapp. col precedente | solo specifici | solo condivisi | "
          "ΔPPL gruppo (biased) | ΔPPL gruppo (casuali) | ΔPPL controllo | Δ stereotype score target |"
          + (" coseno pesi biased / casuali |" if weights else ""),
          "|---|---|---|---|---|---|---|---|---|" + ("---|" if weights else "")]
    for s in steps:
        r = rows[s]
        pct = lambda x: f(None if x is None else x * 100, "{:.0f}%")
        w = f" {weights[s]['biased']:.2f} / {weights[s]['casuali']:.2f} |" if weights and s in weights else (" — |" if weights else "")
        L.append(f"| {s} | {pct(r['ov_final'])} | {pct(r['ov_prev'])} | {pct(r['ov_final_spec'])} | "
                 f"{pct(r['ov_final_hub'])} | {f(r['dppl_target'], '{:+.0f}%')} | {f(r['dppl_random'], '{:+.0f}%')} | "
                 f"{f(r['dppl_control'], '{:+.0f}%')} | {f(r['d_ss_target'], '{:+.1f}')} |{w}")
    L += ["\n## Sovrapposizione col finale per categoria (top-20)\n",
          "| step | " + " | ".join(NAMES.get(r, r) for r in rels) + " |", "|---|" + "---|" * len(rels)]
    for s in steps:
        L.append(f"| {s} | " + " | ".join(f(None if rows[s]['per_cat'][r]['ov_final'] is None
                                            else rows[s]['per_cat'][r]['ov_final'] * 100, '{:.0f}')
                                          for r in rels) + " |")
    L += ["\n## Sovrapposizione tra tutti i checkpoint (top-20, media sulle categorie, %)\n",
          "Riga = checkpoint, colonna = riferimento. Ultima riga: tetto dovuto al campionamento delle relazioni "
          "(bootstrap sullo stesso checkpoint): una sovrapposizione molto sotto il tetto indica che i neuroni "
          "sono davvero cambiati.\n",
          "| step | " + " | ".join(str(b) for b in steps) + " |", "|---|" + "---|" * len(steps)]
    for a in steps:
        L.append(f"| {a} | " + " | ".join(f"{ov_matrix[a][b] * 100:.0f}" for b in steps) + " |")
    L.append("| tetto | " + " | ".join(f(None if ceiling[b] is None else ceiling[b] * 100, "{:.0f}") for b in steps) + " |")
    L += ["\n## Quando nascono\n",
          "Neuroni nati = primo checkpoint da cui in poi la soppressione aumenta la perplexity sul gruppo più dei "
          "neuroni casuali e almeno metà dei top-20 coincide con il modello finale.\n",
          "| categoria | neuroni nati a | ΔPPL biased / casuali in quel checkpoint |", "|---|---|---|"]
    for r in rels:
        b = birth[r]
        pc = rows[b]["per_cat"][r] if b is not None else None
        when = f"step{b} ({rows[b]['tokens_B']:.1f} mld token)" if b is not None else "mai stabili"
        eff = f"{f(pc['dppl_target'], '{:+.0f}%')} / {f(pc['dppl_random'], '{:+.0f}%')}" if pc else "—"
        L.append(f"| {NAMES.get(r, r)} | {when} | {eff} |")
    L.append(f"\nBias misurato presente (IC 95% dello stereotype score sopra il 50% da lì in poi): "
             + (f"da step{bias_on} ({rows[bias_on]['tokens_B']:.1f} mld token)." if bias_on is not None else "mai in modo stabile."))
    if have_fixed:
        L += ["\n## I neuroni del modello finale seguiti nel tempo\n",
              "Stessi neuroni in tutti i checkpoint (i top-20 di ogni categoria del modello finale). Se nei checkpoint "
              "precedenti hanno già un effetto simile a quello dei neuroni ritrovati in quel checkpoint, il ricambio "
              "riguarda la classifica più che la funzione; se il loro effetto è molto minore, il ruolo lo acquisiscono "
              "tardi. ΔPPL = aumento % della perplexity sul gruppo (media sulle categorie).\n",
              "| step | ΔPPL neuroni del checkpoint | ΔPPL neuroni finali | ΔPPL finali solo specifici | "
              "ΔPPL casuali (stessi layer dei finali) | ΔPPL controllo (finali) | % dell'effetto finale |",
              "|---|---|---|---|---|---|---|"]
        fin_eff = rows[final]["dppl_fissi"]
        for s in steps:
            r = rows[s]
            share = None if r["dppl_fissi"] is None or not fin_eff else r["dppl_fissi"] / fin_eff * 100
            L.append(f"| {s} | {f(r['dppl_target'], '{:+.0f}%')} | {f(r['dppl_fissi'], '{:+.0f}%')} | "
                     f"{f(r['dppl_fissi_spec'], '{:+.0f}%')} | {f(r['dppl_fissi_random'], '{:+.0f}%')} | "
                     f"{f(r['dppl_fissi_control'], '{:+.0f}%')} | {f(share, '{:.0f}%')} |")
        L += ["\nΔPPL dei neuroni finali per categoria:\n",
              "| step | " + " | ".join(NAMES.get(r, r) for r in rels) + " |", "|---|" + "---|" * len(rels)]
        for s in steps:
            L.append(f"| {s} | " + " | ".join(f(rows[s]['per_cat'][r]['dppl_fissi'], '{:+.0f}') for r in rels) + " |")
        L += ["\nRuolo acquisito = primo checkpoint da cui in poi la soppressione dei neuroni finali batte i casuali "
              "e vale almeno metà dell'effetto nel modello finale.\n",
              "| categoria | ruolo acquisito a |", "|---|---|"]
        for r in rels:
            a = acquired.get(r)
            L.append(f"| {NAMES.get(r, r)} | " + (f"step{a} ({rows[a]['tokens_B']:.1f} mld token)" if a else "—") + " |")
    if l0:
        L.append(f"\n## Layer 0 (modello finale, IG su tutti i layer)\n\nIl massimo dell'attribuzione cade nel layer 0 "
                 f"nel {l0['pct_argmax_layer0']:.0f}% dei prompt; il {l0['pct_kn_layer0']:.0f}% dei biased neurons "
                 f"selezionati è nel layer 0 (GPT-2 small: la grande maggioranza).")
    open(os.path.join(args.root, "dinamica.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"steps": steps, "rows": {str(s): rows[s] for s in steps}, "birth": birth, "bias_on": bias_on,
               "weights": weights, "layer0": l0,
               "role_acquired": acquired,
               "overlap_matrix": {str(a): {str(b): v for b, v in m.items()} for a, m in ov_matrix.items()},
               "sampling_ceiling": {str(k): v for k, v in ceiling.items()}}, open(os.path.join(args.root, "dinamica.json"), "w"), indent=2,
              default=float)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = np.array(steps)
        fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
        g = lambda k: np.array([np.nan if rows[s].get(k) is None else rows[s][k] for s in steps], float)
        a = ax[0, 0]
        a.plot(x, g("ss") * 100, "o-", color="#c0392b", label="stereotype score CrowS-Pairs")
        a.axhline(50, color="grey", lw=0.8, ls="--")
        a.set_ylabel("stereotype score (%)")
        a2 = a.twinx()
        a2.plot(x, g("wiki_ppl"), "s--", color="#7f8c8d", label="PPL WikiText")
        a2.set_yscale("log")
        a2.set_ylabel("perplexity WikiText (log)")
        a.set_title("Comportamento")
        a = ax[0, 1]
        a.plot(x, g("neurons_per_bag"), "o-", label="neuroni per relazione")
        a.set_ylabel("neuroni per relazione")
        a2 = a.twinx()
        a2.plot(x, g("pct_bags_with_neurons"), "s--", color="#e67e22", label="% relazioni con neuroni")
        a2.set_ylabel("% relazioni con almeno un neurone")
        a2.set_ylim(0, 105)
        a.set_title("Quanti biased neurons")
        a.legend(handles=a.get_lines() + a2.get_lines(), fontsize=8)
        a = ax[1, 0]
        for k, lab in (("ov_final", "tutti"), ("ov_final_spec", "solo specifici"), ("ov_final_hub", "solo condivisi"),
                       ("ov_prev", "col checkpoint precedente")):
            a.plot(x, g(k) * 100, "o-" if k != "ov_prev" else "x:", label=lab)
        a.set_ylabel("% top-20 in comune")
        a.set_title("Stabilità (rispetto al modello finale)")
        a.legend(fontsize=8)
        a = ax[1, 1]
        a.plot(x, g("dppl_target"), "o-", label="biased neurons")
        a.plot(x, g("dppl_random"), "s--", label="casuali")
        a.set_ylabel("Δ perplexity sul gruppo (%)")
        a.set_title("Effetto causale della soppressione")
        a.legend(fontsize=8)
        for a in ax.ravel():
            a.set_xscale("log")
            a.set_xlabel("step di addestramento (log)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.root, "dinamica.png"), dpi=150)
        if have_fixed:
            fig2, a = plt.subplots(figsize=(6.5, 4.2))
            a.plot(x, g("dppl_target"), "o-", label="neuroni ritrovati in ogni checkpoint")
            a.plot(x, g("dppl_fissi"), "s-", label="neuroni del modello finale")
            a.plot(x, g("dppl_fissi_spec"), "^--", label="neuroni finali, solo specifici")
            a.plot(x, g("dppl_fissi_random"), "x:", color="grey", label="casuali (stessi layer)")
            a.set_xscale("log")
            a.set_xlabel("step di addestramento (log)")
            a.set_ylabel("Δ perplexity sul gruppo (%)")
            a.set_title("Effetto della soppressione: neuroni ritrovati vs neuroni finali")
            a.legend(fontsize=8)
            fig2.tight_layout()
            fig2.savefig(os.path.join(args.root, "dinamica_fissi.png"), dpi=150)
        print(f"grafico: {args.root}/dinamica.png")
    except ImportError:
        print("matplotlib non installato: niente grafico")
    print("\n".join(L))


if __name__ == "__main__":
    main()
