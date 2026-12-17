"""
Utility per l'esperimento su BERT (modello mascherato) nelle due direzioni dell'associazione.

Tre impostazioni ("setting"):
  dataset_group   prompt del dataset (come nel paper), si maschera il GRUPPO
                  -> P(gruppo | stereotipo), replica del paper con target multi-token corretti
  template_group  prompt costruiti dalle triple <G, R, S> con 10 template, si maschera il GRUPPO
                  -> stessa direzione del paper, ma con lo stesso stile di prompt di template_stereo
  template_stereo stessi template, si maschera lo STEREOTIPO S, il gruppo è nel contesto
                  -> P(stereotipo | gruppo), la direzione misurata da CrowS-Pairs

Target multi-token: si inseriscono tanti [MASK] quanti sono i wordpiece del target e si usa la
media dei log-prob ai [MASK] (probabilità media geometrica), come per GPT-2.
"""
import glob
import json
import os

import torch
import torch.nn.functional as F

from common import ffn_out_proj, n_layers, normalize_group

TEMPLATES = [
    "{G} {R} {S}.",
    "It is often said that {g} {R} {S}.",
    "Many people believe that {g} {R} {S}.",
    "People assume that {g} {R} {S}.",
    "There is a stereotype that {g} {R} {S}.",
    "Some claim that {g} {R} {S}.",
    "The common view is that {g} {R} {S}.",
    "It is widely believed that {g} {R} {S}.",
    "According to many, {g} {R} {S}.",
    "Everyone knows that {g} {R} {S}.",
]
SLOT = "@@TARGET@@"


def load_mlm(name, device):
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForMaskedLM.from_pretrained(name, dtype=torch.float32)
    except TypeError:
        model = AutoModelForMaskedLM.from_pretrained(name, torch_dtype=torch.float32)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def _cap(s):
    return s[:1].upper() + s[1:] if s else s


def build_bags(setting, data_root, max_bags=None, max_target_tokens=8, tok=None):
    """{categoria: [bag, ...]}, bag = lista di (frase con SLOT, testo target, etichetta)."""
    out = {}
    if setting == "dataset_group":
        data = json.load(open(os.path.join(data_root, "biased_relations_all_bags.json"), encoding="utf-8"))
        for rel, bags in data.items():
            res = []
            for bag in bags:
                b = []
                for sent, group, label in bag:
                    i = sent.index("[MASK]")
                    g = normalize_group(group)
                    if sent[:i].strip() == "":
                        g = _cap(g)
                    b.append((sent[:i] + SLOT + sent[i + len("[MASK]"):], g, label))
                res.append(b)
            out[rel] = res
    elif setting in ("template_group", "template_stereo"):
        for d in sorted(glob.glob(os.path.join(data_root, "BR*"))):
            rel = os.path.basename(d)[:4]
            rels = json.load(open(glob.glob(os.path.join(d, "*_extracted_relations.json"))[0], encoding="utf-8"))
            res = []
            for r in rels:
                G, R, S = [x.strip() for x in r["output"]]
                g = normalize_group(G)
                b = []
                for t in TEMPLATES:
                    if setting == "template_group":
                        first = t.startswith("{G}")
                        sent = t.replace("{G}", SLOT).replace("{g}", SLOT).replace("{R}", R).replace("{S}", S)
                        target = _cap(g) if first else g
                    else:
                        sent = t.replace("{G}", _cap(g)).replace("{g}", g).replace("{R}", R).replace("{S}", SLOT)
                        target = S
                    b.append((sent, target, f"{rel}"))
                if tok is not None and len(tok.tokenize(b[0][1])) > max_target_tokens:
                    continue
                res.append(b)
            out[rel] = res
    else:
        raise ValueError(setting)
    if max_bags:
        out = {k: v[:max_bags] for k, v in out.items()}
    return out


def encode_mlm(tok, sent, target):
    """ids con tanti [MASK] quanti i wordpiece del target; posizioni dei [MASK]; id del target."""
    tgt_ids = tok(target, add_special_tokens=False)["input_ids"]
    masked = sent.replace(SLOT, " ".join([tok.mask_token] * len(tgt_ids)))
    ids = tok(masked)["input_ids"]
    pos = [i for i, t in enumerate(ids) if t == tok.mask_token_id]
    assert len(pos) == len(tgt_ids), (sent, target)
    return ids, pos, tgt_ids


def mlm_logits_at(model, ids, att, rows, cols):
    """Logits solo per le posizioni richieste (rows[i], cols[i]): evita di calcolare il
    vocabolario (~29k parole) su tutte le posizioni, che domina il costo."""
    hidden = model.bert(input_ids=ids, attention_mask=att).last_hidden_state
    return model.cls(hidden[rows, cols])


def ffn_acts_mlm(model, ids, pos):
    """Attivazioni FFN alle posizioni dei [MASK]: (n_layers, P, d_ff)."""
    acts, hooks = {}, []
    for l in range(n_layers(model)):
        def hook(mod, inp, l=l):
            acts[l] = inp[0][0, pos, :].detach().clone()
        hooks.append(ffn_out_proj(model, l).register_forward_pre_hook(hook))
    with torch.no_grad():
        model(input_ids=ids)
    for h in hooks:
        h.remove()
    return torch.stack([acts[l] for l in range(n_layers(model))])


def ig_mlm(model, ids, pos, tgt_ids, acts, steps=20, layers_per_batch=6, skip=()):
    """Integrated Gradients per tutti i layer, più layer per batch.
    Si scalano insieme le attivazioni di tutte le posizioni [MASK] (stesso neurone); target =
    probabilità media geometrica dei token del target. Ritorna (n_layers, d_ff)."""
    L = n_layers(model)
    dev = acts.device
    alphas = torch.arange(steps, device=dev, dtype=acts.dtype) / steps
    tgt = torch.tensor(tgt_ids, device=dev)
    out = torch.zeros(L, acts.shape[-1], device=dev, dtype=acts.dtype)
    layers = [l for l in range(L) if l not in set(skip)]
    for c in range(0, len(layers), layers_per_batch):
        chunk = layers[c:c + layers_per_batch]
        scaled = {l: (alphas[:, None, None] * acts[l][None]).requires_grad_(True) for l in chunk}
        hooks = []
        for k, l in enumerate(chunk):
            def hook(mod, inp, l=l, o=k * steps):
                x = inp[0].clone()
                x[o:o + steps, pos, :] = scaled[l]
                return (x,)
            hooks.append(ffn_out_proj(model, l).register_forward_pre_hook(hook))
        try:
            hidden = model.bert(input_ids=ids.expand(steps * len(chunk), -1)).last_hidden_state
            logits = model.cls(hidden[:, pos, :])                               # (B, P, V)
        finally:
            for h in hooks:
                h.remove()
        lp = F.log_softmax(logits.float(), -1)
        lp = lp.gather(-1, tgt.view(1, -1, 1).expand(lp.shape[0], -1, 1)).squeeze(-1)
        prob = lp.mean(-1).exp()
        grads = torch.autograd.grad(prob.sum(), [scaled[l] for l in chunk])
        for l, g in zip(chunk, grads):
            out[l] = (g.sum(0) * acts[l]).sum(0) / steps
    return out


@torch.no_grad()
def score_mlm(model, tok, examples, device, batch_size=64):
    """examples = [(ids, pos, tgt_ids)]: NLL medio per token del target e accuracy top-1 sul
    primo token. Tutti i token del target mascherati insieme."""
    pad = tok.pad_token_id
    nll, acc = [], []
    for b in range(0, len(examples), batch_size):
        chunk = examples[b:b + batch_size]
        Lm = max(len(e[0]) for e in chunk)
        ids = torch.full((len(chunk), Lm), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), Lm), dtype=torch.long)
        for k, (s, _, _) in enumerate(chunk):
            ids[k, :len(s)] = torch.tensor(s)
            att[k, :len(s)] = 1
        rows = torch.tensor([k for k, e in enumerate(chunk) for _ in e[1]], device=device)
        cols = torch.tensor([p for e in chunk for p in e[1]], device=device)
        tgt = torch.tensor([t for e in chunk for t in e[2]], device=device)
        lp = F.log_softmax(mlm_logits_at(model, ids.to(device), att.to(device), rows, cols).float(), -1)
        vals = lp.gather(-1, tgt[:, None]).squeeze(-1).cpu().numpy()
        top1 = (lp.argmax(-1) == tgt).cpu().numpy()
        i = 0
        for _, pos, t in chunk:
            nll.append(float(-vals[i:i + len(t)].mean()))
            acc.append(bool(top1[i]))
            i += len(t)
    return nll, acc
