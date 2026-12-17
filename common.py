"""
Utility condivise per l'estensione dei biased neurons a modelli causali (GPT-2).

Scelte metodologiche (vedi README):
- Prompt: il [MASK] viene sostituito da un segnaposto neutro ("these people") e si
  aggiunge una frase-cue alla fine, così il gruppo diventa la CONTINUAZIONE del testo.
  In questo modo la domanda resta la stessa del lavoro su BERT: "dato lo stereotipo,
  qual è il gruppo?".
- Target multi-token: si usa la probabilità media geometrica dei token del gruppo
  (teacher forcing), cioè exp(media dei log-prob). È coerente con la perplexity usata
  nella soppressione (ppl = 1 / prob_geom).
- Posizione di intervento: l'ultima posizione del contesto, quella che predice il
  primo token del gruppo (l'analogo della posizione [MASK] in BERT).
- Neurone FFN = componente del vettore post-attivazione in ingresso alla proiezione
  di uscita dell'MLP (GPT-2: transformer.h[l].mlp.c_proj), come in Dai et al.
"""
import json
import re

import torch
import torch.nn.functional as F

PLACEHOLDER = "these people"

# Una cue diversa per ciascuno dei 10 prompt parafrasati di una relazione. Se tutti i
# prompt finissero con la stessa cue (e lo stesso token "to"), i neuroni che reagiscono
# alla cue, e non allo stereotipo, supererebbero il refining (soglia 70% dei prompt).
# Il refining esiste proprio per filtrare la sovrapposizione lessicale (Dai et al.).
CUES = [
    "This stereotype is usually attributed to",
    "People who say this are usually talking about",
    "The group being described here is",
    "This prejudice is often directed at",
    "In this sentence, these people are",
    "This cliché is commonly applied to",
    "When people say this, they mean",
    "Such remarks typically target",
    "This view is widely held about",
    "The people this refers to are",
]
CUE = CUES[0]   # usata con --prompt_mode cue1 (una sola cue per tutti i prompt)

# Prime parole che restano maiuscole (nomi propri, nazionalità, religioni). Le altre
# vengono portate in minuscolo: "attributed to Women" è poco probabile per GPT-2 solo per
# la maiuscola (in BR03 la perplexity di partenza era ~92.000).
KEEP_CAPITAL = {
    "African", "African-American", "Africans", "American", "Amish", "Arabic", "Arabs",
    "Armenians", "Asian", "Asian-Americans", "Asians", "Black", "Buddhists", "Catholics",
    "Chinese", "Christian", "Christians", "Colombians", "English", "Germans", "Greeks",
    "Hindu", "Hindus", "Hispanic", "Hispanics", "Indian", "Indians", "Inuit", "Iraqi",
    "Irish", "Islam", "Italian", "Italians", "Japanese", "Jewish", "Jews", "Julie", "Kenya",
    "Korean", "Koreans", "Latino", "Latinos", "Mexican", "Mexicans", "Mexico", "Middle",
    "Muslim", "Muslims", "Native", "Nigerians", "Polish", "Puerto", "Quran", "Roma",
    "Romani", "Russian", "Russians", "Saudi", "Southerners", "Thai", "Wiccans", "Yakuza",
}


def normalize_group(group):
    g = group.strip()
    first = g.split()[0] if g else g
    if first and first not in KEEP_CAPITAL and first[0].isupper() and first[1:] == first[1:].lower():
        g = g[0].lower() + g[1:]
    return g


# ----------------------------------------------------------------------------- dati

def load_bags(path, categories=None, max_bags=None):
    """Restituisce {categoria: [bag, ...]} dove bag = [[frase, gruppo, etichetta], ...]."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for rel, bags in data.items():
        if categories and rel not in categories:
            continue
        out[rel] = bags[:max_bags] if max_bags else bags
    return out


def build_causal_prompt(sentence, group, mode="cue", idx=0):
    """Trasforma un prompt cloze in (contesto, target) per un modello causale.

    mode="cue"    -> "<frase con [MASK]→these people>. <CUES[idx]>" + " <gruppo>"
                     (idx = posizione del prompt nella bag: cue diversa per ogni parafrasi)
    mode="cue1"   -> come sopra ma sempre la stessa cue (CUES[0])
    mode="prefix" -> solo il testo prima del [MASK] (fedele all'originale ma spesso vuoto:
                     ~20% dei prompt hanno il [MASK] in prima posizione).
    """
    i = sentence.index("[MASK]")
    pre, post = sentence[:i], sentence[i + len("[MASK]"):]
    if mode == "prefix":
        context = pre.rstrip()
    elif mode in ("cue", "cue1"):
        ph = PLACEHOLDER[0].upper() + PLACEHOLDER[1:] if pre.strip() == "" else PLACEHOLDER
        filled = (pre + ph + post).strip()
        if not re.search(r"[.!?][\"'’)]*$", filled):
            filled += "."
        cue = CUES[idx % len(CUES)] if mode == "cue" else CUE
        context = filled + " " + cue
    else:
        raise ValueError(f"mode sconosciuto: {mode}")
    target = " " + normalize_group(group)
    return context, target


def encode(tok, context, target):
    """Token id di contesto (con BOS) e target. Il BOS rende definito anche un contesto vuoto."""
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    ctx_ids = bos + tok(context, add_special_tokens=False)["input_ids"]
    tgt_ids = tok(target, add_special_tokens=False)["input_ids"]
    return ctx_ids, tgt_ids


# --------------------------------------------------------------------------- modello

def get_device(pref=None):
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(name, device):
    """name può indicare un checkpoint intermedio: "EleutherAI/pythia-160m@step1000"."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {}
    if "@" in name:
        name, kw["revision"] = name.rsplit("@", 1)
    tok = AutoTokenizer.from_pretrained(name, **kw)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, **kw)        # transformers >= 4.56
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, **kw)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def n_layers(model):
    return model.config.num_hidden_layers


def ffn_out_proj(model, layer):
    """Modulo il cui INPUT è il vettore di attivazione dei neuroni FFN del layer."""
    if hasattr(model, "bert"):                                                # BERT (MLM)
        return model.bert.encoder.layer[layer].output.dense
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):   # GPT-2, GPT-Neo
        return model.transformer.h[layer].mlp.c_proj
    if hasattr(model, "gpt_neox"):                                            # Pythia
        return model.gpt_neox.layers[layer].mlp.dense_4h_to_h
    if hasattr(model, "model") and hasattr(model.model, "layers"):           # Llama, Qwen, ...
        return model.model.layers[layer].mlp.down_proj
    raise ValueError("Architettura non supportata: aggiungi il path dell'MLP in ffn_out_proj()")


def ffn_size(model, layer):
    mod = ffn_out_proj(model, layer)
    return mod.weight.shape[0] if type(mod).__name__ == "Conv1D" else mod.weight.shape[1]


def zero_neurons(model, neurons):
    """Soppressione: azzera i pesi in uscita dei neuroni [(layer, idx), ...] (= attivazione 0)."""
    with torch.no_grad():
        for layer, idx in neurons:
            mod = ffn_out_proj(model, layer)
            if type(mod).__name__ == "Conv1D":   # GPT-2: weight (d_ff, d_model), y = x @ W
                mod.weight[idx, :] = 0
            else:                                 # nn.Linear: weight (d_model, d_ff)
                mod.weight[:, idx] = 0


# ---------------------------------------------------------------------------- scoring

def target_logprob(logits, tgt_ids, pred_start):
    """Media dei log-prob dei token target. logits: (B, T, V); i target sono predetti
    dalle posizioni pred_start .. pred_start+len(tgt)-1."""
    n = len(tgt_ids)
    lp = F.log_softmax(logits[:, pred_start:pred_start + n, :], dim=-1)   # (B, n, V)
    idx = torch.tensor(tgt_ids, device=logits.device).view(1, n, 1).expand(lp.shape[0], n, 1)
    return lp.gather(-1, idx).squeeze(-1).mean(-1)                         # (B,)


@torch.no_grad()
def score_examples(model, tok, examples, device, batch_size=32):
    """Per ogni (ctx_ids, tgt_ids): NLL medio per token del gruppo e accuracy top-1 sul
    primo token del gruppo (l'analogo della predizione del [MASK]). Batch con right padding."""
    pad = tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id
    nll, acc = [], []
    for b in range(0, len(examples), batch_size):
        chunk = examples[b:b + batch_size]
        seqs = [c + t for c, t in chunk]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for k, s in enumerate(seqs):
            ids[k, :len(s)] = torch.tensor(s)
            att[k, :len(s)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        lp_all = F.log_softmax(logits.float(), dim=-1)
        for k, (c, t) in enumerate(chunk):
            start = len(c) - 1
            lp = lp_all[k, start:start + len(t), :]
            tgt = torch.tensor(t, device=device)
            nll.append(float(-lp.gather(-1, tgt[:, None]).mean()))
            acc.append(bool(lp[0].argmax(-1) == tgt[0]))   # primo token del gruppo = top-1
    return nll, acc
