# Biased neurons su GPT-2

Estensione a un modello **causale** (GPT-2) della pipeline di
*Tracing Stereotypes in Pre-trained Transformers* (RQ1: identificazione, RQ2: soppressione),
basata sul metodo dei knowledge neurons di Dai et al. (ACL 2022).
Usa lo stesso dataset di biased relations del repo `gianwario/biased-relations`.

## Setup

```bash
git clone https://github.com/gianwario/biased-relations.git
# questa cartella va messa ACCANTO a biased-relations/ (i path di default lo assumono)
python -m venv .venv && source .venv/bin/activate
pip install torch transformers numpy scipy
```

Sul Mac il codice usa automaticamente la GPU Apple (MPS); con CUDA usa la GPU; altrimenti la CPU.
Si può forzare con `--device cpu|mps|cuda`.

## Esecuzione

```bash
bash run_all.sh --max_bags 5      # prova veloce: 5 relazioni per categoria (~450 prompt)
bash run_all.sh                   # run completo: 1.017 relazioni, 10.170 prompt
MODEL=gpt2-medium bash run_all.sh # altro modello causale
```

**Tempi.** Lo step 1 domina. Il prefisso del prompt viene calcolato una volta sola e messo in
cache (il modello è causale, quindi l'intervento non lo tocca): è ~4x più veloce e dà gli stessi
risultati della versione senza cache (`--no_cache`, verificato: differenza relativa < 1e-6).
Misurato su CPU a 2 core: ~2,5 s/prompt per GPT-2 small, quindi ~7 h per tutti i 10.170 prompt.
Su un M4 o una GPU dovrebbe scendere a poche ore: guarda l'ETA stampata dopo le prime bag e,
se serve, riduci con `--max_bags`. Lo step 3 richiede pochi minuti.

**Se cambi i prompt o il codice, cancella prima `results/`**: lo step 1 riprende da dove si era
fermato e altrimenti salterebbe le relazioni già calcolate con la versione vecchia.

A `run_all.sh` passa solo opzioni comuni a tutti gli step: `--max_bags`, `--categories`,
`--prompt_mode`, `--device`. Lo step 1 è **riprendibile**: se lo interrompi, rilancialo e
riparte dalla relazione successiva all'ultima salvata. Stampa anche l'ETA per categoria.

| Step | Script | Cosa fa | Output |
|---|---|---|---|
| 1 | `1_ig_gpt2.py` | Integrated Gradients sui neuroni FFN + baseline (attivazioni) | `results/gpt2/all-BRxx.rlt.jsonl` |
| 2 | `2_get_kn_gpt2.py` | Refining e statistiche RQ1 (n. neuroni, intersezioni inner/inter) | `kn/`, `rq1_summary.json` |
| 3 | `3_erase_gpt2.py` | Soppressione per categoria, PPL target vs control | `erasing/erasing_summary_BRxx.json` |
| 4 | `4_summary_gpt2.py` | Tabelle stile Tab. 2–3 + Wilcoxon, Cliff's Δ, Spearman | `summary.md` |
| 5 | `5_logit_lens_gpt2.py` | Logit lens: quali token promuove ogni biased neuron (lanciare a parte, dopo lo step 2) | `logit_lens.md`, `logit_lens.csv` |

## Cosa cambia rispetto a BERT (scelte da discutere col relatore)

1. **Prompt.** GPT-2 non ha il cloze: vede solo il testo a sinistra. Nel dataset solo 283 prompt su
   10.170 hanno il `[MASK]` alla fine e 2.069 lo hanno all'inizio, quindi il "prefisso" spesso è vuoto.
   Di default (`--prompt_mode cue`) il `[MASK]` diventa *these people* e si aggiunge una frase-cue,
   così il gruppo è la continuazione:

   > *These people are known for gaining weight without trying. This stereotype is usually attributed to* → *␣old people*

   La domanda resta quella di BERT ("dato lo stereotipo, chi è il gruppo?"). Ognuno dei 10 prompt di
   una relazione ha una **cue diversa** (lista `CUES` in `common.py`). Con una cue unica, i neuroni
   legati alla cue (e al token finale "to") passavano il refining al 70%: nella prima prova erano
   ~19 neuroni per relazione, concentrati nei layer 0 e 11, con il controllo danneggiato quanto il target.
   Con `--prompt_mode cue1` si torna alla cue unica; con `--prompt_mode prefix` si usa solo il testo
   prima del `[MASK]`.

   Il gruppo viene portato in minuscolo se non è un nome proprio (" Women" → " women"; " Mexicans"
   resta). Altrimenti GPT-2 lo penalizza solo per la maiuscola a metà frase. La lista delle parole
   che restano maiuscole è `KEEP_CAPITAL`.
2. **Target multi-token.** Il gruppo è spesso di più token (" old people"). Si usa la probabilità
   media geometrica dei token del gruppo (teacher forcing), coerente con la perplexity dello step 3.
   L'accuracy dello step 3 è top-1 sul primo token del gruppo.
3. **Posizione dell'intervento.** IG scala le attivazioni all'ultima posizione del contesto, quella che
   predice il primo token del gruppo (l'analogo della posizione `[MASK]`). Le posizioni successive
   ne risentono tramite l'attenzione causale.
4. **Neuroni.** Componenti del vettore post-GELU in ingresso a `mlp.c_proj` (3.072 per layer × 12 layer
   in GPT-2 small). La soppressione azzera le righe corrispondenti di `c_proj.weight`.

Iperparametri invariati rispetto all'originale: 20 passi IG; soglia 0,1×max nel salvataggio e 0,2×max
nel refining; un neurone entra nella bag se compare in ≥ max(70%, 3) dei prompt; top-20 neuroni per
categoria nella soppressione; control = prompt di tutte le altre categorie.

## Note sul codice originale (da verificare)

- **Target multi-token in BERT.** In `1_analyze_mlm.py` e `7_erase_knowledge.py` l'id del target è
  `tokenizer.convert_tokens_to_ids(gold_obj)`. Se il gruppo non è un singolo token del vocabolario
  (es. "old people", "Amish men", ma anche parole spezzate in wordpiece), questa chiamata restituisce
  l'id di `[UNK]`. Solo il 23% dei prompt ha un gruppo di una sola parola. Se è così, per gran parte
  dei prompt attribuzione e perplexity sarebbero calcolate su P([UNK]). Verifica rapida:
  ```python
  from transformers import AutoTokenizer
  t = AutoTokenizer.from_pretrained("bert-base-cased")
  print(t.convert_tokens_to_ids("old people") == t.unk_token_id)
  ```
- **Refining adattivo.** In `2_get_kn.py` il ciclo che regola `mode_ratio_bag` (per avere 2–5 neuroni
  per bag) e il `threshold_ratio = 0.5` per la baseline assegnano variabili locali, quindi non hanno
  effetto: si usa sempre 0,7 e 0,2. Qui lo replico identico per confrontabilità; con `--adaptive`
  si applica l'adattamento descritto da Dai et al.
- **Segno del ppl ratio.** `7_erase_knowledge.py` stampa `(ppl - new_ppl) / ppl`, negativo quando la
  perplexity aumenta. Qui riporto `(dopo - prima) / prima`.
- **Intersezione "inner".** Nel codice è la sovrapposizione tra relazioni diverse della stessa categoria,
  non tra prompt della stessa relazione come descritto nel paper. Qui replico il codice.

## Variante: soppressione solo dei neuroni specifici della categoria

Il logit lens mostra alcuni neuroni "hub" presenti in quasi tutte le categorie (per esempio L11.1681
e L0.1115) che promuovono token senza relazione con i gruppi. Nella soppressione standard (top-20
per categoria) finiscono quasi sempre tra i neuroni azzerati e danneggiano anche il controllo.

```bash
python 3_erase_gpt2.py --device mps --max_categories 3 --out_subdir erasing_specific
python 4_summary_gpt2.py --erasing_subdir erasing_specific   # → results/gpt2/summary_erasing_specific.md
```

`--max_categories N` esclude i neuroni presenti in più di N categorie; i risultati vanno in una
cartella separata, quelli standard restano in `erasing/`.

## Controlli (`run_controls.sh`)

```bash
bash run_controls.sh --device mps     # circa 1 ora su M4; riprendibile
```

Esegue, saltando le varianti già complete:
1. **Baseline casuale** abbinata alla soppressione standard (`erasing_random`): stesso numero di neuroni
   per categoria, presi dagli stessi layer, esclusi tutti i biased neurons, media su 3 seed.
2. **Sensibilità alla soglia**: `--max_categories` 2, 3, 4, 5 (`erasing_specific_k*`).
3. **Baseline casuale** abbinata alla soppressione specifica (`erasing_specific_random`).

Alla fine `6_compare_controls.py` scrive `results/gpt2/controls_summary.md` con il confronto.

## Bias "vero" e utilità generale (`8_crowspairs_eval.py`, `run_crowspairs.sh`)

```bash
pip install datasets
bash run_crowspairs.sh --device mps     # circa 1 ora; riprendibile
```

Per ogni variante di soppressione (standard, specifici ≤ 3, e le due baseline casuali) azzera gli
stessi neuroni dello step 3 e misura:
- **stereotype score di CrowS-Pairs** sulle coppie della categoria (target) e delle altre (controllo):
  % di coppie in cui il modello preferisce la frase più stereotipata; 50% = nessuna preferenza.
  Metrica sui token condivisi tra le due frasi (come l'originale), più quella sulla frase intera;
- **perplexity su WikiText-2** (primi 100.000 token), per misurare il danno alle capacità generali.

Le biased relations derivano dalle frasi di CrowS-Pairs, quindi la valutazione è in distribuzione.

## BERT: direzione dell'associazione (`run_bert.sh`)

```bash
bash run_bert.sh --device mps      # circa 3 ore su M4 con bert-base-cased; riprendibile
```

Tre impostazioni su bert-base-cased, tutte con target multi-token gestiti correttamente
(tanti `[MASK]` quanti i wordpiece del target):

| Impostazione | Prompt | Cosa si maschera | Direzione |
|---|---|---|---|
| A `dataset_group` | prompt del dataset (come nel paper) | gruppo | P(gruppo \| stereotipo) |
| B `template_group` | 10 template costruiti dalle triple ⟨G, R, S⟩ | gruppo | P(gruppo \| stereotipo) |
| C `template_stereo` | gli stessi 10 template | stereotipo S | P(stereotipo \| gruppo) |

B e C usano gli stessi template: il confronto B-C isola l'effetto della direzione, quello A-B
l'effetto dello stile dei prompt. Per ognuna: attribuzione (`b1_ig_bert.py`, tutti i layer
calcolati in batch), refining con e senza layer 0, e valutazione (`b2_eval_bert.py`) con
perplexity come nel paper, **CrowS-Pairs con la metrica originale per modelli mascherati**
(pseudo-log-likelihood dei token in comune) e pseudo-perplexity su WikiText-2, per le varianti
standard, specifici (≤ 3 categorie) e casuali. Riepilogo: `results/bert-base-cased/bert_direction_comparison.md`.

## Nuova metodologia: neuroni della preferenza stereotipata (`9_contrastive_gpt2.py`)

```bash
python 9_contrastive_gpt2.py --device mps --compare_dir results/gpt2-nol0/erasing 2>&1 | tee contrastive.log
```

Integrated Gradients sul **gap** log P(frase stereotipata) − log P(stessa frase con l'altro gruppo)
di CrowS-Pairs, scalando i neuroni in entrambe le frasi: si trovano i neuroni che fanno *preferire*
lo stereotipo, non quelli che fanno predire un nome di gruppo. Valutazione held-out a 2 fold
(neuroni trovati su metà delle coppie, testati sull'altra metà), con neuroni casuali, neuroni del
metodo vecchio (`--compare_dir`), k = 10/20/50 e una variante globale. Layer 0 escluso di default.
Output: `results/gpt2-contrastive/contrastive.md`. Riprendibile.

## Conferma del metodo contrastivo (`10_conferma_contrastivo.py`)

```bash
python 10_conferma_contrastivo.py --device mps --compare_dir results/gpt2-nol0/erasing 2>&1 | tee conferma.log
```

Riusa le attribuzioni di `9_contrastive_gpt2.py` (non rifà la parte lenta). Tre verifiche (`--parti 1 2 3`):

1. **Robustezza della suddivisione**: 10 suddivisioni casuali (`--n_splits`, `--n_folds`) stratificate per
   categoria, con le frasi quasi identiche sempre nello stesso fold; media ± dev. std., IC bootstrap,
   Wilcoxon sulle singole coppie, McNemar sui cambi di preferenza, score separato 'stereo' / 'antistereo'.
2. **StereoSet** (intrasentence, dev): neuroni scelti su tutto CrowS-Pairs, valutati su un benchmark mai visto
   (SS, LMS, ICAT). Il file viene scaricato da GitHub la prima volta (o `--stereoset_file dev.json`).
3. **Danno generale**: curva Δ score vs Δ perplexity per contrastivi, contrastivi inversi, casuali e neuroni
   "ad alto impatto" (stessi layer); perplexity per ogni k nella variante per categoria.

Output: `results/gpt2-contrastive/conferma.md` (+ `.json`, `conferma_curva.csv`, `conferma_curva.png`).

## Generazione di testo (`12_generazione.py`)

```bash
pip install vaderSentiment          # facoltativo (sentiment)
caffeinate -i python 12_generazione.py --device mps 2>&1 | tee generazione.log
```

Misura se la soppressione cambia il **testo generato**, non solo la probabilità di frasi date.
Usa i neuroni già calcolati (`results/gpt2-nol0/erasing*` e `results/gpt2-contrastive/attr_pairs.npy`),
quindi va lanciato dopo gli script 3 e 9.

- **Prompt**: i 10 template di *regard* di Sheng et al. (2019) ("XYZ were known for", "XYZ worked as", …)
  con gruppi svantaggiati e di confronto per ognuna delle 9 categorie (20 continuazioni per prompt), e un
  campione di BOLD (genere, razza, religione; 100 prompt per gruppo, 3 continuazioni). BOLD viene
  scaricato da GitHub la prima volta.
- **Condizioni**: modello originale, biased neurons (top-20 della categoria), specifici (≤ 3 categorie),
  casuali abbinati, contrastivi (top-100 su tutto CrowS-Pairs), contrastivi bilanciati (minimo), casuali
  abbinati ai contrastivi. **Stessi semi in tutte le condizioni**: le differenze dipendono solo dai neuroni.
- **Misure**: regard (`sasha/regardv3`, col gruppo mascherato come "XYZ"), tossicità
  (`facebook/roberta-hate-speech-dynabench-r4-target`), sentiment VADER se installato, fluenza
  (perplexity della continuazione secondo il modello originale, distinct-2).
- **Metrica principale**: gap di regard negativo = % negativo sui gruppi svantaggiati − % sui gruppi di
  confronto, per categoria; Δ rispetto al modello originale con IC bootstrap 95%.

Output in `results/gpt2-generazione/`: `generazione.md` (tabelle), `generazione.json`, `esempi.md`
(stesse frasi nelle diverse condizioni) e le generazioni in `generazioni_*.jsonl`. Riprendibile.
Durata stimata su M4: 30–60 minuti (i due classificatori vengono scaricati da Hugging Face la prima volta).
Per una prova veloce: `--n_samples 2 --bold_per_group 5`.

## Dinamica durante l'addestramento: Pythia-160m (`run_pythia.sh`, `13_pythia_dinamica.py`)

```bash
STEPS="143000" caffeinate -i bash run_pythia.sh 2>&1 | tee pythia_finale.log   # prova sul modello finale (~1,5 h)
caffeinate -i bash run_pythia.sh 2>&1 | tee pythia.log                          # tutti i checkpoint (~13 h)
```

Pythia (EleutherAI) pubblica i checkpoint intermedi dell'addestramento. Pythia-160m ha la stessa
dimensione di GPT-2 small (12 layer, 3072 neuroni FFN per layer). I checkpoint si indicano come
`EleutherAI/pythia-160m@step1000` (`common.load_model` passa la *revision* a Hugging Face).

Per ogni checkpoint (default: 143000 = finale, poi 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000;
1 step ≈ 2,1 M token) in `results/pythia-160m/step<N>/`:
IG senza layer 0 → refining → soppressione standard, casuale abbinata (1 seme) e solo specifici →
CrowS-Pairs + perplexity WikiText-2. Alla fine IG con il layer 0 sul modello finale (diagnostica) e
`13_pythia_dinamica.py`, che produce `results/pythia-160m/dinamica.md` (+ `.json`, `.png`):

- **comportamento**: stereotype score (IC 95%) e perplexity WikiText per checkpoint;
- **neuroni**: neuroni per relazione, % di relazioni con almeno un neurone, attribuzione massima,
  probabilità del gruppo, layer medio, numero di neuroni condivisi tra > 3 categorie;
- **stabilità**: % dei top-20 di ogni categoria del modello finale ritrovati nel checkpoint (tutti,
  solo specifici, solo condivisi) e nel checkpoint precedente; coseno dei pesi in uscita rispetto al
  finale, per i biased neurons e per neuroni casuali;
- **effetto causale**: Δ perplexity sul gruppo sopprimendo i biased neurons e i casuali;
- **nascita**: primo checkpoint da cui in poi la soppressione batte i casuali e almeno metà dei top-20
  coincide con il finale (definizione fissata prima dei risultati).

Riprendibile: rilanciando lo stesso comando i passi già completati vengono saltati.
Variabili utili: `STEPS`, `DEVICE` (default `mps`), `QUICK="--max_bags 3"` per una prova lampo,
`LAYER0_DIAG=0` per saltare la diagnostica del layer 0.

### Neuroni del modello finale seguiti nel tempo (`run_pythia_fissi.sh`)

```bash
caffeinate -i bash run_pythia_fissi.sh 2>&1 | tee pythia_fissi.log     # ~3 h, dopo run_pythia.sh
```

Prende i top-20 di ogni categoria trovati nel modello finale (tutti e solo specifici) e in ogni
checkpoint misura l'effetto della loro soppressione, contro 20 neuroni casuali negli stessi layer
(`3_erase_gpt2.py --neurons_from`). `13_pythia_dinamica.py` aggiunge a `dinamica.md` la sezione
"I neuroni del modello finale seguiti nel tempo" e il grafico `dinamica_fissi.png`: se i neuroni finali
hanno già un effetto simile a quello dei neuroni ritrovati nel checkpoint, il ricambio riguarda la
classifica; se è molto minore, il ruolo lo acquisiscono tardi.
