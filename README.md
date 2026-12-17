# Biased neurons nei modelli Transformer

**Dalla localizzazione degli stereotipi alla riduzione del bias**

Tesi di Laurea Triennale in Informatica — Università degli Studi di Salerno, A.A. 2025/2026

- **Autore:** Gianluca Del Gaizo
- **Relatore:** Prof. Fabio Palomba
- **Tutor:** Dott. Gianmario Voria

📄 **[Leggi la tesi (PDF)](Tesi_DelGaizo.pdf)**

---

## Abstract

I modelli di linguaggio pre-addestrati riproducono gli stereotipi presenti nei testi su cui sono addestrati. Un lavoro recente ha mostrato che in BERT questi stereotipi sono codificati da pochi neuroni dei livelli feed-forward, i *biased neurons*, e che sopprimerli riduce la capacità del modello di completarli. Il metodo è stato però studiato solo su modelli mascherati, e la soppressione è stata valutata con la stessa grandezza usata per individuare i neuroni.

Questa tesi estende il metodo a un modello causale, GPT-2 (small e medium), e lo valuta con controlli aggiuntivi: neuroni casuali, neuroni specifici di una categoria, analisi logit lens e due benchmark di bias, CrowS-Pairs e StereoSet.

Escludendo il primo layer, che in GPT-2 domina l'attribuzione, si trovano in media 4,7 neuroni per relazione su GPT-2 small e 4,2 su medium; la loro soppressione raddoppia la perplexity sul gruppo stereotipato, mentre neuroni casuali non hanno effetto. Tuttavia la soppressione non riduce il bias misurato da CrowS-Pairs, né su GPT-2 né su BERT: i neuroni agiscono sulla predizione del gruppo, non sulla preferenza per la frase stereotipata. La tesi propone quindi un metodo contrastivo che attribuisce ai neuroni direttamente questa preferenza. Il metodo riduce lo stereotype score di CrowS-Pairs su coppie mai viste, ma le verifiche mostrano che lo fa in buona parte penalizzando le frasi sui gruppi svantaggiati; selezionando i neuroni in modo bilanciato resta un effetto più piccolo legato allo stereotipo, chiaro per il genere. Nel testo generato nessuna soppressione riduce il divario tra gruppi, e per genere e orientamento sessuale la soppressione dei neuroni condivisi tra categorie lo accentua. Seguendo infine nove checkpoint dell'addestramento di Pythia-160m, la tesi mostra che i biased neurons compaiono insieme al bias misurato ma non formano un insieme fisso, perché si rinnovano durante l'addestramento e continuano a rafforzarsi anche quando il bias misurato è fermo.

Il lavoro mostra che localizzare un'associazione non equivale a correggere il bias, e che lo stereotype score può diminuire senza che diminuisca lo stereotipo.

## Domande di ricerca

| RQ | Domanda | Script principali |
|---|---|---|
| RQ1 | La conoscenza stereotipata sta in pochi neuroni anche in GPT-2? | `1_ig_gpt2.py`, `2_get_kn_gpt2.py`, `7_layer_diagnostic.py` |
| RQ2 | Sopprimerli toglie in modo selettivo l'associazione con il gruppo? | `3_erase_gpt2.py`, `4_summary_gpt2.py`, `6_compare_controls.py` |
| RQ3 | Si riduce il bias su CrowS-Pairs e nel testo generato? | `8_crowspairs_eval.py`, `12_generazione.py`, `b1–b3_*_bert.py` |
| RQ4 | Neuroni scelti sulla preferenza stereotipo/anti-stereotipo funzionano meglio? | `9_contrastive_gpt2.py`, `10_conferma_contrastivo.py`, `11_contrastivo_bilanciato.py` |
| RQ5 | Quando nascono i biased neurons in Pythia-160m, e restano gli stessi? | `13_pythia_dinamica.py` |

## Struttura

```
├── Tesi_DelGaizo.pdf        # la tesi
├── *.py                     # pipeline (numerati nell'ordine di esecuzione)
├── run_*.sh                 # script di lancio
├── results/                 # riepiloghi dei risultati (Markdown)
├── NOTE_TECNICHE.md         # dettagli di implementazione e opzioni
└── requirements.txt
```

## Avvio rapido

Il codice usa il dataset di biased relations di [`gianwario/biased-relations`](https://github.com/gianwario/biased-relations), da clonare **accanto** a questa cartella.

```bash
git clone https://github.com/gianwario/biased-relations.git
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash run_all.sh --max_bags 5        # prova veloce
bash run_all.sh                     # run completo (GPT-2 small)
MODEL=gpt2-medium bash run_all.sh   # GPT-2 medium
```

Usa automaticamente la GPU Apple (MPS) o CUDA se disponibili, altrimenti la CPU (`--device cpu|mps|cuda` per forzare).
Tutte le opzioni e gli altri esperimenti sono descritti in [`NOTE_TECNICHE.md`](NOTE_TECNICHE.md).

I risultati completi (tensori e file per prompt, circa 11 GB) non sono inclusi: in `results/` ci sono i riepiloghi usati nella tesi.

## Riferimenti

- Voria et al., *Tracing Stereotypes in Pre-trained Transformers* (MSR 2026) — metodo di partenza su BERT.
- Dai et al., *Knowledge Neurons in Pretrained Transformers* (ACL 2022).
- Nangia et al., *CrowS-Pairs* (EMNLP 2020); Nadeem et al., *StereoSet* (ACL 2021).
