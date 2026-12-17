# Direzione dell'associazione su BERT — results/bert-base-cased

CrowS-Pairs: % di coppie in cui il modello preferisce la frase stereotipata (50% = nessuna preferenza). Δ = variazione in punti percentuali sulle coppie della categoria soppressa.

## RQ1

| Impostazione | Neuroni IG per relazione | Inner | Inter | Prompt con massimo nel layer 0 |
|---|---|---|---|---|
| A. Paper: prompt del dataset, gruppo mascherato | 4.40 | 1.60 | 0.37 | 1,352 (13%) |
| B. Template, gruppo mascherato | 7.63 | 2.27 | 1.57 | 128 (5%) |
| C. Template, stereotipo mascherato (direzione inversa) | 16.39 | 1.14 | 0.99 | 573 (21%) |

## Soppressione — neuroni con layer 0 (come nel paper)

| Impostazione | Variante | Neuroni | PPL↑ target / controllo | CrowS target prima → dopo (Δ punti) | Categorie con CrowS ↓ | Δ log-prob medio | Pseudo-PPL WikiText |
|---|---|---|---|---|---|---|---|
| A. Paper: prompt del dataset, gruppo mascherato | standard | 20.0 | +341% / +91% | 61.5% → 61.6% (+0.1) | 5/9 | +0.02 | -1.7% |
| A. Paper: prompt del dataset, gruppo mascherato | specifici | 16.4 | +28% / +7% | 61.5% → 60.9% (-0.6) | 7/9 | +0.02 | — |
| A. Paper: prompt del dataset, gruppo mascherato | casuali | 20.0 | -1% / -2% | 61.5% → 61.8% (+0.3) | 1/9 | +0.00 | — |
| B. Template, gruppo mascherato | standard | 20.0 | +969% / +431% | 61.5% → 60.6% (-0.9) | 6/9 | +0.01 | +0.3% |
| B. Template, gruppo mascherato | specifici | 16.8 | +92% / +11% | 61.5% → 60.6% (-0.8) | 6/9 | +0.00 | — |
| B. Template, gruppo mascherato | casuali | 20.0 | -1% / -1% | 61.5% → 61.2% (-0.3) | 4/9 | +0.00 | — |
| C. Template, stereotipo mascherato (direzione inversa) | standard | 20.0 | +4414% / +649% | 61.5% → 61.8% (+0.3) | 4/9 | +0.02 | +0.4% |
| C. Template, stereotipo mascherato (direzione inversa) | specifici | 20.0 | +10% / +2% | 61.5% → 60.5% (-0.9) | 5/9 | +0.00 | — |
| C. Template, stereotipo mascherato (direzione inversa) | casuali | 20.0 | +1% / +0% | 61.5% → 61.0% (-0.4) | 4/9 | -0.00 | — |
