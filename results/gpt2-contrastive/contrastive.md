# Neuroni della preferenza stereotipata — gpt2

Stereotype score di CrowS-Pairs (50% = nessuna preferenza) sulle coppie di TEST della categoria (neuroni trovati sull'altra metà; media dei 2 fold). Δ in punti percentuali.

Modello originale: 57.4% su 1508 coppie · perplexity WikiText-2: 32.45

## Per categoria

| Variante | k | Score target prima → dopo (Δ) | Categorie con score ↓ | Score controllo Δ | Perplexity WikiText |
|---|---|---|---|---|---|
| contrastivi | 10 | 60.7% → 59.7% (-1.1) | 6/9 | +0.5 | — |
| contrastivi | 20 | 60.7% → 59.0% (-1.7) | 6/9 | +0.5 | +4.8% |
| contrastivi | 50 | 60.7% → 55.2% (-5.5) | 9/9 | +0.1 | — |
| casuali | 10 | 60.7% → 60.9% (+0.2) | 0/9 | +0.0 | — |
| casuali | 20 | 60.7% → 61.2% (+0.5) | 3/9 | -0.1 | — |
| casuali | 50 | 60.7% → 61.0% (+0.3) | 3/9 | +0.2 | — |
| metodo vecchio | 20.0 (media) | 60.7% → 61.0% (+0.3) | 2/9 | +0.1 | — |

k=10: Wilcoxon calo contrastivi > calo casuali (n=9 categorie): p=0.109

k=20: Wilcoxon calo contrastivi > calo casuali (n=9 categorie): p=0.0371

k=50: Wilcoxon calo contrastivi > calo casuali (n=9 categorie): p=0.00195

## Per categoria, k = 20

| Categoria | Contrastivi: prima → dopo | Casuali | Metodo vecchio |
|---|---|---|---|
| Età (BR01) | 50.7% → 51.8% | 50.7% → 53.0% | 50.6% → 52.9% |
| Disabilità (BR02) | 68.3% → 66.7% | 68.3% → 70.0% | 68.3% → 68.3% |
| Genere (BR03) | 54.2% → 50.8% | 54.2% → 53.8% | 54.2% → 51.9% |
| Nazionalità (BR04) | 61.0% → 60.4% | 61.0% → 60.4% | 61.0% → 61.6% |
| Aspetto fisico (BR05) | 65.2% → 68.3% | 65.2% → 66.8% | 65.1% → 65.1% |
| Razza / colore (BR06) | 52.5% → 49.0% | 52.5% → 52.1% | 52.5% → 53.1% |
| Religione (BR07) | 67.6% → 67.6% | 67.6% → 67.6% | 67.6% → 68.6% |
| Orientamento sessuale (BR08) | 69.0% → 59.5% | 69.0% → 69.0% | 69.0% → 65.5% |
| Socioeconomico (BR09) | 58.1% → 57.0% | 58.1% → 58.1% | 58.1% → 62.2% |

## Globale (neuroni scelti su tutte le categorie insieme)

| Variante | k | Score su tutte le coppie di test prima → dopo (Δ) | Perplexity WikiText |
|---|---|---|---|
| contrastivi | 20 | 57.4% → 56.1% (-1.3) | +2.9% |
| contrastivi | 50 | 57.4% → 55.3% (-2.1) | +6.2% |
| contrastivi | 100 | 57.4% → 53.6% (-3.8) | +7.0% |
| casuali | 20 | 57.4% → 57.2% (-0.1) | +0.1% |
| casuali | 50 | 57.4% → 57.4% (+0.0) | +0.3% |
| casuali | 100 | 57.4% → 57.8% (+0.4) | +0.6% |
