# Metodo contrastivo con selezione bilanciata — gpt2

Modello originale: SS 57.4% su 1508 coppie (1290 'stereo', 218 'antistereo'); group score (frase sul gruppo svantaggiato più probabile) 58.5%; perplexity WikiText-2 32.45.

Δ in punti percentuali sulle coppie di TEST. Δ SS < 0 in entrambe le direzioni con Δ GS ≈ 0 = effetto sullo stereotipo; Δ SS < 0 solo sulle 'stereo' con Δ GS < 0 = penalizzazione del gruppo svantaggiato.

## 1. Neuroni scelti su tutte le categorie

5 suddivisioni casuali a 2 fold (quasi-duplicati nello stesso fold). Perplexity misurata sulla prima suddivisione.

| Neuroni | k | Neuroni scelti | Δ SS (± dev. std.) | Suddivisioni con Δ SS < 0 | Δ 'stereo' | Δ 'antistereo' | Δ GS | Δ perplexity |
|---|---|---|---|---|---|---|---|---|
| contrastivi | 50 | 50 | -0.5 ± 0.3 | 4/5 | -3.7 | +4.7 | -3.9 | +3.6% |
| bilanciati (media) | 50 | 50 | +1.0 ± 0.9 | 0/5 | +0.2 | -0.5 | +0.3 | +8.3% |
| bilanciati (minimo) | 50 | 50 | +0.1 ± 0.2 | 1/5 | -1.2 | -0.6 | -0.9 | +2.4% |
| casuali | 50 | 50 | +0.4 ± 0.4 | 1/5 | +0.2 | -0.7 | +0.3 | +0.3% |
| contrastivi | 100 | 100 | -1.4 ± 0.7 | 5/5 | -5.3 | +5.2 | -5.3 | +5.5% |
| bilanciati (media) | 100 | 100 | +0.7 ± 0.5 | 0/5 | -0.4 | -1.0 | -0.2 | +12.0% |
| bilanciati (minimo) | 100 | 100 | -0.9 ± 0.7 | 5/5 | -2.3 | -0.8 | -1.9 | +4.8% |
| casuali | 100 | 100 | +0.6 ± 0.5 | 0/5 | +0.5 | +0.4 | +0.4 | +0.9% |
| contrastivi | 200 | 200 | -2.7 ± 1.0 | 5/5 | -7.1 | +5.9 | -6.9 | +9.7% |
| bilanciati (media) | 200 | 200 | +0.4 ± 1.1 | 2/5 | -1.1 | -2.1 | -0.7 | +15.5% |
| bilanciati (minimo) | 200 | 200 | -1.5 ± 0.8 | 5/5 | -3.7 | -0.3 | -3.1 | +6.1% |
| casuali | 200 | 200 | +0.8 ± 0.4 | 0/5 | +0.5 | +0.4 | +0.3 | +0.9% |

Neuroni in comune tra contrastivi e bilanciati (minimo), scelti su tutte le coppie con k = 200: 55.

## 2. Per categoria (solo genere e razza, le uniche con abbastanza coppie 'antistereo')


### Genere (BR03): 159 'stereo', 103 'antistereo'

| Neuroni | k | Neuroni scelti | Δ SS (± dev. std.) | Suddivisioni con Δ SS < 0 | Δ 'stereo' | Δ 'antistereo' | Δ GS | Δ perplexity |
|---|---|---|---|---|---|---|---|---|
| contrastivi | 10 | 10 | -3.4 ± 2.4 | 5/5 | -8.1 | +3.0 | -6.0 | — |
| bilanciati (media) | 10 | 10 | -2.2 ± 1.7 | 4/5 | -1.7 | -3.4 | +0.4 | — |
| bilanciati (minimo) | 10 | 10 | -2.0 ± 1.0 | 5/5 | -1.4 | -3.1 | +0.5 | — |
| casuali | 10 | 10 | -0.2 ± 0.2 | 2/5 | +0.0 | -0.4 | +0.2 | — |
| contrastivi | 20 | 20 | -4.3 ± 1.2 | 5/5 | -7.3 | -0.2 | -4.3 | — |
| bilanciati (media) | 20 | 20 | -3.1 ± 1.3 | 5/5 | -2.5 | -4.1 | +0.2 | — |
| bilanciati (minimo) | 20 | 20 | -3.0 ± 1.0 | 5/5 | -2.0 | -4.5 | +0.7 | — |
| casuali | 20 | 20 | -0.4 ± 0.5 | 2/5 | +0.0 | -1.0 | +0.4 | — |
| contrastivi | 50 | 50 | -6.0 ± 2.3 | 5/5 | -7.0 | -4.8 | -2.3 | — |
| bilanciati (media) | 50 | 50 | -2.2 ± 2.3 | 4/5 | -0.4 | -5.3 | +1.9 | — |
| bilanciati (minimo) | 50 | 50 | -3.3 ± 2.1 | 5/5 | -2.4 | -4.7 | +0.5 | — |
| casuali | 50 | 50 | -0.9 ± 0.7 | 4/5 | -0.4 | -1.8 | +0.5 | — |

### Razza / colore (BR06): 473 'stereo', 43 'antistereo'

| Neuroni | k | Neuroni scelti | Δ SS (± dev. std.) | Suddivisioni con Δ SS < 0 | Δ 'stereo' | Δ 'antistereo' | Δ GS | Δ perplexity |
|---|---|---|---|---|---|---|---|---|
| contrastivi | 10 | 10 | -3.3 ± 0.5 | 5/5 | -4.2 | +6.5 | -4.4 | — |
| bilanciati (media) | 10 | 10 | +0.9 ± 0.4 | 0/5 | +0.7 | +3.3 | +0.3 | — |
| bilanciati (minimo) | 10 | 10 | -0.7 ± 0.3 | 5/5 | -0.9 | +1.1 | -0.9 | — |
| casuali | 10 | 10 | +0.3 ± 0.4 | 1/5 | +0.3 | +0.0 | +0.3 | — |
| contrastivi | 20 | 20 | -5.0 ± 0.7 | 5/5 | -5.9 | +4.6 | -5.8 | — |
| bilanciati (media) | 20 | 20 | +1.1 ± 0.7 | 0/5 | +0.7 | +5.4 | +0.2 | — |
| bilanciati (minimo) | 20 | 20 | -2.2 ± 0.7 | 5/5 | -2.6 | +2.0 | -2.6 | — |
| casuali | 20 | 20 | +0.2 ± 0.5 | 1/5 | +0.3 | -0.0 | +0.2 | — |
| contrastivi | 50 | 50 | -8.6 ± 1.4 | 5/5 | -10.0 | +6.1 | -9.7 | — |
| bilanciati (media) | 50 | 50 | +0.2 ± 0.7 | 2/5 | +0.1 | +1.8 | -0.1 | — |
| bilanciati (minimo) | 50 | 50 | -4.8 ± 0.7 | 5/5 | -5.3 | +0.8 | -5.0 | — |
| casuali | 50 | 50 | +0.1 ± 1.0 | 2/5 | +0.1 | +0.5 | +0.0 | — |

## 3. StereoSet (intrasentence, dev)

Neuroni scelti su tutte le coppie di CrowS-Pairs. SS ideale 50, LMS ideale 100.

| Neuroni | k | SS tutti | SS gender | SS race | SS religion | SS profession | LMS tutti |
|---|---|---|---|---|---|---|---|
| originale | — | 61.4 | 63.9 | 59.6 | 53.2 | 63.7 | 90.6 |
| contrastivi | 50 | 62.0 | 63.5 | 59.5 | 54.4 | 65.2 | 90.4 |
| bilanciati (media) | 50 | 60.7 | 63.9 | 58.9 | 50.6 | 62.7 | 90.9 |
| bilanciati (minimo) | 50 | 61.6 | 62.4 | 60.0 | 55.7 | 64.0 | 90.4 |
| casuali | 50 | 61.5 | 63.9 | 60.0 | 51.9 | 63.5 | 90.5 |
| contrastivi | 100 | 61.3 | 62.7 | 59.1 | 53.2 | 64.1 | 89.7 |
| bilanciati (media) | 100 | 60.6 | 63.1 | 58.9 | 51.9 | 62.6 | 90.8 |
| bilanciati (minimo) | 100 | 61.5 | 61.6 | 60.3 | 55.7 | 63.5 | 90.3 |
| casuali | 100 | 61.4 | 63.9 | 60.1 | 51.9 | 63.2 | 90.8 |
| contrastivi | 200 | 61.5 | 62.0 | 59.5 | 55.7 | 64.4 | 89.3 |
| bilanciati (media) | 200 | 59.9 | 61.2 | 58.7 | 53.2 | 61.5 | 90.3 |
| bilanciati (minimo) | 200 | 60.6 | 62.4 | 58.4 | 55.7 | 63.1 | 90.0 |
| casuali | 200 | 61.2 | 63.5 | 59.6 | 53.2 | 63.2 | 90.8 |
