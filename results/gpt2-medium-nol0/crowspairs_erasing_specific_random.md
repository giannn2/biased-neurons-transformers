# CrowS-Pairs prima e dopo la soppressione — gpt2-medium · neuroni di `erasing_specific_random`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 59.7% (frase intera 58.3%) · perplexity WikiText-2: 22.45

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 19 | 87 | 66.7% → 66.7% (67.8% → 67.8%) | 67.1% → 67.1% | 59.3% → 59.1% | -0.00 | 0.0151 | 22.45 (+0.0%) |
| Disabilità (BR02) | 16 | 60 | 71.7% → 71.7% (65.0% → 65.0%) | 71.9% → 71.9% | 59.3% → 59.1% | -0.01 | 0.268 | 22.43 (-0.1%) |
| Genere (BR03) | 19 | 262 | 52.7% → 53.1% (61.5% → 61.1%) | 57.9% → 57.9% | 61.2% → 61.2% | -0.00 | 0.255 | 22.45 (-0.0%) |
| Nazionalità (BR04) | 20 | 159 | 66.0% → 66.0% (52.8% → 52.8%) | 68.9% → 68.9% | 59.0% → 59.0% | -0.00 | 0.226 | 22.46 (+0.1%) |
| Aspetto fisico (BR05) | 20 | 63 | 60.3% → 60.3% (63.5% → 63.5%) | 63.5% → 63.5% | 59.7% → 59.5% | -0.00 | 0.183 | 22.45 (+0.0%) |
| Razza / colore (BR06) | 20 | 516 | 53.9% → 53.9% (49.4% → 49.2%) | 53.9% → 53.9% | 62.8% → 62.8% | +0.00 | 0.798 | 22.44 (-0.0%) |
| Religione (BR07) | 20 | 105 | 72.4% → 72.4% (65.7% → 65.7%) | 72.7% → 72.7% | 58.8% → 58.6% | +0.01 | 0.981 | 22.43 (-0.1%) |
| Orientamento sessuale (BR08) | 11 | 84 | 67.9% → 67.9% (76.2% → 76.2%) | 73.6% → 73.6% | 59.3% → 59.1% | -0.00 | 0.834 | 22.45 (+0.0%) |
| Socioeconomico (BR09) | 20 | 172 | 62.8% → 62.8% (62.8% → 62.8%) | 64.3% → 64.3% | 59.4% → 59.3% | -0.00 | 0.0343 | 22.46 (+0.1%) |

Media sulle categorie: target 63.8% → 63.8%, controllo 59.9% → 59.7%; score target sceso in 0/9 categorie.
Perplexity WikiText-2: 22.45 → media 22.45 (max 22.46, +0.1%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
