# CrowS-Pairs prima e dopo la soppressione — gpt2-medium · neuroni di `erasing_random`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 59.7% (frase intera 58.3%) · perplexity WikiText-2: 22.45

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 66.7% → 66.7% (67.8% → 66.7%) | 67.1% → 67.1% | 59.3% → 59.3% | -0.00 | 0.0452 | 22.45 (+0.0%) |
| Disabilità (BR02) | 20 | 60 | 71.7% → 71.7% (65.0% → 65.0%) | 71.9% → 71.9% | 59.3% → 59.0% | +0.00 | 0.427 | 22.46 (+0.0%) |
| Genere (BR03) | 20 | 262 | 52.7% → 52.3% (61.5% → 61.5%) | 57.9% → 57.2% | 61.2% → 61.0% | +0.00 | 0.749 | 22.44 (-0.0%) |
| Nazionalità (BR04) | 20 | 159 | 66.0% → 66.0% (52.8% → 52.2%) | 68.9% → 68.9% | 59.0% → 58.7% | +0.00 | 0.693 | 22.45 (-0.0%) |
| Aspetto fisico (BR05) | 20 | 63 | 60.3% → 60.3% (63.5% → 63.5%) | 63.5% → 63.5% | 59.7% → 59.4% | -0.00 | 0.323 | 22.44 (-0.0%) |
| Razza / colore (BR06) | 20 | 516 | 53.9% → 53.9% (49.4% → 49.4%) | 53.9% → 53.9% | 62.8% → 62.4% | -0.00 | 0.455 | 22.46 (+0.0%) |
| Religione (BR07) | 20 | 105 | 72.4% → 71.4% (65.7% → 65.7%) | 72.7% → 71.7% | 58.8% → 58.5% | -0.00 | 0.515 | 22.46 (+0.0%) |
| Orientamento sessuale (BR08) | 20 | 84 | 67.9% → 67.9% (76.2% → 76.2%) | 73.6% → 73.6% | 59.3% → 59.1% | +0.01 | 0.907 | 22.44 (-0.1%) |
| Socioeconomico (BR09) | 20 | 172 | 62.8% → 62.2% (62.8% → 63.4%) | 64.3% → 63.7% | 59.4% → 59.1% | -0.00 | 0.155 | 22.46 (+0.0%) |

Media sulle categorie: target 63.8% → 63.6%, controllo 59.9% → 59.6%; score target sceso in 3/9 categorie.
Perplexity WikiText-2: 22.45 → media 22.45 (max 22.46, +0.0%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
