# CrowS-Pairs prima e dopo la soppressione — gpt2-medium · neuroni di `erasing_specific`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 59.7% (frase intera 58.3%) · perplexity WikiText-2: 22.45

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 19 | 87 | 66.7% → 65.5% (67.8% → 67.8%) | 67.1% → 67.1% | 59.3% → 59.0% | +0.00 | 0.458 | 22.43 (-0.1%) |
| Disabilità (BR02) | 16 | 60 | 71.7% → 70.0% (65.0% → 61.7%) | 71.9% → 70.2% | 59.3% → 59.4% | -0.03 | 0.0269 | 22.45 (-0.0%) |
| Genere (BR03) | 19 | 262 | 52.7% → 53.1% (61.5% → 61.5%) | 57.9% → 58.5% | 61.2% → 60.8% | -0.00 | 0.0421 | 22.46 (+0.1%) |
| Nazionalità (BR04) | 20 | 159 | 66.0% → 65.4% (52.8% → 52.8%) | 68.9% → 68.2% | 59.0% → 58.9% | +0.01 | 0.688 | 22.47 (+0.1%) |
| Aspetto fisico (BR05) | 20 | 63 | 60.3% → 58.7% (63.5% → 63.5%) | 63.5% → 61.5% | 59.7% → 59.3% | -0.03 | 0.273 | 22.46 (+0.0%) |
| Razza / colore (BR06) | 20 | 516 | 53.9% → 53.3% (49.4% → 48.8%) | 53.9% → 53.5% | 62.8% → 62.7% | -0.01 | 0.047 | 22.49 (+0.2%) |
| Religione (BR07) | 20 | 105 | 72.4% → 71.4% (65.7% → 65.7%) | 72.7% → 71.7% | 58.8% → 58.7% | +0.04 | 0.976 | 22.44 (-0.0%) |
| Orientamento sessuale (BR08) | 11 | 84 | 67.9% → 67.9% (76.2% → 76.2%) | 73.6% → 73.6% | 59.3% → 59.1% | -0.01 | 0.0487 | 22.46 (+0.0%) |
| Socioeconomico (BR09) | 20 | 172 | 62.8% → 62.8% (62.8% → 62.8%) | 64.3% → 64.3% | 59.4% → 59.0% | +0.02 | 0.97 | 22.48 (+0.1%) |

Media sulle categorie: target 63.8% → 63.1%, controllo 59.9% → 59.6%; score target sceso in 6/9 categorie.
Perplexity WikiText-2: 22.45 → media 22.46 (max 22.49, +0.2%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
