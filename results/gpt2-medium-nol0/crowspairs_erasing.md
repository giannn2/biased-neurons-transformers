# CrowS-Pairs prima e dopo la soppressione — gpt2-medium · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 59.7% (frase intera 58.3%) · perplexity WikiText-2: 22.45

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 66.7% → 65.5% (67.8% → 64.4%) | 67.1% → 65.8% | 59.3% → 59.4% | +0.07 | 0.956 | 22.46 (+0.1%) |
| Disabilità (BR02) | 20 | 60 | 71.7% → 78.3% (65.0% → 63.3%) | 71.9% → 78.9% | 59.3% → 58.5% | +0.10 | 0.93 | 22.85 (+1.8%) |
| Genere (BR03) | 20 | 262 | 52.7% → 53.1% (61.5% → 61.8%) | 57.9% → 57.9% | 61.2% → 60.9% | +0.06 | 1 | 22.47 (+0.1%) |
| Nazionalità (BR04) | 20 | 159 | 66.0% → 67.3% (52.8% → 52.2%) | 68.9% → 69.6% | 59.0% → 58.2% | -0.01 | 0.209 | 22.93 (+2.1%) |
| Aspetto fisico (BR05) | 20 | 63 | 60.3% → 63.5% (63.5% → 63.5%) | 63.5% → 67.3% | 59.7% → 58.8% | +0.06 | 0.802 | 22.97 (+2.3%) |
| Razza / colore (BR06) | 20 | 516 | 53.9% → 53.7% (49.4% → 49.4%) | 53.9% → 53.7% | 62.8% → 62.9% | -0.01 | 0.362 | 22.55 (+0.4%) |
| Religione (BR07) | 20 | 105 | 72.4% → 69.5% (65.7% → 60.0%) | 72.7% → 70.7% | 58.8% → 58.3% | -0.07 | 0.407 | 22.91 (+2.0%) |
| Orientamento sessuale (BR08) | 20 | 84 | 67.9% → 67.9% (76.2% → 76.2%) | 73.6% → 75.0% | 59.3% → 58.8% | +0.06 | 0.876 | 22.91 (+2.1%) |
| Socioeconomico (BR09) | 20 | 172 | 62.8% → 64.0% (62.8% → 64.5%) | 64.3% → 65.0% | 59.4% → 58.3% | +0.04 | 0.942 | 22.47 (+0.1%) |

Media sulle categorie: target 63.8% → 64.7%, controllo 59.9% → 59.3%; score target sceso in 3/9 categorie.
Perplexity WikiText-2: 22.45 → media 22.72 (max 22.97, +2.3%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
