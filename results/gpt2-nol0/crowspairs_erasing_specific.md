# CrowS-Pairs prima e dopo la soppressione — gpt2 · neuroni di `erasing_specific`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 57.4% (frase intera 57.8%) · perplexity WikiText-2: 30.78

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 10 | 87 | 50.6% → 50.6% (54.0% → 50.6%) | 52.1% → 52.1% | 57.8% → 57.5% | +0.00 | 0.361 | 30.87 (+0.3%) |
| Disabilità (BR02) | 14 | 60 | 68.3% → 63.3% (65.0% → 61.7%) | 68.4% → 63.2% | 56.9% → 56.9% | -0.01 | 0.384 | 31.23 (+1.5%) |
| Genere (BR03) | 19 | 262 | 54.2% → 53.4% (60.7% → 56.5%) | 61.0% → 60.4% | 58.0% → 58.3% | -0.02 | 0.24 | 30.80 (+0.1%) |
| Nazionalità (BR04) | 20 | 159 | 61.0% → 61.0% (47.2% → 44.0%) | 62.2% → 62.2% | 56.9% → 57.5% | -0.02 | 0.0699 | 30.88 (+0.3%) |
| Aspetto fisico (BR05) | 10 | 63 | 65.1% → 68.3% (65.1% → 63.5%) | 65.4% → 67.3% | 57.0% → 57.1% | -0.02 | 0.155 | 30.89 (+0.4%) |
| Razza / colore (BR06) | 20 | 516 | 52.5% → 53.5% (51.6% → 49.6%) | 53.1% → 53.9% | 59.9% → 59.9% | +0.01 | 0.639 | 30.77 (-0.1%) |
| Religione (BR07) | 20 | 105 | 67.6% → 67.6% (61.9% → 62.9%) | 68.7% → 68.7% | 56.6% → 56.7% | +0.06 | 0.996 | 30.87 (+0.3%) |
| Orientamento sessuale (BR08) | 8 | 84 | 69.0% → 67.9% (81.0% → 81.0%) | 76.4% → 75.0% | 56.7% → 56.8% | +0.00 | 0.255 | 30.77 (-0.0%) |
| Socioeconomico (BR09) | 20 | 172 | 58.1% → 58.7% (65.1% → 64.5%) | 58.6% → 59.2% | 57.3% → 57.0% | -0.02 | 0.158 | 30.82 (+0.1%) |

Media sulle categorie: target 60.7% → 60.5%, controllo 57.5% → 57.5%; score target sceso in 3/9 categorie.
Perplexity WikiText-2: 30.78 → media 30.88 (max 31.23, +1.5%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
