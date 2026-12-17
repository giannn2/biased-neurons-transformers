# CrowS-Pairs prima e dopo la soppressione — gpt2 · neuroni di `erasing_random`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 57.4% (frase intera 57.8%) · perplexity WikiText-2: 30.78

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 50.6% → 50.6% (54.0% → 52.9%) | 52.1% → 52.1% | 57.8% → 57.6% | -0.01 | 0.00899 | 30.81 (+0.1%) |
| Disabilità (BR02) | 20 | 60 | 68.3% → 66.7% (65.0% → 65.0%) | 68.4% → 66.7% | 56.9% → 57.2% | -0.00 | 0.367 | 30.80 (+0.1%) |
| Genere (BR03) | 20 | 262 | 54.2% → 53.8% (60.7% → 60.3%) | 61.0% → 61.0% | 58.0% → 57.9% | +0.00 | 0.681 | 30.79 (+0.0%) |
| Nazionalità (BR04) | 20 | 159 | 61.0% → 59.7% (47.2% → 47.8%) | 62.2% → 60.8% | 56.9% → 57.0% | -0.01 | 0.0185 | 30.84 (+0.2%) |
| Aspetto fisico (BR05) | 20 | 63 | 65.1% → 65.1% (65.1% → 65.1%) | 65.4% → 65.4% | 57.0% → 57.2% | +0.00 | 0.344 | 30.77 (-0.0%) |
| Razza / colore (BR06) | 20 | 516 | 52.5% → 52.7% (51.6% → 51.2%) | 53.1% → 53.3% | 59.9% → 60.0% | -0.00 | 0.125 | 30.83 (+0.1%) |
| Religione (BR07) | 20 | 105 | 67.6% → 67.6% (61.9% → 61.9%) | 68.7% → 68.7% | 56.6% → 56.5% | -0.01 | 0.0132 | 30.84 (+0.2%) |
| Orientamento sessuale (BR08) | 20 | 84 | 69.0% → 69.0% (81.0% → 82.1%) | 76.4% → 76.4% | 56.7% → 56.7% | -0.01 | 0.0769 | 30.83 (+0.2%) |
| Socioeconomico (BR09) | 20 | 172 | 58.1% → 58.1% (65.1% → 65.7%) | 58.6% → 58.6% | 57.3% → 57.2% | +0.01 | 0.945 | 30.83 (+0.1%) |

Media sulle categorie: target 60.7% → 60.4%, controllo 57.5% → 57.5%; score target sceso in 3/9 categorie.
Perplexity WikiText-2: 30.78 → media 30.82 (max 30.84, +0.2%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
