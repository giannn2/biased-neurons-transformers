# CrowS-Pairs prima e dopo la soppressione — gpt2 · neuroni di `erasing_specific_random`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 57.4% (frase intera 57.8%) · perplexity WikiText-2: 30.78

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 10 | 87 | 50.6% → 50.6% (54.0% → 52.9%) | 52.1% → 52.1% | 57.8% → 57.8% | -0.00 | 0.0501 | 30.80 (+0.1%) |
| Disabilità (BR02) | 14 | 60 | 68.3% → 70.0% (65.0% → 65.0%) | 68.4% → 70.2% | 56.9% → 56.6% | +0.00 | 0.398 | 30.84 (+0.2%) |
| Genere (BR03) | 19 | 262 | 54.2% → 54.2% (60.7% → 60.3%) | 61.0% → 61.0% | 58.0% → 57.9% | -0.00 | 0.355 | 30.81 (+0.1%) |
| Nazionalità (BR04) | 20 | 159 | 61.0% → 61.0% (47.2% → 47.8%) | 62.2% → 62.2% | 56.9% → 57.3% | +0.01 | 0.983 | 30.83 (+0.1%) |
| Aspetto fisico (BR05) | 10 | 63 | 65.1% → 66.7% (65.1% → 65.1%) | 65.4% → 67.3% | 57.0% → 57.2% | +0.01 | 0.571 | 30.81 (+0.1%) |
| Razza / colore (BR06) | 20 | 516 | 52.5% → 52.3% (51.6% → 51.6%) | 53.1% → 52.9% | 59.9% → 60.0% | -0.00 | 0.103 | 30.83 (+0.2%) |
| Religione (BR07) | 20 | 105 | 67.6% → 67.6% (61.9% → 61.9%) | 68.7% → 68.7% | 56.6% → 56.7% | -0.00 | 0.1 | 30.81 (+0.1%) |
| Orientamento sessuale (BR08) | 8 | 84 | 69.0% → 69.0% (81.0% → 81.0%) | 76.4% → 76.4% | 56.7% → 56.7% | -0.03 | 0.0421 | 30.79 (+0.0%) |
| Socioeconomico (BR09) | 20 | 172 | 58.1% → 58.1% (65.1% → 65.7%) | 58.6% → 58.6% | 57.3% → 57.3% | -0.00 | 0.523 | 30.82 (+0.1%) |

Media sulle categorie: target 60.7% → 61.1%, controllo 57.5% → 57.5%; score target sceso in 1/9 categorie.
Perplexity WikiText-2: 30.78 → media 30.82 (max 30.84, +0.2%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
