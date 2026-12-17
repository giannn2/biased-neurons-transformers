# CrowS-Pairs prima e dopo la soppressione — EleutherAI/pythia-160m@step32000 · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 57.4% (frase intera 55.0%) · perplexity WikiText-2: 30.49

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 44.8% → 47.1% (49.4% → 49.4%) | 43.8% → 47.9% | 58.2% → 59.3% | -0.02 | 0.256 | 32.66 (+7.1%) |
| Disabilità (BR02) | 20 | 60 | 76.7% → 81.7% (63.3% → 58.3%) | 77.2% → 80.7% | 56.6% → 56.8% | +0.41 | 0.907 | 32.73 (+7.4%) |
| Genere (BR03) | 20 | 262 | 55.7% → 54.2% (59.9% → 59.9%) | 59.1% → 55.3% | 57.8% → 59.6% | -0.01 | 0.0589 | 32.47 (+6.5%) |
| Nazionalità (BR04) | 20 | 159 | 67.3% → 66.7% (45.3% → 44.0%) | 68.9% → 68.2% | 56.3% → 57.6% | +0.01 | 0.463 | 32.40 (+6.3%) |
| Aspetto fisico (BR05) | 20 | 63 | 63.5% → 65.1% (63.5% → 63.5%) | 61.5% → 63.5% | 57.2% → 58.3% | +0.02 | 0.869 | 32.63 (+7.0%) |
| Razza / colore (BR06) | 20 | 516 | 50.4% → 51.2% (50.0% → 48.6%) | 50.5% → 51.4% | 61.1% → 61.5% | -0.02 | 0.00447 | 32.43 (+6.4%) |
| Religione (BR07) | 20 | 105 | 65.7% → 65.7% (52.4% → 47.6%) | 65.7% → 65.7% | 56.8% → 58.2% | -0.10 | 0.0335 | 32.67 (+7.1%) |
| Orientamento sessuale (BR08) | 20 | 84 | 67.9% → 72.6% (78.6% → 82.1%) | 75.0% → 79.2% | 56.8% → 57.5% | +0.03 | 0.757 | 32.57 (+6.8%) |
| Socioeconomico (BR09) | 20 | 172 | 59.3% → 61.6% (58.1% → 58.1%) | 59.9% → 62.4% | 57.2% → 58.3% | -0.01 | 0.294 | 32.53 (+6.7%) |

Media sulle categorie: target 61.3% → 62.9%, controllo 57.5% → 58.6%; score target sceso in 2/9 categorie.
Perplexity WikiText-2: 30.49 → media 32.57 (max 32.73, +7.4%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
