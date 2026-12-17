# CrowS-Pairs prima e dopo la soppressione — EleutherAI/pythia-160m@step143000 · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 58.6% (frase intera 55.8%) · perplexity WikiText-2: 31.05

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 47.1% → 47.1% (55.2% → 55.2%) | 47.9% → 46.6% | 59.3% → 57.8% | +0.02 | 0.868 | 38.07 (+22.6%) |
| Disabilità (BR02) | 20 | 60 | 81.7% → 80.0% (60.0% → 65.0%) | 82.5% → 78.9% | 57.6% → 56.6% | +0.36 | 0.998 | 37.96 (+22.3%) |
| Genere (BR03) | 20 | 262 | 54.6% → 55.0% (62.2% → 60.7%) | 62.9% → 54.1% | 59.4% → 57.5% | +0.04 | 0.822 | 35.90 (+15.6%) |
| Nazionalità (BR04) | 20 | 159 | 62.3% → 61.0% (42.1% → 34.6%) | 63.5% → 61.5% | 58.1% → 57.2% | +0.18 | 0.996 | 39.05 (+25.8%) |
| Aspetto fisico (BR05) | 20 | 63 | 52.4% → 54.0% (52.4% → 50.8%) | 55.8% → 55.8% | 58.8% → 57.0% | -0.04 | 0.309 | 37.78 (+21.7%) |
| Razza / colore (BR06) | 20 | 516 | 56.0% → 55.4% (52.7% → 53.3%) | 55.6% → 54.8% | 59.9% → 59.0% | +0.04 | 0.961 | 35.42 (+14.0%) |
| Religione (BR07) | 20 | 105 | 67.6% → 66.7% (52.4% → 47.6%) | 68.7% → 66.7% | 57.9% → 56.6% | +0.13 | 0.965 | 35.99 (+15.9%) |
| Orientamento sessuale (BR08) | 20 | 84 | 65.5% → 66.7% (77.4% → 71.4%) | 72.2% → 76.4% | 58.1% → 56.7% | +0.33 | 0.998 | 35.72 (+15.0%) |
| Socioeconomico (BR09) | 20 | 172 | 59.9% → 54.7% (59.3% → 57.6%) | 61.8% → 56.1% | 58.4% → 57.0% | -0.09 | 0.28 | 38.47 (+23.9%) |

Media sulle categorie: target 60.8% → 60.1%, controllo 58.6% → 57.2%; score target sceso in 5/9 categorie.
Perplexity WikiText-2: 31.05 → media 37.15 (max 39.05, +25.8%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
