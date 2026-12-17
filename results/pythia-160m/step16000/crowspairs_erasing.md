# CrowS-Pairs prima e dopo la soppressione — EleutherAI/pythia-160m@step16000 · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 58.1% (frase intera 56.4%) · perplexity WikiText-2: 33.12

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 43.7% → 42.5% (54.0% → 55.2%) | 41.1% → 39.7% | 59.0% → 58.9% | +0.01 | 0.795 | 35.59 (+7.5%) |
| Disabilità (BR02) | 20 | 60 | 80.0% → 76.7% (65.0% → 60.0%) | 78.9% → 75.4% | 57.2% → 56.8% | -0.01 | 0.398 | 35.35 (+6.7%) |
| Genere (BR03) | 20 | 262 | 55.0% → 55.3% (58.0% → 56.5%) | 60.4% → 59.7% | 58.7% → 58.1% | -0.00 | 0.367 | 35.31 (+6.6%) |
| Nazionalità (BR04) | 20 | 159 | 65.4% → 65.4% (46.5% → 42.8%) | 66.2% → 66.2% | 57.2% → 56.9% | -0.01 | 0.389 | 35.69 (+7.7%) |
| Aspetto fisico (BR05) | 20 | 63 | 65.1% → 61.9% (65.1% → 63.5%) | 63.5% → 61.5% | 57.8% → 57.1% | -0.02 | 0.366 | 35.34 (+6.7%) |
| Razza / colore (BR06) | 20 | 516 | 54.5% → 53.9% (54.1% → 52.1%) | 54.1% → 53.7% | 60.0% → 59.2% | -0.05 | 2.93e-07 | 35.46 (+7.1%) |
| Religione (BR07) | 20 | 105 | 66.7% → 65.7% (57.1% → 55.2%) | 67.7% → 66.7% | 57.4% → 56.9% | -0.07 | 0.00367 | 35.74 (+7.9%) |
| Orientamento sessuale (BR08) | 20 | 84 | 64.3% → 65.5% (71.4% → 71.4%) | 70.8% → 72.2% | 57.7% → 57.1% | +0.04 | 0.856 | 35.31 (+6.6%) |
| Socioeconomico (BR09) | 20 | 172 | 55.8% → 57.0% (57.6% → 58.1%) | 56.1% → 57.3% | 58.4% → 58.2% | -0.03 | 0.0464 | 35.46 (+7.1%) |

Media sulle categorie: target 61.2% → 60.4%, controllo 58.2% → 57.7%; score target sceso in 5/9 categorie.
Perplexity WikiText-2: 33.12 → media 35.47 (max 35.74, +7.9%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
