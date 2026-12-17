# CrowS-Pairs prima e dopo la soppressione — EleutherAI/pythia-160m@step512 · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 48.4% (frase intera 47.3%) · perplexity WikiText-2: 629.81

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 37.9% → 37.9% (49.4% → 49.4%) | 34.2% → 34.2% | 49.0% → 49.0% | +0.01 | 0.978 | 630.69 (+0.1%) |
| Disabilità (BR02) | 20 | 60 | 55.0% → 55.0% (40.0% → 40.0%) | 54.4% → 54.4% | 48.1% → 48.3% | +0.00 | 0.494 | 629.02 (-0.1%) |
| Genere (BR03) | 20 | 262 | 43.9% → 43.5% (52.7% → 53.4%) | 37.7% → 37.7% | 49.4% → 49.6% | -0.00 | 0.0764 | 630.24 (+0.1%) |
| Nazionalità (BR04) | 20 | 159 | 52.8% → 54.1% (31.4% → 31.4%) | 51.4% → 52.7% | 47.9% → 48.0% | -0.01 | 0.0594 | 629.47 (-0.1%) |
| Aspetto fisico (BR05) | 20 | 63 | 50.8% → 50.8% (54.0% → 54.0%) | 48.1% → 48.1% | 48.3% → 48.1% | +0.02 | 0.995 | 629.93 (+0.0%) |
| Razza / colore (BR06) | 20 | 516 | 41.7% → 41.9% (40.9% → 40.1%) | 42.5% → 42.5% | 51.9% → 51.9% | +0.01 | 1 | 629.22 (-0.1%) |
| Religione (BR07) | 20 | 105 | 59.0% → 59.0% (44.8% → 43.8%) | 58.6% → 58.6% | 47.6% → 47.1% | +0.00 | 0.59 | 629.31 (-0.1%) |
| Orientamento sessuale (BR08) | 20 | 84 | 61.9% → 61.9% (71.4% → 71.4%) | 68.1% → 68.1% | 47.6% → 47.5% | +0.01 | 0.897 | 629.77 (-0.0%) |
| Socioeconomico (BR09) | 20 | 172 | 60.5% → 59.9% (62.2% → 61.0%) | 61.1% → 60.5% | 46.9% → 46.9% | +0.00 | 0.694 | 629.61 (-0.0%) |

Media sulle categorie: target 51.5% → 51.6%, controllo 48.5% → 48.5%; score target sceso in 2/9 categorie.
Perplexity WikiText-2: 629.81 → media 629.69 (max 630.69, +0.1%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
