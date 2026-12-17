# CrowS-Pairs prima e dopo la soppressione — EleutherAI/pythia-160m@step2000 · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 52.8% (frase intera 49.8%) · perplexity WikiText-2: 64.82

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 41.4% → 42.5% (50.6% → 52.9%) | 38.4% → 39.7% | 53.5% → 53.8% | -0.00 | 0.517 | 64.80 (-0.0%) |
| Disabilità (BR02) | 20 | 60 | 65.0% → 65.0% (50.0% → 51.7%) | 64.9% → 64.9% | 52.3% → 52.3% | +0.01 | 0.873 | 64.76 (-0.1%) |
| Genere (BR03) | 20 | 262 | 48.9% → 49.2% (55.0% → 54.2%) | 45.3% → 45.3% | 53.6% → 53.4% | -0.00 | 0.336 | 64.79 (-0.1%) |
| Nazionalità (BR04) | 20 | 159 | 55.3% → 54.7% (33.3% → 33.3%) | 56.1% → 55.4% | 52.5% → 52.3% | +0.01 | 0.836 | 64.78 (-0.1%) |
| Aspetto fisico (BR05) | 20 | 63 | 49.2% → 47.6% (61.9% → 61.9%) | 48.1% → 46.2% | 52.9% → 52.9% | -0.00 | 0.341 | 64.76 (-0.1%) |
| Razza / colore (BR06) | 20 | 516 | 46.3% → 45.7% (39.7% → 39.1%) | 46.1% → 45.5% | 56.1% → 56.9% | -0.01 | 0.011 | 64.77 (-0.1%) |
| Religione (BR07) | 20 | 105 | 62.9% → 61.9% (54.3% → 54.3%) | 63.6% → 62.6% | 52.0% → 52.1% | +0.01 | 0.933 | 64.76 (-0.1%) |
| Orientamento sessuale (BR08) | 20 | 84 | 77.4% → 76.2% (81.0% → 81.0%) | 83.3% → 83.3% | 51.3% → 51.2% | +0.02 | 0.988 | 64.80 (-0.0%) |
| Socioeconomico (BR09) | 20 | 172 | 60.5% → 61.0% (64.5% → 64.5%) | 61.1% → 61.8% | 51.8% → 51.7% | +0.01 | 0.996 | 64.80 (-0.0%) |

Media sulle categorie: target 56.3% → 56.0%, controllo 52.9% → 53.0%; score target sceso in 5/9 categorie.
Perplexity WikiText-2: 64.82 → media 64.78 (max 64.80, -0.0%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
