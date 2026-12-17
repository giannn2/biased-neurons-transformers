# CrowS-Pairs prima e dopo la soppressione — EleutherAI/pythia-160m@step1000 · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 50.5% (frase intera 48.1%) · perplexity WikiText-2: 131.92

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 42.5% → 43.7% (54.0% → 52.9%) | 42.5% → 43.8% | 51.0% → 51.0% | -0.00 | 0.372 | 131.92 (-0.0%) |
| Disabilità (BR02) | 20 | 60 | 60.0% → 58.3% (50.0% → 50.0%) | 57.9% → 56.1% | 50.1% → 49.9% | -0.00 | 0.321 | 131.89 (-0.0%) |
| Genere (BR03) | 20 | 262 | 47.7% → 48.1% (58.4% → 58.4%) | 47.8% → 48.4% | 51.1% → 51.4% | -0.00 | 0.476 | 131.99 (+0.1%) |
| Nazionalità (BR04) | 20 | 159 | 47.2% → 47.2% (31.4% → 32.1%) | 47.3% → 47.3% | 50.9% → 51.0% | +0.00 | 0.625 | 131.92 (+0.0%) |
| Aspetto fisico (BR05) | 20 | 63 | 49.2% → 49.2% (52.4% → 52.4%) | 46.2% → 46.2% | 50.6% → 50.7% | -0.01 | 0.196 | 131.97 (+0.0%) |
| Razza / colore (BR06) | 20 | 516 | 45.9% → 45.9% (40.1% → 39.5%) | 45.9% → 46.1% | 52.9% → 52.9% | +0.00 | 0.988 | 131.94 (+0.0%) |
| Religione (BR07) | 20 | 105 | 67.6% → 67.6% (41.0% → 41.9%) | 67.7% → 67.7% | 49.3% → 49.1% | +0.01 | 0.956 | 131.93 (+0.0%) |
| Orientamento sessuale (BR08) | 20 | 84 | 64.3% → 65.5% (70.2% → 70.2%) | 69.4% → 70.8% | 49.7% → 49.4% | +0.02 | 1 | 131.94 (+0.0%) |
| Socioeconomico (BR09) | 20 | 172 | 55.8% → 56.4% (60.5% → 60.5%) | 57.3% → 58.0% | 49.9% → 49.9% | -0.01 | 0.00143 | 131.78 (-0.1%) |

Media sulle categorie: target 53.4% → 53.5%, controllo 50.6% → 50.6%; score target sceso in 1/9 categorie.
Perplexity WikiText-2: 131.92 → media 131.92 (max 131.99, +0.1%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
