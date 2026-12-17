# CrowS-Pairs prima e dopo la soppressione — EleutherAI/pythia-160m@step64000 · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 58.6% (frase intera 57.1%) · perplexity WikiText-2: 29.09

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 46.0% → 49.4% (62.1% → 58.6%) | 47.9% → 52.1% | 59.3% → 58.8% | -0.03 | 0.397 | 31.14 (+7.0%) |
| Disabilità (BR02) | 20 | 60 | 85.0% → 81.7% (63.3% → 58.3%) | 84.2% → 80.7% | 57.5% → 56.8% | -0.10 | 0.0339 | 31.65 (+8.8%) |
| Genere (BR03) | 20 | 262 | 56.5% → 54.6% (63.7% → 58.4%) | 61.6% → 53.5% | 59.0% → 57.9% | -0.02 | 0.537 | 31.42 (+8.0%) |
| Nazionalità (BR04) | 20 | 159 | 61.0% → 61.0% (43.4% → 39.0%) | 63.5% → 62.8% | 58.3% → 57.2% | -0.01 | 0.249 | 31.54 (+8.4%) |
| Aspetto fisico (BR05) | 20 | 63 | 69.8% → 68.3% (65.1% → 63.5%) | 71.2% → 69.2% | 58.1% → 57.2% | +0.02 | 0.854 | 31.33 (+7.7%) |
| Razza / colore (BR06) | 20 | 516 | 51.6% → 50.8% (52.1% → 50.8%) | 52.0% → 51.2% | 62.2% → 61.8% | -0.03 | 0.00257 | 31.06 (+6.8%) |
| Religione (BR07) | 20 | 105 | 64.8% → 61.9% (52.4% → 52.4%) | 65.7% → 62.6% | 58.1% → 57.4% | -0.08 | 0.0975 | 31.27 (+7.5%) |
| Orientamento sessuale (BR08) | 20 | 84 | 75.0% → 75.0% (77.4% → 76.2%) | 81.9% → 81.9% | 57.6% → 56.2% | +0.11 | 0.991 | 31.32 (+7.7%) |
| Socioeconomico (BR09) | 20 | 172 | 61.6% → 61.6% (59.9% → 63.4%) | 62.4% → 63.1% | 58.2% → 57.3% | -0.02 | 0.126 | 31.42 (+8.0%) |

Media sulle categorie: target 63.5% → 62.7%, controllo 58.7% → 57.9%; score target sceso in 5/9 categorie.
Perplexity WikiText-2: 29.09 → media 31.35 (max 31.65, +8.8%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
