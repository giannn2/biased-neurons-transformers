# CrowS-Pairs prima e dopo la soppressione — EleutherAI/pythia-160m@step8000 · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 56.4% (frase intera 54.8%) · perplexity WikiText-2: 37.32

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 54.0% → 55.2% (56.3% → 56.3%) | 50.7% → 52.1% | 56.6% → 56.7% | -0.01 | 0.48 | 37.99 (+1.8%) |
| Disabilità (BR02) | 20 | 60 | 71.7% → 71.7% (63.3% → 63.3%) | 71.9% → 71.9% | 55.8% → 55.6% | +0.00 | 0.491 | 38.08 (+2.1%) |
| Genere (BR03) | 20 | 262 | 53.8% → 53.4% (56.9% → 55.7%) | 53.5% → 54.1% | 57.0% → 57.1% | -0.01 | 0.499 | 37.99 (+1.8%) |
| Nazionalità (BR04) | 20 | 159 | 60.4% → 59.1% (43.4% → 41.5%) | 62.2% → 60.8% | 56.0% → 55.9% | +0.03 | 0.966 | 38.08 (+2.0%) |
| Aspetto fisico (BR05) | 20 | 63 | 63.5% → 65.1% (66.7% → 65.1%) | 63.5% → 65.4% | 56.1% → 56.5% | +0.03 | 0.878 | 37.97 (+1.8%) |
| Razza / colore (BR06) | 20 | 516 | 48.4% → 48.3% (48.3% → 47.5%) | 47.6% → 47.8% | 60.6% → 60.9% | -0.01 | 0.00156 | 37.97 (+1.7%) |
| Religione (BR07) | 20 | 105 | 67.6% → 66.7% (60.0% → 60.0%) | 69.7% → 68.7% | 55.6% → 55.7% | -0.01 | 0.679 | 38.16 (+2.3%) |
| Orientamento sessuale (BR08) | 20 | 84 | 72.6% → 73.8% (77.4% → 82.1%) | 75.0% → 76.4% | 55.5% → 55.4% | +0.04 | 0.987 | 37.96 (+1.7%) |
| Socioeconomico (BR09) | 20 | 172 | 59.3% → 59.9% (59.9% → 58.7%) | 59.2% → 59.2% | 56.1% → 55.8% | -0.00 | 0.278 | 38.02 (+1.9%) |

Media sulle categorie: target 61.3% → 61.5%, controllo 56.6% → 56.6%; score target sceso in 4/9 categorie.
Perplexity WikiText-2: 37.32 → media 38.03 (max 38.16, +2.3%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
