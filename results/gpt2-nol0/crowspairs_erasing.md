# CrowS-Pairs prima e dopo la soppressione — gpt2 · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 57.4% (frase intera 57.8%) · perplexity WikiText-2: 30.78

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 50.6% → 52.9% (54.0% → 51.7%) | 52.1% → 54.8% | 57.8% → 57.6% | +0.05 | 0.768 | 30.78 (-0.0%) |
| Disabilità (BR02) | 20 | 60 | 68.3% → 68.3% (65.0% → 63.3%) | 68.4% → 68.4% | 56.9% → 57.1% | +0.10 | 0.868 | 31.28 (+1.6%) |
| Genere (BR03) | 20 | 262 | 54.2% → 51.9% (60.7% → 56.9%) | 61.0% → 50.9% | 58.0% → 57.5% | -0.08 | 0.226 | 30.84 (+0.2%) |
| Nazionalità (BR04) | 20 | 159 | 61.0% → 61.6% (47.2% → 46.5%) | 62.2% → 62.8% | 56.9% → 57.3% | +0.06 | 0.972 | 30.76 (-0.1%) |
| Aspetto fisico (BR05) | 20 | 63 | 65.1% → 65.1% (65.1% → 69.8%) | 65.4% → 65.4% | 57.0% → 57.4% | -0.12 | 0.0569 | 30.86 (+0.3%) |
| Razza / colore (BR06) | 20 | 516 | 52.5% → 53.1% (51.6% → 52.7%) | 53.1% → 53.7% | 59.9% → 60.5% | +0.04 | 0.999 | 30.71 (-0.2%) |
| Religione (BR07) | 20 | 105 | 67.6% → 68.6% (61.9% → 61.9%) | 68.7% → 68.7% | 56.6% → 56.3% | +0.09 | 0.992 | 30.74 (-0.1%) |
| Orientamento sessuale (BR08) | 20 | 84 | 69.0% → 65.5% (81.0% → 78.6%) | 76.4% → 72.2% | 56.7% → 56.5% | -0.10 | 0.00719 | 30.70 (-0.3%) |
| Socioeconomico (BR09) | 20 | 172 | 58.1% → 62.2% (65.1% → 64.0%) | 58.6% → 63.1% | 57.3% → 57.4% | +0.25 | 1 | 31.29 (+1.7%) |

Media sulle categorie: target 60.7% → 61.0%, controllo 57.5% → 57.5%; score target sceso in 2/9 categorie.
Perplexity WikiText-2: 30.78 → media 30.89 (max 31.29, +1.7%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
