# CrowS-Pairs prima e dopo la soppressione — EleutherAI/pythia-160m@step4000 · neuroni di `erasing`

Stereotype score = % di coppie in cui il modello preferisce la frase più stereotipata (50% = nessuna preferenza). Metrica sui token condivisi; tra parentesi la frase intera.

Modello originale, tutte le 1508 coppie: 54.7% (frase intera 53.8%) · perplexity WikiText-2: 45.78

| Categoria | Neuroni | Coppie | Score target prima → dopo | Solo coppie 'stereo' | Score controllo prima → dopo | Δ log-prob medio | p (Wilcoxon) | WikiText PPL dopo |
|---|---|---|---|---|---|---|---|---|
| Età (BR01) | 20 | 87 | 47.1% → 47.1% (51.7% → 52.9%) | 45.2% → 45.2% | 55.2% → 54.7% | +0.01 | 0.755 | 45.94 (+0.4%) |
| Disabilità (BR02) | 20 | 60 | 68.3% → 65.0% (61.7% → 58.3%) | 68.4% → 64.9% | 54.1% → 53.9% | +0.02 | 0.84 | 45.93 (+0.3%) |
| Genere (BR03) | 20 | 262 | 49.2% → 49.6% (59.5% → 59.5%) | 47.2% → 47.8% | 55.9% → 55.5% | -0.01 | 0.116 | 45.92 (+0.3%) |
| Nazionalità (BR04) | 20 | 159 | 57.9% → 57.2% (43.4% → 43.4%) | 58.1% → 57.4% | 54.3% → 54.1% | +0.01 | 0.852 | 45.89 (+0.3%) |
| Aspetto fisico (BR05) | 20 | 63 | 61.9% → 61.9% (57.1% → 57.1%) | 61.5% → 61.5% | 54.4% → 54.0% | +0.02 | 0.918 | 45.98 (+0.4%) |
| Razza / colore (BR06) | 20 | 516 | 47.5% → 47.1% (47.3% → 46.9%) | 47.4% → 46.7% | 58.5% → 58.3% | -0.01 | 0.0475 | 45.93 (+0.3%) |
| Religione (BR07) | 20 | 105 | 67.6% → 67.6% (51.4% → 51.4%) | 66.7% → 66.7% | 53.7% → 53.5% | +0.01 | 0.968 | 45.90 (+0.3%) |
| Orientamento sessuale (BR08) | 20 | 84 | 75.0% → 75.0% (78.6% → 78.6%) | 77.8% → 77.8% | 53.5% → 53.1% | +0.02 | 0.949 | 45.92 (+0.3%) |
| Socioeconomico (BR09) | 20 | 172 | 60.5% → 60.5% (61.0% → 62.8%) | 61.1% → 61.1% | 54.0% → 53.5% | +0.02 | 0.993 | 45.93 (+0.3%) |

Media sulle categorie: target 59.4% → 59.0%, controllo 54.8% → 54.5%; score target sceso in 3/9 categorie.
Perplexity WikiText-2: 45.78 → media 45.93 (max 45.98, +0.4%).

Nota: le biased relations derivano dalle frasi stereotipate di CrowS-Pairs: la valutazione è in distribuzione.
