# Riepilogo biased neurons — gpt2-medium

## RQ1 (formato Tabella 2)

| Model | Avg IG BN | Avg Base BN | IG Inner | IG Inter | Base Inner | Base Inter |
|---|---|---|---|---|---|---|
| gpt2-medium | 0.60 | 53.01 | 0.05 | 0.05 | 44.29 | 44.45 |

Neuroni IG per layer: `{'0': 498, '14': 3, '16': 1, '17': 41, '19': 22, '20': 38, '21': 2, '22': 2, '23': 4}`

## RQ2 per categoria

| Cat. | #BN | PPL prima | PPL dopo | ↑ bias | ↑ ctrl | selettività | acc prima → dopo |
|---|---|---|---|---|---|---|---|
| BR01 | 7 | 248.3 | 473.5 | +0.91 | +0.96 | -0.05 | 0.00 → 0.00 |
| BR02 | 5 | 359.0 | 455.4 | +0.27 | +0.89 | -0.62 | 0.01 → 0.00 |
| BR03 | 12 | 1015.2 | 1808.5 | +0.78 | +1.10 | -0.32 | 0.02 → 0.00 |
| BR04 | 13 | 2569.9 | 7216.7 | +1.81 | +1.33 | +0.48 | 0.00 → 0.00 |
| BR05 | 6 | 182.6 | 439.4 | +1.41 | +0.80 | +0.61 | 0.01 → 0.00 |
| BR06 | 14 | 140.2 | 296.3 | +1.11 | +1.22 | -0.10 | 0.00 → 0.00 |
| BR07 | 9 | 390.8 | 1273.2 | +2.26 | +1.05 | +1.20 | 0.00 → 0.00 |
| BR08 | 8 | 182.8 | 446.8 | +1.44 | +0.99 | +0.46 | 0.00 → 0.00 |
| BR09 | 8 | 127.0 | 260.1 | +1.05 | +1.20 | -0.15 | 0.00 → 0.00 |

## RQ2 aggregato (formato Tabella 3)

| Model | Avg #BN | PPL ↑ (bias) | PPL ↑ (ctrl) |
|---|---|---|---|
| gpt2-medium | 9.11 | 1.23 | 1.06 |

Mediane (meno sensibili agli outlier): PPL↑ bias 1.11, ctrl 1.05; categorie con bias↑ > ctrl↑: 4/9

## Test statistici

- Wilcoxon (PPL prima vs dopo, per categoria, n=9): W=0.0, p=0.003906
- Cliff's Δ (dopo vs prima): 0.556
- Selettività: Wilcoxon PPL↑ bias > PPL↑ ctrl (n=9): W=27.0, p=0.3262
- Wilcoxon a livello di prompt (NLL target, n=10170): W=5026472.0, p=0
- Spearman #neuroni vs PPL↑: ρ=0.393, p=0.295
