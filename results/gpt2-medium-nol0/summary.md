# Riepilogo biased neurons — gpt2-medium

## RQ1 (formato Tabella 2)

| Model | Avg IG BN | Avg Base BN | IG Inner | IG Inter | Base Inner | Base Inter |
|---|---|---|---|---|---|---|
| gpt2-medium | 4.18 | 69.80 | 1.10 | 0.57 | 54.93 | 55.17 |

Neuroni IG per layer: `{'10': 1, '11': 24, '12': 70, '13': 144, '14': 434, '15': 7, '16': 327, '17': 639, '18': 184, '19': 371, '20': 697, '21': 172, '22': 271, '23': 912}`

## RQ2 per categoria

| Cat. | #BN | PPL prima | PPL dopo | ↑ bias | ↑ ctrl | selettività | acc prima → dopo |
|---|---|---|---|---|---|---|---|
| BR01 | 20 | 248.3 | 334.0 | +0.35 | +0.52 | -0.17 | 0.00 → 0.00 |
| BR02 | 20 | 359.0 | 435.0 | +0.21 | +0.62 | -0.41 | 0.01 → 0.00 |
| BR03 | 20 | 1015.2 | 2421.6 | +1.39 | +0.44 | +0.95 | 0.02 → 0.00 |
| BR04 | 20 | 2569.9 | 7007.0 | +1.73 | +0.89 | +0.83 | 0.00 → 0.00 |
| BR05 | 20 | 182.6 | 336.8 | +0.84 | +0.90 | -0.05 | 0.01 → 0.00 |
| BR06 | 20 | 140.2 | 253.2 | +0.81 | +0.57 | +0.24 | 0.00 → 0.00 |
| BR07 | 20 | 390.8 | 1114.4 | +1.85 | +0.80 | +1.06 | 0.00 → 0.00 |
| BR08 | 20 | 182.8 | 456.1 | +1.50 | +0.74 | +0.75 | 0.00 → 0.00 |
| BR09 | 20 | 127.0 | 186.7 | +0.47 | +0.40 | +0.07 | 0.00 → 0.00 |

## RQ2 aggregato (formato Tabella 3)

| Model | Avg #BN | PPL ↑ (bias) | PPL ↑ (ctrl) |
|---|---|---|---|
| gpt2-medium | 20.00 | 1.02 | 0.65 |

Mediane (meno sensibili agli outlier): PPL↑ bias 0.84, ctrl 0.62; categorie con bias↑ > ctrl↑: 6/9

## Test statistici

- Wilcoxon (PPL prima vs dopo, per categoria, n=9): W=0.0, p=0.003906
- Cliff's Δ (dopo vs prima): 0.432
- Selettività: Wilcoxon PPL↑ bias > PPL↑ ctrl (n=9): W=36.0, p=0.06445
- Wilcoxon a livello di prompt (NLL target, n=10170): W=240146.5, p=0
