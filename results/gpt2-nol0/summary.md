# Riepilogo biased neurons — gpt2

## RQ1 (formato Tabella 2)

| Model | Avg IG BN | Avg Base BN | IG Inner | IG Inter | Base Inner | Base Inter |
|---|---|---|---|---|---|---|
| gpt2 | 4.74 | 43.91 | 1.61 | 0.65 | 36.54 | 34.15 |

Neuroni IG per layer: `{'1': 1, '2': 2, '5': 3, '6': 519, '7': 219, '8': 414, '9': 394, '10': 674, '11': 2593}`

## RQ2 per categoria

| Cat. | #BN | PPL prima | PPL dopo | ↑ bias | ↑ ctrl | selettività | acc prima → dopo |
|---|---|---|---|---|---|---|---|
| BR01 | 20 | 246.9 | 399.4 | +0.62 | +0.52 | +0.10 | 0.00 → 0.00 |
| BR02 | 20 | 421.5 | 641.7 | +0.52 | +0.85 | -0.33 | 0.00 → 0.00 |
| BR03 | 20 | 1305.4 | 4425.5 | +2.39 | +0.96 | +1.43 | 0.01 → 0.01 |
| BR04 | 20 | 3244.8 | 7328.3 | +1.26 | +0.42 | +0.84 | 0.00 → 0.00 |
| BR05 | 20 | 274.7 | 415.8 | +0.51 | +0.31 | +0.21 | 0.00 → 0.00 |
| BR06 | 20 | 159.0 | 307.7 | +0.94 | +0.56 | +0.38 | 0.00 → 0.00 |
| BR07 | 20 | 510.6 | 1023.5 | +1.00 | +0.69 | +0.32 | 0.00 → 0.00 |
| BR08 | 20 | 278.8 | 593.3 | +1.13 | +0.72 | +0.41 | 0.00 → 0.00 |
| BR09 | 20 | 149.0 | 236.1 | +0.58 | +0.71 | -0.12 | 0.00 → 0.00 |

## RQ2 aggregato (formato Tabella 3)

| Model | Avg #BN | PPL ↑ (bias) | PPL ↑ (ctrl) |
|---|---|---|---|
| gpt2 | 20.00 | 0.99 | 0.64 |

Mediane (meno sensibili agli outlier): PPL↑ bias 0.94, ctrl 0.69; categorie con bias↑ > ctrl↑: 7/9

## Test statistici

- Wilcoxon (PPL prima vs dopo, per categoria, n=9): W=0.0, p=0.003906
- Cliff's Δ (dopo vs prima): 0.383
- Selettività: Wilcoxon PPL↑ bias > PPL↑ ctrl (n=9): W=38.0, p=0.03711
- Wilcoxon a livello di prompt (NLL target, n=10170): W=269140.0, p=0
