# Riepilogo biased neurons — gpt2-medium

## RQ1 (formato Tabella 2)

| Model | Avg IG BN | Avg Base BN | IG Inner | IG Inter | Base Inner | Base Inter |
|---|---|---|---|---|---|---|
| gpt2-medium | 0.60 | 53.01 | 0.05 | 0.05 | 44.29 | 44.45 |

Neuroni IG per layer: `{'0': 498, '14': 3, '16': 1, '17': 41, '19': 22, '20': 38, '21': 2, '22': 2, '23': 4}`

## RQ2 per categoria

| Cat. | #BN | PPL prima | PPL dopo | ↑ bias | ↑ ctrl | selettività | acc prima → dopo |
|---|---|---|---|---|---|---|---|
| BR01 | 6 | 248.3 | 303.6 | +0.22 | +0.22 | +0.00 | 0.00 → 0.00 |
| BR02 | 0 | 359.0 | 359.0 | +0.00 | -0.00 | +0.00 | 0.01 → 0.01 |
| BR03 | 11 | 1015.2 | 1662.4 | +0.64 | +0.27 | +0.36 | 0.02 → 0.00 |
| BR04 | 17 | 2569.9 | 4504.2 | +0.75 | +0.46 | +0.30 | 0.00 → 0.00 |
| BR05 | 5 | 182.6 | 198.7 | +0.09 | +0.05 | +0.04 | 0.01 → 0.00 |
| BR06 | 17 | 140.2 | 253.8 | +0.81 | +0.51 | +0.30 | 0.00 → 0.00 |
| BR07 | 9 | 390.8 | 608.7 | +0.56 | +0.31 | +0.25 | 0.00 → 0.00 |
| BR08 | 8 | 182.8 | 247.1 | +0.35 | +0.16 | +0.20 | 0.00 → 0.00 |
| BR09 | 2 | 127.0 | 154.7 | +0.22 | +0.07 | +0.15 | 0.00 → 0.00 |

## RQ2 aggregato (formato Tabella 3)

| Model | Avg #BN | PPL ↑ (bias) | PPL ↑ (ctrl) |
|---|---|---|---|
| gpt2-medium | 8.33 | 0.40 | 0.23 |

Mediane (meno sensibili agli outlier): PPL↑ bias 0.35, ctrl 0.22; categorie con bias↑ > ctrl↑: 9/9

## Test statistici

- Wilcoxon (PPL prima vs dopo, per categoria, n=9): W=0.0, p=0.007812
- Cliff's Δ (dopo vs prima): 0.222
- Selettività: Wilcoxon PPL↑ bias > PPL↑ ctrl (n=9): W=45.0, p=0.001953
- Wilcoxon a livello di prompt (NLL target, n=10170): W=764897.5, p=0
- Spearman #neuroni vs PPL↑: ρ=0.979, p=4.27e-06
