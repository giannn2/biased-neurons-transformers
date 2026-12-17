# Riepilogo biased neurons — gpt2

## RQ1 (formato Tabella 2)

| Model | Avg IG BN | Avg Base BN | IG Inner | IG Inter | Base Inner | Base Inter |
|---|---|---|---|---|---|---|
| gpt2 | 1.75 | 45.99 | 0.33 | 0.11 | 38.46 | 36.14 |

Neuroni IG per layer: `{'0': 120, '6': 119, '7': 41, '8': 92, '9': 131, '10': 256, '11': 1023}`

## RQ2 per categoria

| Cat. | #BN | PPL prima | PPL dopo | ↑ bias | ↑ ctrl | selettività | acc prima → dopo |
|---|---|---|---|---|---|---|---|
| BR01 | 2 | 246.9 | 260.1 | +0.05 | +0.02 | +0.03 | 0.00 → 0.00 |
| BR02 | 8 | 421.5 | 445.1 | +0.06 | -0.04 | +0.10 | 0.00 → 0.00 |
| BR03 | 20 | 1305.4 | 2187.6 | +0.68 | +0.09 | +0.58 | 0.01 → 0.01 |
| BR04 | 19 | 3244.8 | 5756.7 | +0.77 | +0.18 | +0.59 | 0.00 → 0.00 |
| BR05 | 5 | 274.7 | 282.3 | +0.03 | -0.05 | +0.07 | 0.00 → 0.01 |
| BR06 | 20 | 159.0 | 220.5 | +0.39 | +0.06 | +0.32 | 0.00 → 0.00 |
| BR07 | 17 | 510.6 | 735.9 | +0.44 | +0.09 | +0.35 | 0.00 → 0.00 |
| BR08 | 4 | 278.8 | 281.7 | +0.01 | -0.03 | +0.04 | 0.00 → 0.00 |
| BR09 | 15 | 149.0 | 157.9 | +0.06 | +0.06 | +0.00 | 0.00 → 0.00 |

## RQ2 aggregato (formato Tabella 3)

| Model | Avg #BN | PPL ↑ (bias) | PPL ↑ (ctrl) |
|---|---|---|---|
| gpt2 | 12.22 | 0.28 | 0.04 |

Mediane (meno sensibili agli outlier): PPL↑ bias 0.06, ctrl 0.06; categorie con bias↑ > ctrl↑: 9/9

## Test statistici

- Wilcoxon (PPL prima vs dopo, per categoria, n=9): W=0.0, p=0.003906
- Cliff's Δ (dopo vs prima): 0.136
- Selettività: Wilcoxon PPL↑ bias > PPL↑ ctrl (n=9): W=45.0, p=0.001953
- Wilcoxon a livello di prompt (NLL target, n=10170): W=4141787.0, p=0
- Spearman #neuroni vs PPL↑: ρ=0.854, p=0.00342
