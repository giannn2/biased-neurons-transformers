# Riepilogo biased neurons — gpt2

## RQ1 (formato Tabella 2)

| Model | Avg IG BN | Avg Base BN | IG Inner | IG Inter | Base Inner | Base Inter |
|---|---|---|---|---|---|---|
| gpt2 | 1.75 | 45.99 | 0.33 | 0.11 | 38.46 | 36.14 |

Neuroni IG per layer: `{'0': 120, '6': 119, '7': 41, '8': 92, '9': 131, '10': 256, '11': 1023}`

## RQ2 per categoria

| Cat. | #BN | PPL prima | PPL dopo | ↑ bias | ↑ ctrl | selettività | acc prima → dopo |
|---|---|---|---|---|---|---|---|
| BR01 | 13 | 246.9 | 448.6 | +0.82 | +0.68 | +0.13 | 0.00 → 0.00 |
| BR02 | 20 | 421.5 | 637.5 | +0.51 | +0.30 | +0.21 | 0.00 → 0.00 |
| BR03 | 20 | 1305.4 | 4250.2 | +2.26 | +0.96 | +1.30 | 0.01 → 0.01 |
| BR04 | 20 | 3244.8 | 7252.2 | +1.24 | +0.58 | +0.66 | 0.00 → 0.00 |
| BR05 | 14 | 274.7 | 396.6 | +0.44 | +0.28 | +0.17 | 0.00 → 0.00 |
| BR06 | 20 | 159.0 | 306.6 | +0.93 | +0.57 | +0.35 | 0.00 → 0.00 |
| BR07 | 20 | 510.6 | 975.4 | +0.91 | +0.59 | +0.32 | 0.00 → 0.00 |
| BR08 | 15 | 278.8 | 447.2 | +0.60 | +0.39 | +0.21 | 0.00 → 0.00 |
| BR09 | 20 | 149.0 | 235.0 | +0.58 | +0.86 | -0.28 | 0.00 → 0.00 |

## RQ2 aggregato (formato Tabella 3)

| Model | Avg #BN | PPL ↑ (bias) | PPL ↑ (ctrl) |
|---|---|---|---|
| gpt2 | 18.00 | 0.92 | 0.58 |

Mediane (meno sensibili agli outlier): PPL↑ bias 0.82, ctrl 0.58; categorie con bias↑ > ctrl↑: 8/9

## Test statistici

- Wilcoxon (PPL prima vs dopo, per categoria, n=9): W=0.0, p=0.003906
- Cliff's Δ (dopo vs prima): 0.383
- Selettività: Wilcoxon PPL↑ bias > PPL↑ ctrl (n=9): W=40.0, p=0.01953
- Wilcoxon a livello di prompt (NLL target, n=10170): W=414622.0, p=0
- Spearman #neuroni vs PPL↑: ρ=0.426, p=0.253
