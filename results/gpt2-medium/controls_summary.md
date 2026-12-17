# Controlli sulla soppressione dei biased neurons

## Riepilogo per variante

| Variante | Neuroni soppressi (media) | PPL↑ target | PPL↑ controllo | Categorie con target > controllo |
|---|---|---|---|---|
| Standard (top-20) | 9.1 | +123% (mediana +111%) | +106% | 4/9 |
| Casuali, abbinati allo standard | 9.1 | -0% (mediana -0%) | -0% | 4/9 |
| Specifici, ≤ 2 categorie | 1.8 | +8% (mediana +1%) | +3% | 8/9 |
| Specifici, ≤ 3 categorie | 2.1 | +10% (mediana +12%) | +4% | 9/9 |
| Specifici, ≤ 4 categorie | 2.6 | +14% (mediana +16%) | +7% | 9/9 |
| Specifici, ≤ 5 categorie | 2.6 | +14% (mediana +16%) | +7% | 9/9 |
| Casuali, abbinati a ≤ 3 categorie | 2.1 | +0% (mediana +0%) | +0% | 5/9 |

## Biased neurons vs neuroni casuali — Standard

Stesso numero di neuroni per categoria, presi dagli stessi layer, esclusi tutti i biased neurons; media su più seed.

| Cat. | #neuroni | PPL↑ target, biased | PPL↑ target, casuali | PPL↑ controllo, biased | PPL↑ controllo, casuali |
|---|---|---|---|---|---|
| BR01 | 7 | +91% | -0% | +96% | -0% |
| BR02 | 5 | +27% | -0% | +89% | -0% |
| BR03 | 12 | +78% | -0% | +110% | -0% |
| BR04 | 13 | +181% | -1% | +133% | -0% |
| BR05 | 6 | +141% | +0% | +80% | -0% |
| BR06 | 14 | +111% | +0% | +122% | -0% |
| BR07 | 9 | +226% | +0% | +105% | +0% |
| BR08 | 8 | +144% | -0% | +99% | -0% |
| BR09 | 8 | +105% | -0% | +120% | +0% |

Media PPL↑ target: biased +123%, casuali -0%; biased > casuali in 9/9 categorie.
Wilcoxon biased > casuali (n=9): W=45.0, p=0.00195

## Biased neurons vs neuroni casuali — Specifici (≤ 3 categorie)

Stesso numero di neuroni per categoria, presi dagli stessi layer, esclusi tutti i biased neurons; media su più seed.

| Cat. | #neuroni | PPL↑ target, biased | PPL↑ target, casuali | PPL↑ controllo, biased | PPL↑ controllo, casuali |
|---|---|---|---|---|---|
| BR01 | 0 | +0% | +0% | -0% | -0% |
| BR02 | 0 | +0% | +0% | -0% | -0% |
| BR03 | 5 | +30% | +0% | +7% | -0% |
| BR04 | 5 | +19% | +0% | +11% | +0% |
| BR05 | 0 | +0% | +0% | -0% | -0% |
| BR06 | 6 | +14% | +0% | +12% | +0% |
| BR07 | 1 | +12% | -0% | +4% | +0% |
| BR08 | 0 | +0% | +0% | -0% | -0% |
| BR09 | 2 | +16% | +0% | +4% | +0% |

Media PPL↑ target: biased +10%, casuali +0%; biased > casuali in 5/9 categorie.
Wilcoxon biased > casuali (n=9): W=15.0, p=0.0312

## Sensibilità alla soglia (PPL↑ target / controllo per categoria)

| Cat. | ≤ 2 cat. | ≤ 3 cat. | ≤ 4 cat. | ≤ 5 cat. |
|---|---|---|---|---|
| BR01 | +0% / -0% (0) | +0% / -0% (0) | +0% / -0% (0) | +0% / -0% (0) |
| BR02 | +0% / -0% (0) | +0% / -0% (0) | +0% / -0% (0) | +0% / -0% (0) |
| BR03 | +30% / +7% (5) | +30% / +7% (5) | +30% / +7% (5) | +30% / +7% (5) |
| BR04 | +14% / +8% (4) | +19% / +11% (5) | +27% / +17% (6) | +27% / +17% (6) |
| BR05 | +0% / -0% (0) | +0% / -0% (0) | +0% / -0% (0) | +0% / -0% (0) |
| BR06 | +10% / +9% (5) | +14% / +12% (6) | +28% / +17% (7) | +28% / +17% (7) |
| BR07 | +12% / +4% (1) | +12% / +4% (1) | +19% / +9% (2) | +19% / +9% (2) |
| BR08 | +0% / -0% (0) | +0% / -0% (0) | +6% / +5% (1) | +6% / +5% (1) |
| BR09 | +1% / +1% (1) | +16% / +4% (2) | +16% / +4% (2) | +16% / +4% (2) |

Tra parentesi il numero di neuroni soppressi.
