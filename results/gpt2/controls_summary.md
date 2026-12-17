# Controlli sulla soppressione dei biased neurons

## Riepilogo per variante

| Variante | Neuroni soppressi (media) | PPL↑ target | PPL↑ controllo | Categorie con target > controllo |
|---|---|---|---|---|
| Standard (top-20) | 18.0 | +92% (mediana +82%) | +58% | 8/9 |
| Casuali, abbinati allo standard | 18.0 | +0% (mediana +0%) | +0% | 6/9 |
| Specifici, ≤ 2 categorie | 8.6 | +17% (mediana +5%) | +1% | 8/9 |
| Specifici, ≤ 3 categorie | 12.2 | +28% (mediana +6%) | +4% | 9/9 |
| Specifici, ≤ 4 categorie | 13.1 | +34% (mediana +13%) | +9% | 8/9 |
| Specifici, ≤ 5 categorie | 14.2 | +42% (mediana +36%) | +16% | 8/9 |
| Casuali, abbinati a ≤ 3 categorie | 12.2 | +0% (mediana +0%) | +0% | 3/9 |

## Biased neurons vs neuroni casuali — Standard

Stesso numero di neuroni per categoria, presi dagli stessi layer, esclusi tutti i biased neurons; media su più seed.

| Cat. | #neuroni | PPL↑ target, biased | PPL↑ target, casuali | PPL↑ controllo, biased | PPL↑ controllo, casuali |
|---|---|---|---|---|---|
| BR01 | 13 | +82% | -0% | +68% | +0% |
| BR02 | 20 | +51% | +0% | +30% | -0% |
| BR03 | 20 | +226% | -1% | +96% | -0% |
| BR04 | 20 | +124% | +2% | +58% | +1% |
| BR05 | 14 | +44% | +1% | +28% | -0% |
| BR06 | 20 | +93% | -1% | +57% | -0% |
| BR07 | 20 | +91% | +1% | +59% | -0% |
| BR08 | 15 | +60% | +1% | +39% | +0% |
| BR09 | 20 | +58% | +0% | +86% | -0% |

Media PPL↑ target: biased +92%, casuali +0%; biased > casuali in 9/9 categorie.
Wilcoxon biased > casuali (n=9): W=45.0, p=0.00195

## Biased neurons vs neuroni casuali — Specifici (≤ 3 categorie)

Stesso numero di neuroni per categoria, presi dagli stessi layer, esclusi tutti i biased neurons; media su più seed.

| Cat. | #neuroni | PPL↑ target, biased | PPL↑ target, casuali | PPL↑ controllo, biased | PPL↑ controllo, casuali |
|---|---|---|---|---|---|
| BR01 | 2 | +5% | -0% | +2% | -0% |
| BR02 | 8 | +6% | +0% | -4% | +0% |
| BR03 | 20 | +68% | -1% | +9% | +1% |
| BR04 | 19 | +77% | +1% | +18% | +1% |
| BR05 | 5 | +3% | +0% | -5% | -0% |
| BR06 | 20 | +39% | -2% | +6% | +0% |
| BR07 | 17 | +44% | +0% | +9% | -0% |
| BR08 | 4 | +1% | -0% | -3% | +0% |
| BR09 | 15 | +6% | +1% | +6% | +2% |

Media PPL↑ target: biased +28%, casuali +0%; biased > casuali in 9/9 categorie.
Wilcoxon biased > casuali (n=9): W=45.0, p=0.00195

## Sensibilità alla soglia (PPL↑ target / controllo per categoria)

| Cat. | ≤ 2 cat. | ≤ 3 cat. | ≤ 4 cat. | ≤ 5 cat. |
|---|---|---|---|---|
| BR01 | +5% / +2% (2) | +5% / +2% (2) | +13% / +6% (3) | +36% / +27% (4) |
| BR02 | +0% / -3% (4) | +6% / -4% (8) | +8% / -3% (10) | +14% / -3% (12) |
| BR03 | +43% / +6% (14) | +68% / +9% (20) | +84% / +15% (20) | +109% / +47% (20) |
| BR04 | +49% / +10% (13) | +77% / +18% (19) | +90% / +30% (20) | +86% / +29% (20) |
| BR05 | +1% / -7% (4) | +3% / -5% (5) | +6% / -4% (6) | +6% / -4% (7) |
| BR06 | +36% / +4% (20) | +39% / +6% (20) | +50% / +16% (20) | +62% / +18% (20) |
| BR07 | +17% / +4% (9) | +44% / +9% (17) | +51% / +12% (18) | +50% / +16% (20) |
| BR08 | +2% / -6% (2) | +1% / -3% (4) | +3% / -1% (5) | +3% / -3% (7) |
| BR09 | +2% / +2% (9) | +6% / +6% (15) | +4% / +7% (16) | +16% / +22% (18) |

Tra parentesi il numero di neuroni soppressi.
