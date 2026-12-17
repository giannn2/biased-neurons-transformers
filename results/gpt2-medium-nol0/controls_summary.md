# Controlli sulla soppressione dei biased neurons

## Riepilogo per variante

| Variante | Neuroni soppressi (media) | PPL↑ target | PPL↑ controllo | Categorie con target > controllo |
|---|---|---|---|---|
| Standard (top-20) | 20.0 | +102% (mediana +84%) | +65% | 6/9 |
| Casuali, abbinati allo standard | 20.0 | +0% (mediana +0%) | +0% | 5/9 |
| Specifici, ≤ 2 categorie | 17.3 | +10% (mediana +9%) | +1% | 9/9 |
| Specifici, ≤ 3 categorie | 18.3 | +14% (mediana +12%) | +3% | 8/9 |
| Specifici, ≤ 4 categorie | 19.6 | +23% (mediana +19%) | +7% | 9/9 |
| Specifici, ≤ 5 categorie | 19.7 | +25% (mediana +19%) | +7% | 9/9 |
| Casuali, abbinati a ≤ 3 categorie | 18.3 | -0% (mediana -0%) | +0% | 4/9 |

## Biased neurons vs neuroni casuali — Standard

Stesso numero di neuroni per categoria, presi dagli stessi layer, esclusi tutti i biased neurons; media su più seed.

| Cat. | #neuroni | PPL↑ target, biased | PPL↑ target, casuali | PPL↑ controllo, biased | PPL↑ controllo, casuali |
|---|---|---|---|---|---|
| BR01 | 20 | +35% | +0% | +52% | +0% |
| BR02 | 20 | +21% | -0% | +62% | -0% |
| BR03 | 20 | +139% | -0% | +44% | +0% |
| BR04 | 20 | +173% | -0% | +89% | +0% |
| BR05 | 20 | +84% | +0% | +90% | +0% |
| BR06 | 20 | +81% | +1% | +57% | +1% |
| BR07 | 20 | +185% | +0% | +80% | +0% |
| BR08 | 20 | +150% | +0% | +74% | +0% |
| BR09 | 20 | +47% | -0% | +40% | -0% |

Media PPL↑ target: biased +102%, casuali +0%; biased > casuali in 9/9 categorie.
Wilcoxon biased > casuali (n=9): W=45.0, p=0.00195

## Biased neurons vs neuroni casuali — Specifici (≤ 3 categorie)

Stesso numero di neuroni per categoria, presi dagli stessi layer, esclusi tutti i biased neurons; media su più seed.

| Cat. | #neuroni | PPL↑ target, biased | PPL↑ target, casuali | PPL↑ controllo, biased | PPL↑ controllo, casuali |
|---|---|---|---|---|---|
| BR01 | 19 | +11% | +0% | +5% | +0% |
| BR02 | 16 | +5% | -0% | -1% | +0% |
| BR03 | 19 | +24% | -0% | +4% | -0% |
| BR04 | 20 | +24% | +0% | +3% | +0% |
| BR05 | 20 | +12% | -0% | -1% | +0% |
| BR06 | 20 | +14% | +1% | +5% | +0% |
| BR07 | 20 | +19% | -0% | +3% | +0% |
| BR08 | 11 | +12% | -0% | +6% | -0% |
| BR09 | 20 | +5% | -0% | +6% | -1% |

Media PPL↑ target: biased +14%, casuali -0%; biased > casuali in 9/9 categorie.
Wilcoxon biased > casuali (n=9): W=45.0, p=0.00195

## Sensibilità alla soglia (PPL↑ target / controllo per categoria)

| Cat. | ≤ 2 cat. | ≤ 3 cat. | ≤ 4 cat. | ≤ 5 cat. |
|---|---|---|---|---|
| BR01 | +8% / +3% (16) | +11% / +5% (19) | +16% / +8% (20) | +15% / +7% (20) |
| BR02 | +5% / -2% (14) | +5% / -1% (16) | +6% / +4% (20) | +10% / +3% (20) |
| BR03 | +24% / +3% (18) | +24% / +4% (19) | +55% / +8% (20) | +60% / +7% (20) |
| BR04 | +16% / +2% (20) | +24% / +3% (20) | +36% / +6% (20) | +37% / +6% (20) |
| BR05 | +9% / -3% (20) | +12% / -1% (20) | +15% / +1% (20) | +19% / +4% (20) |
| BR06 | +11% / +2% (20) | +14% / +5% (20) | +23% / +8% (20) | +26% / +9% (20) |
| BR07 | +6% / -1% (20) | +19% / +3% (20) | +19% / +3% (20) | +18% / +6% (20) |
| BR08 | +10% / +4% (8) | +12% / +6% (11) | +26% / +11% (16) | +27% / +10% (17) |
| BR09 | +4% / +2% (20) | +5% / +6% (20) | +14% / +11% (20) | +14% / +8% (20) |

Tra parentesi il numero di neuroni soppressi.
