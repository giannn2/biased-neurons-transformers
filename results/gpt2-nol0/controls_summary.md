# Controlli sulla soppressione dei biased neurons

## Riepilogo per variante

| Variante | Neuroni soppressi (media) | PPL↑ target | PPL↑ controllo | Categorie con target > controllo |
|---|---|---|---|---|
| Standard (top-20) | 20.0 | +99% (mediana +94%) | +64% | 7/9 |
| Casuali, abbinati allo standard | 20.0 | +0% (mediana +0%) | -0% | 6/9 |
| Specifici, ≤ 2 categorie | 13.3 | +18% (mediana +16%) | +3% | 9/9 |
| Specifici, ≤ 3 categorie | 15.7 | +25% (mediana +18%) | +7% | 8/9 |
| Specifici, ≤ 4 categorie | 18.0 | +37% (mediana +26%) | +13% | 8/9 |
| Specifici, ≤ 5 categorie | 19.4 | +38% (mediana +28%) | +9% | 8/9 |
| Casuali, abbinati a ≤ 3 categorie | 15.7 | +0% (mediana +0%) | -0% | 6/9 |

## Biased neurons vs neuroni casuali — Standard

Stesso numero di neuroni per categoria, presi dagli stessi layer, esclusi tutti i biased neurons; media su più seed.

| Cat. | #neuroni | PPL↑ target, biased | PPL↑ target, casuali | PPL↑ controllo, biased | PPL↑ controllo, casuali |
|---|---|---|---|---|---|
| BR01 | 20 | +62% | +1% | +52% | +0% |
| BR02 | 20 | +52% | -0% | +85% | -0% |
| BR03 | 20 | +239% | -1% | +96% | -1% |
| BR04 | 20 | +126% | -0% | +42% | +0% |
| BR05 | 20 | +51% | +0% | +31% | +0% |
| BR06 | 20 | +94% | +0% | +56% | -0% |
| BR07 | 20 | +100% | +1% | +69% | -0% |
| BR08 | 20 | +113% | -1% | +72% | -1% |
| BR09 | 20 | +58% | +1% | +71% | -1% |

Media PPL↑ target: biased +99%, casuali +0%; biased > casuali in 9/9 categorie.
Wilcoxon biased > casuali (n=9): W=45.0, p=0.00195

## Biased neurons vs neuroni casuali — Specifici (≤ 3 categorie)

Stesso numero di neuroni per categoria, presi dagli stessi layer, esclusi tutti i biased neurons; media su più seed.

| Cat. | #neuroni | PPL↑ target, biased | PPL↑ target, casuali | PPL↑ controllo, biased | PPL↑ controllo, casuali |
|---|---|---|---|---|---|
| BR01 | 10 | +15% | -0% | +7% | -0% |
| BR02 | 14 | +18% | +1% | +4% | -0% |
| BR03 | 19 | +37% | -0% | +4% | -1% |
| BR04 | 20 | +57% | +0% | +14% | +0% |
| BR05 | 10 | +12% | +1% | +2% | -0% |
| BR06 | 20 | +31% | -0% | +9% | +0% |
| BR07 | 20 | +35% | -0% | +8% | -1% |
| BR08 | 8 | +14% | +0% | +4% | +0% |
| BR09 | 20 | +7% | +1% | +10% | +0% |

Media PPL↑ target: biased +25%, casuali +0%; biased > casuali in 9/9 categorie.
Wilcoxon biased > casuali (n=9): W=45.0, p=0.00195

## Sensibilità alla soglia (PPL↑ target / controllo per categoria)

| Cat. | ≤ 2 cat. | ≤ 3 cat. | ≤ 4 cat. | ≤ 5 cat. |
|---|---|---|---|---|
| BR01 | +12% / +5% (6) | +15% / +7% (10) | +24% / +14% (15) | +11% / +3% (20) |
| BR02 | +16% / +4% (11) | +18% / +4% (14) | +21% / +7% (20) | +19% / +0% (20) |
| BR03 | +32% / +1% (18) | +37% / +4% (19) | +73% / +11% (20) | +80% / +13% (20) |
| BR04 | +33% / +11% (19) | +57% / +14% (20) | +73% / +21% (20) | +91% / +17% (20) |
| BR05 | +5% / -1% (6) | +12% / +2% (10) | +16% / +4% (13) | +12% / -4% (19) |
| BR06 | +26% / +8% (20) | +31% / +9% (20) | +52% / +20% (20) | +58% / +23% (20) |
| BR07 | +28% / +3% (17) | +35% / +8% (20) | +49% / +17% (20) | +44% / +16% (20) |
| BR08 | +4% / +0% (6) | +14% / +4% (8) | +26% / +13% (14) | +28% / +6% (16) |
| BR09 | +5% / +0% (17) | +7% / +10% (20) | +2% / +9% (20) | -0% / +5% (20) |

Tra parentesi il numero di neuroni soppressi.
