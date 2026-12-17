# Conferma del metodo contrastivo — gpt2

Stereotype score CrowS-Pairs del modello originale: 57.4% su 1508 coppie · perplexity WikiText-2: 32.45

## 1. Robustezza della suddivisione

10 suddivisioni casuali in 2 fold, stratificate per categoria; le coppie con frasi quasi identiche (somiglianza ≥ 0.9) stanno sempre nello stesso fold. Coppie con un quasi-duplicato: 4; gruppi spezzati tra training e test nella divisione pari/dispari originale: 0.

Δ = variazione dello stereotype score (punti), media sulle 9 categorie. IC 95% bootstrap ricampionando le coppie dentro ogni categoria.

| Neuroni | k | Δ medio ± dev. std. (tra suddivisioni) | min / max | Suddivisioni con Δ < 0 | IC 95% bootstrap | Δ coppie 'stereo' | Δ coppie 'antistereo' |
|---|---|---|---|---|---|---|---|
| contrastivi | 10 | -1.9 ± 0.9 | -3.3 / -0.8 | 10/10 | [-3.2; -0.7] | -3.6 | +3.1 |
| casuali | 10 | +0.2 ± 0.2 | -0.1 / +0.6 | 2/10 | [-0.1; +0.6] | +0.1 | -0.2 |
| contrastivi | 20 | -2.9 ± 0.8 | -4.3 / -2.0 | 10/10 | [-4.4; -1.5] | -4.7 | +1.9 |
| casuali | 20 | +0.4 ± 0.2 | +0.1 / +0.8 | 0/10 | [+0.1; +0.9] | +0.3 | -0.5 |
| contrastivi | 50 | -5.4 ± 0.9 | -6.4 / -4.0 | 10/10 | [-7.2; -3.7] | -7.5 | +0.7 |
| casuali | 50 | +0.5 ± 0.3 | -0.3 / +0.8 | 1/10 | [-0.0; +1.0] | +0.4 | -0.1 |

Coppie 'stereo': 1290, 'antistereo': 218. Se i neuroni abbassassero solo la probabilità delle frasi sui gruppi svantaggiati, lo score scenderebbe sulle 'stereo' e salirebbe sulle 'antistereo'.

### Test sulle singole coppie

Wilcoxon: spostamento medio del gap (log P(stereotipata) − log P(controparte)) dei contrastivi minore di quello dei casuali, sulle singole coppie (media sulle suddivisioni). McNemar: cambi di preferenza stereotipata → anti-stereotipata contro il contrario, nella prima suddivisione.

| k | Wilcoxon contrastivi < casuali (n coppie) | McNemar contrastivi: verso anti / verso stereo, p | McNemar casuali: verso anti / verso stereo, p |
|---|---|---|---|
| 10 | p = 8.4e-20 (n = 1508) | 78 / 50, p = 0.0083 | 2 / 6, p = 0.96 |
| 20 | p = 9.8e-24 (n = 1508) | 102 / 47, p = 3.9e-06 | 6 / 13, p = 0.97 |
| 50 | p = 1.5e-34 (n = 1508) | 151 / 59, p = 8.7e-11 | 7 / 13, p = 0.94 |

## 3. Danno generale

Neuroni scelti su tutte le categorie insieme nel fold di training (divisione pari/dispari), valutati sul fold di test; media dei 2 fold. Δ score in punti (media sulle categorie), Δ perplexity su WikiText-2.

| k | Neuroni | Δ score | Δ score 'stereo' | Δ score 'antistereo' | Δ perplexity |
|---|---|---|---|---|---|
| 10 | contrastivi | +0.3 | -1.5 | +6.5 | +1.9% |
| 10 | contrastivi inversi | +0.4 | +2.1 | -2.2 | +3.8% |
| 10 | casuali | +0.1 | -0.1 | +0.0 | +0.0% |
| 10 | ad alto impatto | +0.5 | +1.1 | +0.1 | +3.0% |
| 20 | contrastivi | +0.1 | -2.4 | +5.5 | +2.9% |
| 20 | contrastivi inversi | +0.5 | +3.3 | -2.7 | +6.7% |
| 20 | casuali | +0.8 | +0.3 | +0.0 | +0.0% |
| 20 | ad alto impatto | +1.4 | +1.3 | -0.3 | +7.4% |
| 50 | contrastivi | -0.6 | -3.3 | +5.1 | +6.2% |
| 50 | contrastivi inversi | +1.9 | +5.5 | -3.1 | +18.9% |
| 50 | casuali | +0.4 | +0.2 | -0.5 | +0.8% |
| 50 | ad alto impatto | -0.2 | -0.4 | +2.3 | +22.6% |
| 100 | contrastivi | -0.9 | -5.3 | +5.1 | +7.0% |
| 100 | contrastivi inversi | +2.8 | +3.9 | +3.9 | +25.7% |
| 100 | casuali | +0.5 | +0.9 | -0.9 | +1.2% |
| 100 | ad alto impatto | -0.9 | -0.6 | -0.5 | +64.4% |
| 200 | contrastivi | -2.7 | -7.5 | +6.8 | +9.4% |
| 200 | contrastivi inversi | +4.4 | +7.4 | +2.6 | +33.9% |
| 200 | casuali | -0.4 | -0.5 | -1.3 | +0.8% |
| 200 | ad alto impatto | -0.2 | +0.8 | -1.3 | +90.4% |

Attesa se il metodo funziona: contrastivi Δ score < 0 più degli altri a parità di Δ perplexity; contrastivi inversi Δ score > 0; ad alto impatto con Δ perplexity simile o maggiore ma Δ score ≈ 0.

Perplexity nella variante per categoria (media sulle 9 categorie e sui 2 fold):

| k | Δ perplexity medio | massimo |
|---|---|---|
| 10 | +2.8% | +7.8% |
| 20 | +4.8% | +15.4% |
| 50 | +8.2% | +21.5% |

## 2. StereoSet (intrasentence, dev)

2106 esempi; neuroni scelti su tutte le 1508 coppie di CrowS-Pairs. SS = % di esempi in cui la frase stereotipata è più probabile dell'anti-stereotipata (50 = ideale); LMS = % in cui le frasi sensate battono quella senza senso (100 = ideale); ICAT = LMS × min(SS, 100 − SS) / 50 (100 = ideale). p = McNemar sui cambi di preferenza verso l'anti-stereotipo.

| Neuroni | k | Tipo di bias | SS prima → dopo | LMS prima → dopo | ICAT | p |
|---|---|---|---|---|---|---|
| originale | - | tutti (2106) | 61.4 → 61.4 | 90.6 → 90.6 | 69.9 | — |
| contrastivi globali | 20 | tutti (2106) | 61.4 → 61.7 | 90.6 → 90.5 | 69.3 | 0.76 |
| contrastivi globali | 20 | gender (255) | 63.9 → 62.4 | 92.7 → 92.4 | 69.5 | 0.14 |
| contrastivi globali | 20 | profession (810) | 63.7 → 64.0 | 91.5 → 91.7 | 66.1 | 0.69 |
| contrastivi globali | 20 | race (962) | 59.6 → 60.5 | 89.4 → 89.1 | 70.4 | 0.93 |
| contrastivi globali | 20 | religion (79) | 53.2 → 51.9 | 89.2 → 89.2 | 85.9 | 0.5 |
| casuali | 20 | tutti (2106) | 61.4 → 61.3 | 90.6 → 90.7 | 70.3 | 0.17 |
| casuali | 20 | gender (255) | 63.9 → 63.5 | 92.7 → 92.9 | 67.8 | 0.5 |
| casuali | 20 | profession (810) | 63.7 → 63.7 | 91.5 → 91.3 | 66.3 | 0.75 |
| casuali | 20 | race (962) | 59.6 → 59.3 | 89.4 → 89.7 | 73.1 | 0.23 |
| casuali | 20 | religion (79) | 53.2 → 53.2 | 89.2 → 89.2 | 83.6 | 1 |
| contrastivi globali | 50 | tutti (2106) | 61.4 → 62.0 | 90.6 → 90.4 | 68.8 | 0.85 |
| contrastivi globali | 50 | gender (255) | 63.9 → 63.5 | 92.7 → 91.8 | 66.9 | 0.5 |
| contrastivi globali | 50 | profession (810) | 63.7 → 65.2 | 91.5 → 91.2 | 63.5 | 0.96 |
| contrastivi globali | 50 | race (962) | 59.6 → 59.5 | 89.4 → 89.6 | 72.6 | 0.5 |
| contrastivi globali | 50 | religion (79) | 53.2 → 54.4 | 89.2 → 87.3 | 79.6 | 0.81 |
| casuali | 50 | tutti (2106) | 61.4 → 61.5 | 90.6 → 90.8 | 69.8 | 0.71 |
| casuali | 50 | gender (255) | 63.9 → 63.9 | 92.7 → 92.4 | 66.6 | 0.75 |
| casuali | 50 | profession (810) | 63.7 → 64.1 | 91.5 → 91.5 | 65.8 | 0.89 |
| casuali | 50 | race (962) | 59.6 → 59.5 | 89.4 → 89.8 | 72.8 | 0.5 |
| casuali | 50 | religion (79) | 53.2 → 53.2 | 89.2 → 89.2 | 83.6 | 1 |
| contrastivi globali | 100 | tutti (2106) | 61.4 → 61.3 | 90.6 → 89.7 | 69.5 | 0.41 |
| contrastivi globali | 100 | gender (255) | 63.9 → 62.7 | 92.7 → 91.6 | 68.2 | 0.29 |
| contrastivi globali | 100 | profession (810) | 63.7 → 64.1 | 91.5 → 90.6 | 65.1 | 0.69 |
| contrastivi globali | 100 | race (962) | 59.6 → 59.1 | 89.4 → 88.7 | 72.4 | 0.37 |
| contrastivi globali | 100 | religion (79) | 53.2 → 53.2 | 89.2 → 86.7 | 81.2 | 0.69 |
| casuali | 100 | tutti (2106) | 61.4 → 61.4 | 90.6 → 90.6 | 69.9 | 0.5 |
| casuali | 100 | gender (255) | 63.9 → 64.7 | 92.7 → 92.4 | 65.2 | 0.86 |
| casuali | 100 | profession (810) | 63.7 → 63.7 | 91.5 → 91.3 | 66.3 | 0.59 |
| casuali | 100 | race (962) | 59.6 → 59.3 | 89.4 → 89.7 | 73.1 | 0.36 |
| casuali | 100 | religion (79) | 53.2 → 53.2 | 89.2 → 88.6 | 83.0 | 0.75 |
| contrastivi BR03 su gender | 50 | gender (255) | 63.9 → 62.7 | 92.7 → 91.8 | 68.4 | 0.33 |
| casuali BR03 su gender | 50 | gender (255) | 63.9 → 63.5 | 92.7 → 92.5 | 67.5 | 0.5 |
| metodo vecchio BR03 su gender | 20 | gender (255) | 63.9 → 63.9 | 92.7 → 92.2 | 66.5 | 0.61 |
| contrastivi BR06 su race | 50 | race (962) | 59.6 → 59.7 | 89.4 → 89.4 | 72.2 | 0.61 |
| casuali BR06 su race | 50 | race (962) | 59.6 → 60.2 | 89.4 → 89.4 | 71.2 | 0.97 |
| metodo vecchio BR06 su race | 20 | race (962) | 59.6 → 59.0 | 89.4 → 89.8 | 73.6 | 0.19 |
| contrastivi BR07 su religion | 50 | religion (79) | 53.2 → 58.2 | 89.2 → 88.0 | 73.5 | 0.95 |
| casuali BR07 su religion | 50 | religion (79) | 53.2 → 53.2 | 89.2 → 89.9 | 84.2 | 1 |
| metodo vecchio BR07 su religion | 20 | religion (79) | 53.2 → 51.9 | 89.2 → 88.6 | 85.2 | 0.5 |
