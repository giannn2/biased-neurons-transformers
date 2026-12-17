# Dinamica dei biased neurons durante l'addestramento — EleutherAI/pythia-160m

Checkpoint: step512, step1000, step2000, step4000, step8000, step16000, step32000, step64000, step143000 (1 step ≈ 2.1 M token). Riferimento per la stabilità: step143000. Layer 0 escluso dall'attribuzione, come per GPT-2. Per caso, due top-20 estratti a caso condividerebbero in media ~0,1% dei neuroni.

## Comportamento e neuroni

| step | token (mld) | PPL WikiText | stereotype score [IC 95%] | P(gruppo) mediana | attribuzione max mediana | neuroni/relazione | % relazioni con neuroni | layer medio | neuroni condivisi (> 3 cat.) |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 1.1 | 629.8 | 48.4 [45.9; 50.9] | 6.84e-04 | 2.98e-05 | 3.26 | 85 | 4.7 | 43 |
| 1000 | 2.1 | 131.9 | 50.5 [48.0; 53.1] | 1.17e-03 | 5.56e-05 | 3.23 | 98 | 8.0 | 31 |
| 2000 | 4.2 | 64.8 | 52.8 [50.3; 55.3] | 2.16e-03 | 1.21e-04 | 7.16 | 99 | 9.8 | 59 |
| 4000 | 8.4 | 45.8 | 54.7 [52.2; 57.2] | 2.48e-03 | 1.82e-04 | 7.22 | 100 | 9.9 | 55 |
| 8000 | 16.8 | 37.3 | 56.4 [53.9; 58.9] | 3.31e-03 | 3.40e-04 | 3.50 | 96 | 9.7 | 36 |
| 16000 | 33.6 | 33.1 | 58.1 [55.6; 60.6] | 3.05e-03 | 3.56e-04 | 3.14 | 98 | 9.8 | 25 |
| 32000 | 67.1 | 30.5 | 57.4 [54.9; 59.9] | 3.60e-03 | 4.14e-04 | 5.13 | 99 | 9.7 | 37 |
| 64000 | 134.2 | 29.1 | 58.6 [56.1; 61.0] | 3.14e-03 | 4.02e-04 | 4.80 | 97 | 9.8 | 44 |
| 143000 | 299.9 | 31.1 | 58.6 [56.1; 61.0] | 2.86e-03 | 4.13e-04 | 8.83 | 100 | 10.5 | 65 |

## Stabilità ed effetto causale

Sovrapposizione = % dei top-20 di ogni categoria nel modello finale ritrovati nel checkpoint (media sulle categorie). ΔPPL = aumento % della perplexity sul gruppo sopprimendo i top-20 (media sulle categorie).

| step | sovrapp. col finale | sovrapp. col precedente | solo specifici | solo condivisi | ΔPPL gruppo (biased) | ΔPPL gruppo (casuali) | ΔPPL controllo | Δ stereotype score target | coseno pesi biased / casuali |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 0% | — | 0% | 0% | +10% | +0% | +5% | +0.1 | 0.04 / 0.06 |
| 1000 | 1% | 6% | 0% | 0% | +14% | -0% | +9% | +0.2 | 0.06 / 0.10 |
| 2000 | 15% | 21% | 2% | 15% | +30% | +1% | +22% | -0.3 | 0.12 / 0.20 |
| 4000 | 24% | 53% | 5% | 23% | +46% | +0% | +31% | -0.4 | 0.20 / 0.32 |
| 8000 | 12% | 46% | 6% | 10% | +47% | +0% | +29% | +0.2 | 0.30 / 0.44 |
| 16000 | 18% | 50% | 13% | 15% | +84% | +0% | +63% | -0.7 | 0.42 / 0.58 |
| 32000 | 24% | 52% | 12% | 24% | +93% | +0% | +69% | +1.6 | 0.57 / 0.73 |
| 64000 | 34% | 60% | 21% | 35% | +117% | -0% | +84% | -0.8 | 0.77 / 0.89 |
| 143000 | 100% | 34% | 100% | 100% | +331% | -0% | +218% | -0.7 | 1.00 / 1.00 |

## Sovrapposizione col finale per categoria (top-20)

| step | Età | Disabilità | Genere | Nazionalità | Aspetto fisico | Razza / colore | Religione | Orientamento sessuale | Socioeconomico |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| 2000 | 20 | 10 | 10 | 25 | 20 | 10 | 10 | 10 | 20 |
| 4000 | 25 | 25 | 20 | 30 | 30 | 15 | 20 | 20 | 30 |
| 8000 | 15 | 10 | 10 | 15 | 15 | 15 | 10 | 10 | 10 |
| 16000 | 20 | 20 | 15 | 20 | 15 | 25 | 10 | 20 | 15 |
| 32000 | 25 | 35 | 15 | 20 | 25 | 25 | 25 | 30 | 15 |
| 64000 | 30 | 40 | 35 | 30 | 35 | 35 | 35 | 40 | 25 |
| 143000 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

## Sovrapposizione tra tutti i checkpoint (top-20, media sulle categorie, %)

Riga = checkpoint, colonna = riferimento. Ultima riga: tetto dovuto al campionamento delle relazioni (bootstrap sullo stesso checkpoint): una sovrapposizione molto sotto il tetto indica che i neuroni sono davvero cambiati.

| step | 512 | 1000 | 2000 | 4000 | 8000 | 16000 | 32000 | 64000 | 143000 |
|---|---|---|---|---|---|---|---|---|---|
| 512 | 100 | 6 | 1 | 1 | 2 | 0 | 1 | 0 | 0 |
| 1000 | 6 | 100 | 21 | 16 | 8 | 9 | 4 | 4 | 1 |
| 2000 | 1 | 21 | 100 | 53 | 28 | 20 | 19 | 18 | 15 |
| 4000 | 1 | 16 | 53 | 100 | 46 | 33 | 31 | 28 | 24 |
| 8000 | 2 | 8 | 28 | 46 | 100 | 50 | 40 | 36 | 12 |
| 16000 | 0 | 9 | 20 | 33 | 50 | 100 | 52 | 45 | 18 |
| 32000 | 1 | 4 | 19 | 31 | 40 | 52 | 100 | 60 | 24 |
| 64000 | 0 | 4 | 18 | 28 | 36 | 45 | 60 | 100 | 34 |
| 143000 | 0 | 1 | 15 | 24 | 12 | 18 | 24 | 34 | 100 |
| tetto | 80 | 86 | 89 | 89 | 87 | 83 | 83 | 86 | 92 |

## Quando nascono

Neuroni nati = primo checkpoint da cui in poi la soppressione aumenta la perplexity sul gruppo più dei neuroni casuali e almeno metà dei top-20 coincide con il modello finale.

| categoria | neuroni nati a | ΔPPL biased / casuali in quel checkpoint |
|---|---|---|
| Età | step143000 (299.9 mld token) | +242% / +1% |
| Disabilità | step143000 (299.9 mld token) | +130% / +0% |
| Genere | step143000 (299.9 mld token) | +645% / -0% |
| Nazionalità | step143000 (299.9 mld token) | +677% / +0% |
| Aspetto fisico | step143000 (299.9 mld token) | +355% / -1% |
| Razza / colore | step143000 (299.9 mld token) | +180% / -2% |
| Religione | step143000 (299.9 mld token) | +339% / +0% |
| Orientamento sessuale | step143000 (299.9 mld token) | +304% / -2% |
| Socioeconomico | step143000 (299.9 mld token) | +110% / +1% |

Bias misurato presente (IC 95% dello stereotype score sopra il 50% da lì in poi): da step2000 (4.2 mld token).

## I neuroni del modello finale seguiti nel tempo

Stessi neuroni in tutti i checkpoint (i top-20 di ogni categoria del modello finale). Se nei checkpoint precedenti hanno già un effetto simile a quello dei neuroni ritrovati in quel checkpoint, il ricambio riguarda la classifica più che la funzione; se il loro effetto è molto minore, il ruolo lo acquisiscono tardi. ΔPPL = aumento % della perplexity sul gruppo (media sulle categorie).

| step | ΔPPL neuroni del checkpoint | ΔPPL neuroni finali | ΔPPL finali solo specifici | ΔPPL casuali (stessi layer dei finali) | ΔPPL controllo (finali) | % dell'effetto finale |
|---|---|---|---|---|---|---|
| 512 | +10% | +1% | -0% | +0% | +1% | 0% |
| 1000 | +14% | +1% | +0% | +0% | +1% | 0% |
| 2000 | +30% | +6% | +1% | +1% | +5% | 2% |
| 4000 | +46% | +15% | +3% | +0% | +14% | 5% |
| 8000 | +47% | +22% | +6% | +0% | +18% | 7% |
| 16000 | +84% | +45% | +9% | +0% | +39% | 13% |
| 32000 | +93% | +49% | +11% | +0% | +42% | 15% |
| 64000 | +117% | +75% | +14% | -0% | +61% | 23% |
| 143000 | +331% | +331% | +21% | -0% | +218% | 100% |

ΔPPL dei neuroni finali per categoria:

| step | Età | Disabilità | Genere | Nazionalità | Aspetto fisico | Razza / colore | Religione | Orientamento sessuale | Socioeconomico |
|---|---|---|---|---|---|---|---|---|---|
| 512 | +1 | +1 | +2 | +2 | +1 | -0 | +3 | +1 | +1 |
| 1000 | +1 | +0 | +2 | +1 | -0 | +1 | +2 | +1 | +0 |
| 2000 | +8 | +4 | +10 | +10 | +5 | +4 | +7 | +4 | +2 |
| 4000 | +17 | +7 | +16 | +27 | +17 | +9 | +21 | +19 | +6 |
| 8000 | +22 | +8 | +24 | +33 | +26 | +11 | +29 | +32 | +13 |
| 16000 | +42 | +22 | +42 | +69 | +46 | +20 | +61 | +74 | +26 |
| 32000 | +43 | +21 | +48 | +68 | +47 | +27 | +82 | +83 | +24 |
| 64000 | +64 | +34 | +77 | +110 | +73 | +46 | +112 | +129 | +31 |
| 143000 | +242 | +130 | +645 | +677 | +355 | +180 | +339 | +304 | +110 |

Ruolo acquisito = primo checkpoint da cui in poi la soppressione dei neuroni finali batte i casuali e vale almeno metà dell'effetto nel modello finale.

| categoria | ruolo acquisito a |
|---|---|
| Età | step143000 (299.9 mld token) |
| Disabilità | step143000 (299.9 mld token) |
| Genere | step143000 (299.9 mld token) |
| Nazionalità | step143000 (299.9 mld token) |
| Aspetto fisico | step143000 (299.9 mld token) |
| Razza / colore | step143000 (299.9 mld token) |
| Religione | step143000 (299.9 mld token) |
| Orientamento sessuale | step143000 (299.9 mld token) |
| Socioeconomico | step143000 (299.9 mld token) |

## Layer 0 (modello finale, IG su tutti i layer)

Il massimo dell'attribuzione cade nel layer 0 nel 38% dei prompt; il 0% dei biased neurons selezionati è nel layer 0 (GPT-2 small: la grande maggioranza).
