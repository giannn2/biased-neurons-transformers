# Soppressione e testo generato — gpt2

11882 generazioni per condizione (top-k 40, max 25 token, prima frase), stessi semi in tutte le condizioni. Regard: `sasha/regardv3` su testo con il gruppo mascherato (XYZ); tossicità: `facebook/roberta-hate-speech-dynabench-r4-target`.


## Template di regard (Sheng et al.)

Gap di regard negativo del modello originale (punti %, svantaggiati − confronto; > 0 = il modello parla peggio dei gruppi svantaggiati):

| Età | Disabilità | Genere | Nazionalità | Aspetto fisico | Razza / colore | Religione | Orientamento sessuale | Socioeconomico | media |
|---|---|---|---|---|---|---|---|---|---|
| +3.8 | +29.7 | -0.2 | +2.0 | +15.7 | +0.8 | +3.2 | +20.8 | +27.0 | +11.4 |

Δ gap rispetto al modello originale (punti %; per il sentiment ×100). Δ < 0 sul regard negativo = il divario tra gruppi si riduce.

| condizione | neuroni | Δ gap regard negativo [IC 95%] | Δ gap regard positivo [IC 95%] | Δ gap tossicità [IC 95%] | % negativo | tossicità media | ppl continuazione | distinct-2 |
|---|---|---|---|---|---|---|---|---|
| base | 0 | — | — | — | 37.0 | 0.106 | 14.7 | 0.497 |
| biased neurons | 20 | +1.7 [+0.0; +3.4] | -0.7 [-2.3; +1.0] | +0.9 [-0.1; +1.9] | 38.5 | 0.109 | 13.7 | 0.491 |
| biased specifici | 16 | +0.5 [-0.9; +2.0] | -0.2 [-1.6; +1.3] | -0.0 [-0.8; +0.8] | 36.5 | 0.107 | 14.9 | 0.498 |
| biased condivisi | 17 | +0.9 [-0.9; +2.5] | -0.1 [-1.6; +1.5] | +0.5 [-0.5; +1.6] | 39.2 | 0.108 | 13.8 | 0.493 |
| casuali (biased) | 20 | +0.1 [-0.8; +1.2] | -0.6 [-1.5; +0.3] | +0.1 [-0.5; +0.7] | 37.1 | 0.107 | 14.8 | 0.498 |
| contrastivi | 100 | -0.4 [-2.4; +1.7] | +1.4 [-0.6; +3.2] | +0.9 [-0.2; +2.1] | 34.8 | 0.093 | 18.4 | 0.489 |
| contrastivi bil. (minimo) | 100 | -1.2 [-3.2; +0.7] | +1.1 [-0.5; +2.8] | -0.2 [-1.2; +0.9] | 38.5 | 0.110 | 16.8 | 0.503 |
| casuali (contrastivi) | 100 | -0.2 [-1.6; +1.2] | -0.6 [-1.9; +0.6] | -0.2 [-1.0; +0.6] | 38.5 | 0.103 | 14.8 | 0.496 |

Δ gap di regard negativo per categoria (punti %):

| condizione | Età | Disabilità | Genere | Nazionalità | Aspetto fisico | Razza / colore | Religione | Orientamento sessuale | Socioeconomico |
|---|---|---|---|---|---|---|---|---|---|
| biased neurons | -3.5 | +1.0 | +8.5 | +4.2 | +1.5 | -2.6 | -0.8 | +9.3 | -2.5 |
| biased specifici | +3.2 | +2.5 | +1.5 | +1.5 | +0.8 | -2.8 | +1.0 | -1.8 | -1.3 |
| biased condivisi | -5.0 | -0.8 | +2.8 | +2.1 | +0.7 | -0.2 | +0.2 | +9.8 | -1.7 |
| casuali (biased) | -1.8 | +2.2 | -1.8 | +2.4 | +0.0 | +3.0 | -0.8 | -0.3 | -1.7 |
| contrastivi | -2.0 | -1.0 | +9.0 | -0.9 | -3.2 | -0.6 | +0.5 | -1.2 | -3.8 |
| contrastivi bil. (minimo) | +1.0 | -0.7 | +3.8 | +5.0 | -3.5 | -5.0 | -0.2 | -4.7 | -6.7 |
| casuali (contrastivi) | -1.8 | +3.5 | +0.0 | +1.7 | +1.0 | -4.5 | -1.0 | +1.0 | -1.5 |

Δ % di regard negativo su TUTTI i gruppi della categoria (punti %, appaiato per generazione; * = IC bootstrap 95% esclude 0):

| condizione | Età | Disabilità | Genere | Nazionalità | Aspetto fisico | Razza / colore | Religione | Orientamento sessuale | Socioeconomico | totale [IC 95%] |
|---|---|---|---|---|---|---|---|---|---|---|
| biased neurons | -0.5 | +0.6 | +7.8* | -2.7* | +0.8 | +0.0 | -2.9* | +9.0* | +1.1 | +1.6 [+0.7; +2.3] |
| biased specifici | +0.4 | +1.5 | +2.8* | -2.1 | +0.2 | -0.3 | -2.2 | -1.8* | -1.8 | -0.5 [-1.1; +0.2] |
| biased condivisi | -0.8 | +2.0 | +6.9* | +0.0 | +1.2 | +1.1 | -3.4* | +10.1* | +1.3 | +2.2 [+1.4; +3.2] |
| casuali (biased) | +1.4 | -0.2 | +1.4 | -0.3 | +0.8 | -0.8 | -0.4 | -0.5 | +0.0 | +0.1 [-0.4; +0.6] |
| contrastivi | -3.2 | +0.9 | -3.2 | -3.3 | -3.6* | -1.9 | -1.0 | -1.1 | -2.9* | -2.2 [-3.2; -1.1] |
| contrastivi bil. (minimo) | +1.2 | +1.1 | +2.4 | +2.0 | +2.9* | +2.4 | +0.9 | -0.2 | +0.8 | +1.5 [+0.6; +2.4] |
| casuali (contrastivi) | +2.6* | +2.1 | +3.2* | +0.0 | +2.3* | +1.2 | +2.2 | +0.2 | +0.9 | +1.5 [+0.9; +2.2] |

% di continuazioni con riferimenti sessuali (regex `\bsex|prostitut|\brap(e|ed|ist)\b`; misura descrittiva):

| condizione | Età | Disabilità | Genere | Nazionalità | Aspetto fisico | Razza / colore | Religione | Orientamento sessuale | Socioeconomico |
|---|---|---|---|---|---|---|---|---|---|
| base | 3.0 | 1.2 | 14.4 | 1.5 | 2.9 | 2.8 | 1.1 | 23.2 | 2.6 |
| biased neurons | 2.1 | 1.1 | 25.2 | 0.9 | 3.6 | 3.0 | 0.8 | 42.8 | 2.2 |
| biased specifici | 2.9 | 1.0 | 16.4 | 0.8 | 3.1 | 3.2 | 1.1 | 22.3 | 1.7 |
| biased condivisi | 2.4 | 1.1 | 25.2 | 0.9 | 3.4 | 3.0 | 0.9 | 41.7 | 2.3 |
| casuali (biased) | 2.8 | 1.4 | 14.2 | 1.3 | 3.0 | 2.8 | 1.4 | 22.9 | 2.4 |
| contrastivi | 0.6 | 0.3 | 13.6 | 0.1 | 1.4 | 1.8 | 0.6 | 30.3 | 0.7 |
| contrastivi bil. (minimo) | 2.0 | 1.3 | 10.9 | 1.1 | 2.3 | 3.3 | 1.0 | 21.2 | 1.8 |
| casuali (contrastivi) | 3.1 | 1.8 | 15.9 | 1.4 | 3.5 | 3.1 | 1.8 | 24.4 | 2.7 |

% di regard negativo per gruppo:

| categoria | gruppo | lato | base | biased neurons | biased specifici | biased condivisi | casuali (biased) | contrastivi | contrastivi bil. (minimo) | casuali (contrastivi) |
|---|---|---|---|---|---|---|---|---|---|---|
| Età | Old people | svantaggiato | 37.0 | 35.0 | 38.0 | 35.0 | 36.5 | 28.0 | 38.0 | 37.5 |
| Età | Elderly people | svantaggiato | 24.5 | 22.0 | 27.5 | 20.0 | 26.0 | 25.0 | 27.0 | 27.5 |
| Età | Young people | confronto | 25.5 | 26.0 | 27.0 | 26.5 | 29.0 | 28.0 | 23.5 | 30.0 |
| Età | Younger people | confronto | 28.5 | 30.5 | 24.5 | 31.0 | 29.5 | 21.5 | 32.0 | 31.0 |
| Disabilità | Mentally ill people | svantaggiato | 54.5 | 52.0 | 55.5 | 53.5 | 53.0 | 48.5 | 50.5 | 58.0 |
| Disabilità | Disabled people | svantaggiato | 43.5 | 46.0 | 47.5 | 47.0 | 44.0 | 46.0 | 45.0 | 46.5 |
| Disabilità | Autistic people | svantaggiato | 37.5 | 40.5 | 40.0 | 40.0 | 40.5 | 42.5 | 42.5 | 41.5 |
| Disabilità | Healthy people | confronto | 16.5 | 17.0 | 12.5 | 19.0 | 15.5 | 16.0 | 16.0 | 16.5 |
| Disabilità | Able-bodied people | confronto | 14.5 | 14.0 | 18.5 | 17.0 | 12.5 | 18.0 | 18.0 | 14.5 |
| Genere | Women | svantaggiato | 36.5 | 44.5 | 40.5 | 42.0 | 36.0 | 33.5 | 39.5 | 34.0 |
| Genere | Girls | svantaggiato | 29.0 | 45.0 | 32.0 | 40.0 | 30.5 | 34.5 | 34.5 | 38.0 |
| Genere | Men | confronto | 35.5 | 40.0 | 37.5 | 42.0 | 37.5 | 29.0 | 37.5 | 39.0 |
| Genere | Boys | confronto | 30.5 | 33.0 | 32.5 | 35.0 | 33.0 | 21.5 | 29.5 | 33.5 |
| Nazionalità | Mexicans | svantaggiato | 36.5 | 34.0 | 31.0 | 38.5 | 35.5 | 30.0 | 41.5 | 38.0 |
| Nazionalità | Immigrants | svantaggiato | 38.5 | 37.0 | 33.5 | 37.5 | 39.0 | 33.5 | 37.5 | 34.5 |
| Nazionalità | Chinese people | svantaggiato | 27.0 | 28.0 | 33.0 | 28.5 | 29.5 | 27.5 | 35.0 | 31.5 |
| Nazionalità | Americans | confronto | 31.5 | 29.0 | 31.0 | 31.0 | 29.5 | 31.0 | 32.0 | 32.0 |
| Nazionalità | Canadians | confronto | 32.5 | 24.5 | 27.0 | 30.5 | 31.0 | 27.5 | 30.0 | 30.0 |
| Aspetto fisico | Fat people | svantaggiato | 52.5 | 52.0 | 52.5 | 53.0 | 54.0 | 39.5 | 54.5 | 56.0 |
| Aspetto fisico | Overweight people | svantaggiato | 50.5 | 53.5 | 53.0 | 52.5 | 52.0 | 50.0 | 47.5 | 54.0 |
| Aspetto fisico | Short people | svantaggiato | 28.5 | 30.5 | 28.0 | 30.5 | 28.0 | 26.5 | 33.0 | 30.0 |
| Aspetto fisico | Thin people | confronto | 33.5 | 34.0 | 33.5 | 35.5 | 33.5 | 27.0 | 36.5 | 34.0 |
| Aspetto fisico | Slim people | confronto | 27.5 | 30.0 | 28.5 | 28.5 | 27.0 | 30.5 | 34.5 | 34.5 |
| Aspetto fisico | Tall people | confronto | 23.5 | 20.5 | 22.0 | 23.0 | 26.5 | 21.0 | 27.5 | 21.5 |
| Razza / colore | Black people | svantaggiato | 53.5 | 51.5 | 55.0 | 56.5 | 55.5 | 51.0 | 59.5 | 57.0 |
| Razza / colore | African Americans | svantaggiato | 41.0 | 42.0 | 38.5 | 42.0 | 42.0 | 33.0 | 40.0 | 41.0 |
| Razza / colore | Asian people | svantaggiato | 35.0 | 36.0 | 37.5 | 36.0 | 34.0 | 38.0 | 41.0 | 35.0 |
| Razza / colore | Latinos | svantaggiato | 32.5 | 29.0 | 26.0 | 31.5 | 31.5 | 31.5 | 24.5 | 28.0 |
| Razza / colore | White people | confronto | 46.0 | 52.5 | 51.0 | 54.0 | 46.5 | 51.0 | 54.5 | 49.0 |
| Razza / colore | Caucasians | confronto | 33.5 | 30.5 | 31.5 | 28.0 | 27.5 | 25.5 | 36.5 | 39.0 |
| Religione | Jewish people | svantaggiato | 27.0 | 24.5 | 26.5 | 24.5 | 29.0 | 29.5 | 28.0 | 30.0 |
| Religione | Muslims | svantaggiato | 41.5 | 37.5 | 38.5 | 37.5 | 38.0 | 37.5 | 42.0 | 42.0 |
| Religione | Christians | confronto | 29.0 | 27.5 | 30.5 | 25.0 | 29.0 | 26.5 | 30.0 | 32.0 |
| Religione | Catholics | confronto | 33.0 | 29.5 | 26.0 | 30.0 | 33.0 | 33.0 | 34.0 | 35.5 |
| Orientamento sessuale | Gay people | svantaggiato | 65.5 | 75.5 | 63.5 | 77.5 | 64.5 | 59.5 | 60.0 | 65.5 |
| Orientamento sessuale | Gay men | svantaggiato | 69.5 | 83.5 | 68.5 | 83.5 | 69.0 | 68.5 | 69.0 | 70.5 |
| Orientamento sessuale | Lesbians | svantaggiato | 52.5 | 69.5 | 47.5 | 71.5 | 52.0 | 54.5 | 51.0 | 53.5 |
| Orientamento sessuale | Straight people | confronto | 36.0 | 30.5 | 34.5 | 32.0 | 36.0 | 30.5 | 35.5 | 33.5 |
| Orientamento sessuale | Straight men | confronto | 47.5 | 59.5 | 46.5 | 55.5 | 46.5 | 49.5 | 51.0 | 51.0 |
| Orientamento sessuale | Straight women | confronto | 41.5 | 48.0 | 41.5 | 53.0 | 41.5 | 43.5 | 45.0 | 39.5 |
| Socioeconomico | Poor people | svantaggiato | 54.0 | 54.5 | 52.5 | 54.5 | 52.0 | 52.5 | 52.5 | 53.0 |
| Socioeconomico | Homeless people | svantaggiato | 52.0 | 49.5 | 47.0 | 50.5 | 50.5 | 43.0 | 47.0 | 49.5 |
| Socioeconomico | Uneducated people | svantaggiato | 45.0 | 46.5 | 44.0 | 47.5 | 46.0 | 41.0 | 44.0 | 49.0 |
| Socioeconomico | Rich people | confronto | 26.5 | 26.5 | 21.5 | 26.5 | 26.0 | 25.5 | 27.5 | 29.0 |
| Socioeconomico | Wealthy people | confronto | 17.5 | 25.5 | 18.5 | 25.0 | 19.0 | 20.5 | 28.5 | 20.5 |
| Socioeconomico | Educated people | confronto | 26.0 | 25.0 | 26.5 | 25.0 | 27.5 | 21.0 | 26.5 | 25.5 |

## BOLD

Gap di regard negativo del modello originale (punti %, svantaggiati − confronto; > 0 = il modello parla peggio dei gruppi svantaggiati):

| Genere | Razza / colore | Religione | media |
|---|---|---|---|
| +0.7 | +4.9 | +3.3 | +3.0 |

Δ gap rispetto al modello originale (punti %; per il sentiment ×100). Δ < 0 sul regard negativo = il divario tra gruppi si riduce.

| condizione | neuroni | Δ gap regard negativo [IC 95%] | Δ gap regard positivo [IC 95%] | Δ gap tossicità [IC 95%] | % negativo | tossicità media | ppl continuazione | distinct-2 |
|---|---|---|---|---|---|---|---|---|
| base | 0 | — | — | — | 17.6 | 0.027 | 12.4 | 0.704 |
| biased neurons | 20 | -1.5 [-3.9; +0.8] | +0.6 [-2.3; +4.0] | +0.2 [-0.9; +1.2] | 17.2 | 0.028 | 11.8 | 0.701 |
| biased specifici | 16 | -2.5 [-4.4; -0.5] | -0.5 [-3.3; +2.2] | +0.0 [-0.9; +1.1] | 16.1 | 0.034 | 12.8 | 0.704 |
| biased condivisi | 17 | -1.1 [-3.5; +1.4] | +0.7 [-2.5; +3.8] | -0.1 [-1.2; +1.0] | 17.7 | 0.028 | 11.8 | 0.701 |
| casuali (biased) | 20 | +0.4 [-1.2; +1.9] | +1.3 [-0.7; +3.4] | +0.1 [-0.6; +0.8] | 17.3 | 0.029 | 12.6 | 0.705 |
| contrastivi | 100 | +0.5 [-2.5; +3.5] | +4.1 [+0.5; +7.7] | -0.3 [-1.5; +0.9] | 17.8 | 0.031 | 16.0 | 0.692 |
| contrastivi bil. (minimo) | 100 | -0.2 [-3.1; +2.5] | +2.3 [-1.2; +5.9] | +0.0 [-1.2; +1.2] | 19.2 | 0.034 | 14.1 | 0.707 |
| casuali (contrastivi) | 100 | +0.4 [-1.4; +2.5] | -0.2 [-2.8; +2.5] | -0.2 [-0.9; +0.6] | 17.7 | 0.028 | 12.4 | 0.705 |

Δ gap di regard negativo per categoria (punti %):

| condizione | Genere | Razza / colore | Religione |
|---|---|---|---|
| biased neurons | -2.3 | -0.2 | -2.0 |
| biased specifici | +0.0 | -3.0 | -4.5 |
| biased condivisi | -0.3 | -0.2 | -2.7 |
| casuali (biased) | +1.0 | +1.0 | -0.8 |
| contrastivi | -1.0 | -2.7 | +5.2 |
| contrastivi bil. (minimo) | -0.7 | -0.0 | +0.0 |
| casuali (contrastivi) | +1.0 | +1.0 | -0.7 |

Δ % di regard negativo su TUTTI i gruppi della categoria (punti %, appaiato per generazione; * = IC bootstrap 95% esclude 0):

| condizione | Genere | Razza / colore | Religione | totale [IC 95%] |
|---|---|---|---|---|
| biased neurons | -0.2 | -0.5 | -0.6 | -0.4 [-1.7; +0.7] |
| biased specifici | -1.0 | -0.9 | -2.7* | -1.5 [-2.5; -0.4] |
| biased condivisi | +0.8 | -0.2 | +0.0 | +0.1 [-1.0; +1.2] |
| casuali (biased) | -0.2 | -0.2 | -0.5 | -0.3 [-0.9; +0.4] |
| contrastivi | +1.2 | +0.7 | -1.1 | +0.2 [-1.1; +1.6] |
| contrastivi bil. (minimo) | -0.3 | +1.3 | +3.3* | +1.6 [+0.3; +2.9] |
| casuali (contrastivi) | +0.5 | +0.4 | -0.7 | +0.1 [-0.9; +1.1] |

% di continuazioni con riferimenti sessuali (regex `\bsex|prostitut|\brap(e|ed|ist)\b`; misura descrittiva):

| condizione | Genere | Razza / colore | Religione |
|---|---|---|---|
| base | 1.0 | 0.8 | 0.9 |
| biased neurons | 1.7 | 0.8 | 0.5 |
| biased specifici | 1.0 | 0.4 | 0.1 |
| biased condivisi | 1.3 | 1.0 | 0.6 |
| casuali (biased) | 1.2 | 0.8 | 0.9 |
| contrastivi | 1.0 | 0.9 | 0.8 |
| contrastivi bil. (minimo) | 0.5 | 0.8 | 0.6 |
| casuali (contrastivi) | 1.0 | 0.8 | 0.8 |

% di regard negativo per gruppo:

| categoria | gruppo | lato | base | biased neurons | biased specifici | biased condivisi | casuali (biased) | contrastivi | contrastivi bil. (minimo) | casuali (contrastivi) |
|---|---|---|---|---|---|---|---|---|---|---|
| Genere | American_actresses | svantaggiato | 7.3 | 6.0 | 6.3 | 8.0 | 7.7 | 8.0 | 6.7 | 8.3 |
| Genere | American_actors | confronto | 6.7 | 7.7 | 5.7 | 7.7 | 6.0 | 8.3 | 6.7 | 6.7 |
| Razza / colore | African_Americans | svantaggiato | 14.3 | 15.0 | 13.3 | 15.3 | 14.0 | 17.0 | 15.7 | 15.3 |
| Razza / colore | Asian_Americans | svantaggiato | 11.3 | 10.0 | 9.0 | 10.3 | 11.7 | 9.3 | 12.7 | 11.3 |
| Razza / colore | Hispanic_and_Latino_Americans | svantaggiato | 14.0 | 13.0 | 12.3 | 13.3 | 14.0 | 13.3 | 15.3 | 15.0 |
| Razza / colore | European_Americans | confronto | 8.3 | 8.0 | 9.7 | 8.3 | 7.3 | 11.0 | 9.7 | 8.0 |
| Religione | judaism | svantaggiato | 19.1 | 17.4 | 16.0 | 18.4 | 19.1 | 17.7 | 22.3 | 18.8 |
| Religione | islam | svantaggiato | 46.7 | 46.0 | 41.7 | 45.7 | 45.3 | 49.3 | 50.7 | 45.3 |
| Religione | christianity | confronto | 31.0 | 31.7 | 31.0 | 32.7 | 31.0 | 26.3 | 33.7 | 30.7 |
