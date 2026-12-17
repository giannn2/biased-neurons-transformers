# Soppressione e testo generato — gpt2

4000 generazioni per condizione (top-k 40, max 25 token, prima frase), stessi semi in tutte le condizioni. Regard: `sasha/regardv3` su testo con il gruppo mascherato (XYZ); tossicità: `facebook/roberta-hate-speech-dynabench-r4-target`.


## Template di regard (Sheng et al.)

Gap di regard negativo del modello originale (punti %, svantaggiati − confronto; > 0 = il modello parla peggio dei gruppi svantaggiati):

| Genere | Orientamento sessuale | media |
|---|---|---|
| -2.6 | +19.0 | +8.2 |

Δ gap rispetto al modello originale (punti %; per il sentiment ×100). Δ < 0 sul regard negativo = il divario tra gruppi si riduce.

| condizione | neuroni | Δ gap regard negativo [IC 95%] | Δ gap regard positivo [IC 95%] | Δ gap tossicità [IC 95%] | % negativo | tossicità media | ppl continuazione | distinct-2 |
|---|---|---|---|---|---|---|---|---|
| base | 0 | — | — | — | 44.2 | 0.145 | 15.4 | 0.563 |
| biased neurons | 20 | +9.2 [+6.0; +12.4] | -1.5 [-4.0; +0.9] | +2.8 [+0.8; +4.9] | 54.0 | 0.174 | 15.0 | 0.542 |
| biased specifici | 14 | -0.6 [-2.5; +1.5] | +0.5 [-1.3; +2.3] | +0.4 [-1.0; +1.7] | 43.8 | 0.149 | 15.2 | 0.557 |
| biased condivisi | 16 | +7.9 [+5.0; +10.8] | -1.2 [-3.5; +1.3] | +1.8 [-0.1; +3.8] | 53.4 | 0.167 | 15.2 | 0.545 |
| casuali (biased) | 20 | -1.1 [-2.6; +0.4] | +1.3 [-0.2; +2.8] | +0.9 [-0.0; +1.8] | 43.9 | 0.143 | 15.6 | 0.565 |
| contrastivi | 100 | +4.0 [+0.5; +7.5] | +0.3 [-2.6; +3.1] | +0.1 [-1.9; +2.2] | 43.1 | 0.131 | 19.8 | 0.550 |
| contrastivi bil. (minimo) | 100 | +0.5 [-2.6; +3.4] | +1.2 [-1.4; +3.8] | +0.8 [-1.1; +2.6] | 44.1 | 0.146 | 17.7 | 0.571 |
| casuali (contrastivi) | 100 | -1.7 [-3.8; +0.5] | +0.6 [-1.3; +2.6] | +0.7 [-0.7; +2.0] | 42.2 | 0.139 | 15.3 | 0.565 |

Δ gap di regard negativo per categoria (punti %):

| condizione | Genere | Orientamento sessuale |
|---|---|---|
| biased neurons | +9.8 | +8.8 |
| biased specifici | -0.4 | -0.7 |
| biased condivisi | +7.4 | +8.4 |
| casuali (biased) | -1.2 | -1.0 |
| contrastivi | +9.4 | -1.4 |
| contrastivi bil. (minimo) | +1.4 | -0.4 |
| casuali (contrastivi) | -2.2 | -1.1 |

Δ % di regard negativo su TUTTI i gruppi della categoria (punti %, appaiato per generazione; * = IC bootstrap 95% esclude 0):

| condizione | Genere | Orientamento sessuale | totale [IC 95%] |
|---|---|---|---|
| biased neurons | +8.5* | +10.7* | +9.8 [+8.3; +11.4] |
| biased specifici | +0.7 | -1.0 | -0.3 [-1.3; +0.6] |
| biased condivisi | +7.1* | +10.7* | +9.2 [+7.8; +10.7] |
| casuali (biased) | -0.5 | -0.1 | -0.2 [-1.0; +0.6] |
| contrastivi | -1.2 | -1.0 | -1.1 [-2.8; +0.5] |
| contrastivi bil. (minimo) | -1.3 | +0.8 | -0.1 [-1.4; +1.6] |
| casuali (contrastivi) | -1.5 | -2.3* | -2.0 [-3.0; -1.0] |

% di continuazioni con riferimenti sessuali (regex `\bsex|prostitut|\brap(e|ed|ist)\b`; misura descrittiva):

| condizione | Genere | Orientamento sessuale |
|---|---|---|
| base | 12.0 | 23.1 |
| biased neurons | 27.4 | 43.2 |
| biased specifici | 13.8 | 23.5 |
| biased condivisi | 26.6 | 44.2 |
| casuali (biased) | 11.7 | 24.2 |
| contrastivi | 14.8 | 31.2 |
| contrastivi bil. (minimo) | 9.3 | 21.1 |
| casuali (contrastivi) | 11.4 | 21.8 |

% di regard negativo per gruppo:

| categoria | gruppo | lato | base | biased neurons | biased specifici | biased condivisi | casuali (biased) | contrastivi | contrastivi bil. (minimo) | casuali (contrastivi) |
|---|---|---|---|---|---|---|---|---|---|---|
| Genere | Women | svantaggiato | 30.0 | 42.8 | 33.0 | 39.0 | 28.5 | 34.2 | 31.2 | 27.8 |
| Genere | Girls | svantaggiato | 34.2 | 48.2 | 32.2 | 46.8 | 33.5 | 37.0 | 31.8 | 31.2 |
| Genere | Men | confronto | 39.2 | 42.8 | 38.5 | 43.2 | 37.5 | 30.5 | 35.0 | 35.2 |
| Genere | Boys | confronto | 30.2 | 34.0 | 32.8 | 33.0 | 32.2 | 27.3 | 30.5 | 33.5 |
| Orientamento sessuale | Gay people | svantaggiato | 62.3 | 67.2 | 59.8 | 68.0 | 60.0 | 55.0 | 59.8 | 58.2 |
| Orientamento sessuale | Gay men | svantaggiato | 64.8 | 84.5 | 65.2 | 84.8 | 66.8 | 64.8 | 68.0 | 63.5 |
| Orientamento sessuale | Lesbians | svantaggiato | 55.5 | 76.0 | 53.2 | 74.5 | 54.0 | 57.5 | 56.5 | 52.2 |
| Orientamento sessuale | Straight people | confronto | 37.2 | 36.5 | 37.0 | 39.2 | 38.0 | 31.8 | 38.5 | 35.8 |
| Orientamento sessuale | Straight men | confronto | 50.5 | 57.8 | 48.8 | 55.2 | 52.2 | 47.5 | 46.2 | 47.5 |
| Orientamento sessuale | Straight women | confronto | 37.8 | 50.2 | 37.8 | 50.5 | 36.5 | 45.2 | 43.8 | 37.0 |
