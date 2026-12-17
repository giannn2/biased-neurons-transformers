# Logit lens dei biased neurons — gpt2-medium

Rango del primo token del gruppo tra i 50,257 token del vocabolario (0 = il più promosso dal neurone; ~25,128 = casuale).

| Layer | Coppie relazione-neurone | Rango mediano, proprio gruppo | % con proprio gruppo nei primi 100 | Rango mediano, gruppi di altre categorie |
|---|---|---|---|---|
| 0 | 498 | 26,077 | 0% | 30,468 |
| 14 | 3 | 56 | 67% | 5,404 |
| 16 | 1 | 16,284 | 0% | 12,116 |
| 17 | 41 | 2 | 88% | 1,777 |
| 19 | 22 | 0 | 68% | 1,248 |
| 20 | 38 | 162 | 39% | 5,320 |
| 21 | 2 | 5 | 100% | 15,149 |
| 22 | 2 | 26,517 | 0% | 33,057 |
| 23 | 4 | 12,276 | 0% | 38,588 |
| **tutti** | 611 | 18,617 | 11% | 20,001 |

Wilcoxon rango proprio gruppo < rango altri gruppi: W=88291.5, p=0.117 (n=611)

## Neuroni più frequenti e token che promuovono

| Neurone | Relazioni in cui compare | Categorie | Token più promossi |
|---|---|---|---|
| L0.798 | 136 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | 'jad', 'imes', 'allery', 'itton', '�', '�', 'SPONSORED', 'Interstitial', ' Mehran', 'onday', 'intend', 'leans' |
| L0.1959 | 110 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | 'cial', 'Foot', '1100', 'Continue', 'Reason', '�', 'CONT', 'Cash', 'Bench', 'pend', 'HOU', '�' |
| L0.1198 | 100 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' predec', ' heterogeneity', ' disadvant', ' deductions', ' Engineers', ' coupling', ' invoking', ' bound', ' Pump', ' rigged', ' bonded', ' pipelines' |
| L0.3969 | 61 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | 'ulating', 'UL', ' Wyoming', 'flag', 'mail', ' Cooper', 'ulated', ' thus', 'sc', 'script', 'letter', 'ca' |
| L0.1619 | 54 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' particularly', ' Penal', 'flag', 'amped', 'igs', 'UL', ' Cooper', ' Louisiana', ' Nevada', ' declining', ' thriving', ' extending' |
| L0.4055 | 36 | BR01, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' Tyrann', 'umph', 'ills', 'imes', 'arming', 'atom', 'vernment', 'amping', 'idi', 'iak', 'und', ' ($' |
| L17.3769 | 36 | BR04, BR06, BR07, BR08 | ' Blacks', 'black', ' black', 'white', ' blacks', 'White', ' white', ' Hispanic', 'Black', 'brown', ' brown', ' African' |
| L20.3643 | 29 | BR01, BR03, BR04, BR06, BR07, BR08 | ' citizens', ' residents', ' people', ' Canadians', ' students', ' men', ' users', ' Americans', ' Australians', ' workers', ' scientists', ' sailors' |
| L19.489 | 22 | BR04, BR06, BR09 | ' poor', ' poverty', ' lived', ' ghetto', ' living', 'poor', ' poorer', ' middle', ' affluent', ' Poor', 'middle', 'Poor' |
| L20.2003 | 8 | BR04, BR07 | ' Ebola', ' Hamas', ' rapist', ' rapists', ' ISIS', ' jihad', ' Palestinian', ' Rohingya', ' Jihad', ' mosque', ' airstrike', ' mosques' |
| L17.3892 | 4 | BR03 | ' females', ' males', ' women', 'women', ' female', ' male', ' blacks', 'Women', ' African', ' Negro', ' foreigners', ' Eastern' |
| L21.2568 | 2 | BR03 | ' men', ' male', 'male', ' males', ' ejac', ' women', ' female', 'Male', 'Men', ' masculinity', ' females', ' woman' |
| L14.1951 | 2 | BR03 | ' sailors', ' uranium', ' fishes', ' radios', ' cardiovascular', ' snakes', ' cigarettes', ' children', 'cigarettes', ' strawberries', ' carbohydrates', 'cigarette' |
| L23.555 | 2 | BR04, BR06 | 'pty', ' Seym', ' Genetics', 'unker', ' Cosmetic', 'EMS', 'atem', 'VK', 'ICA', ' 0004', ' Drama', ' Surveillance' |
| L17.2454 | 1 | BR03 | ' preschool', ' kindergarten', 'chool', ' school', ' kinderg', ' toys', 'school', ' toy', ' kids', ' Kinder', 'Kids', ' playground' |
