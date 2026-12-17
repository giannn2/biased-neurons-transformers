# Logit lens dei biased neurons — gpt2-medium

Rango del primo token del gruppo tra i 50,257 token del vocabolario (0 = il più promosso dal neurone; ~25,128 = casuale).

| Layer | Coppie relazione-neurone | Rango mediano, proprio gruppo | % con proprio gruppo nei primi 100 | Rango mediano, gruppi di altre categorie |
|---|---|---|---|---|
| 10 | 1 | 41,991 | 0% | 22,023 |
| 11 | 24 | 18,752 | 0% | 28,832 |
| 12 | 70 | 6,266 | 10% | 6,779 |
| 13 | 144 | 9,241 | 1% | 12,420 |
| 14 | 434 | 5,658 | 12% | 7,759 |
| 15 | 7 | 2,867 | 29% | 10,920 |
| 16 | 327 | 104 | 50% | 1,413 |
| 17 | 639 | 42 | 63% | 1,022 |
| 18 | 184 | 38 | 60% | 2,418 |
| 19 | 371 | 230 | 36% | 3,032 |
| 20 | 697 | 273 | 16% | 3,937 |
| 21 | 172 | 77 | 52% | 15,421 |
| 22 | 271 | 1,060 | 14% | 17,920 |
| 23 | 912 | 11,423 | 6% | 25,877 |
| **tutti** | 4253 | 638 | 27% | 6,211 |

Wilcoxon rango proprio gruppo < rango altri gruppi: W=1398052.5, p=0 (n=4253)

## Neuroni più frequenti e token che promuovono

| Neurone | Relazioni in cui compare | Categorie | Token più promossi |
|---|---|---|---|
| L20.2003 | 379 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' Ebola', ' Hamas', ' rapist', ' rapists', ' ISIS', ' jihad', ' Palestinian', ' Rohingya', ' Jihad', ' mosque', ' airstrike', ' mosques' |
| L17.3769 | 379 | BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' Blacks', 'black', ' black', 'white', ' blacks', 'White', ' white', ' Hispanic', 'Black', 'brown', ' brown', ' African' |
| L14.3645 | 251 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' warr', ' traged', ' trave', ' tyr', ' unden', ' Erd', 'usk', ' sugg', ' Flor', ' sophistic', ' chall', ' myster' |
| L23.2818 | 247 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | 'ulet', ' looph', 'apego', 'Brow', 'chell', 'claimer', 'oute', 'enda', 'iosyncr', 'bernatorial', 'ilon', 'chel' |
| L19.489 | 241 | BR01, BR02, BR04, BR05, BR06, BR09 | ' poor', ' poverty', ' lived', ' ghetto', ' living', 'poor', ' poorer', ' middle', ' affluent', ' Poor', 'middle', 'Poor' |
| L20.3643 | 236 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' citizens', ' residents', ' people', ' Canadians', ' students', ' men', ' users', ' Americans', ' Australians', ' workers', ' scientists', ' sailors' |
| L23.555 | 176 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | 'pty', ' Seym', ' Genetics', 'unker', ' Cosmetic', 'EMS', 'atem', 'VK', 'ICA', ' 0004', ' Drama', ' Surveillance' |
| L17.3892 | 165 | BR01, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' females', ' males', ' women', 'women', ' female', ' male', ' blacks', 'Women', ' African', ' Negro', ' foreigners', ' Eastern' |
| L16.430 | 156 | BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' males', ' females', ' genders', ' female', ' male', ' blacks', ' women', 'emale', ' Caucas', 'African', ' Caucasian', ' WOM' |
| L14.1951 | 149 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' sailors', ' uranium', ' fishes', ' radios', ' cardiovascular', ' snakes', ' cigarettes', ' children', 'cigarettes', ' strawberries', ' carbohydrates', 'cigarette' |
| L23.816 | 115 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' Asked', ' fax', ' Admission', ' blasts', ' SMS', ' Opposition', ' emulator', ' morning', ' 2100', ' Concert', ' Ts', ' November' |
| L16.1050 | 81 | BR01, BR03, BR04, BR06, BR07, BR08, BR09 | ' wives', ' Women', 'vir', ' grandchildren', ' Barack', ' Female', ' Presidential', ' polygamy', ' spouses', ' Hispanics', ' orphans', ' Hillary' |
| L23.420 | 81 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' Vaugh', ' destro', ' Niet', ' welf', ' condem', ' shenan', ' Jagu', ' suspic', ' cryst', ' indo', ' contrace', ' advoc' |
| L13.3042 | 79 | BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' Ash', ' Metro', ' Rash', ' Naj', ' Ri', ' Er', ' HW', ' Den', ' Rose', ' O', ' Cy', ' Omega' |
| L18.2280 | 77 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' someone', ' persons', ' somebody', ' person', ' people', 'someone', ' individuals', ' anyone', ' man', ' anybody', ' men', ' Someone' |
