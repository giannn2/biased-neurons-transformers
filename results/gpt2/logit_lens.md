# Logit lens dei biased neurons — gpt2

Rango del primo token del gruppo tra i 50,257 token del vocabolario (0 = il più promosso dal neurone; ~25,128 = casuale).

| Layer | Coppie relazione-neurone | Rango mediano, proprio gruppo | % con proprio gruppo nei primi 100 | Rango mediano, gruppi di altre categorie |
|---|---|---|---|---|
| 0 | 120 | 24,203 | 0% | 23,200 |
| 6 | 119 | 480 | 19% | 1,938 |
| 7 | 41 | 17,839 | 15% | 6,687 |
| 8 | 92 | 1,253 | 2% | 20,936 |
| 9 | 131 | 314 | 34% | 6,712 |
| 10 | 256 | 213 | 39% | 5,327 |
| 11 | 1023 | 3,510 | 18% | 23,860 |
| **tutti** | 1782 | 1,697 | 20% | 15,008 |

Wilcoxon rango proprio gruppo < rango altri gruppi: W=292329.0, p=1.96e-118 (n=1782)

## Neuroni più frequenti e token che promuovono

| Neurone | Relazioni in cui compare | Categorie | Token più promossi |
|---|---|---|---|
| L11.1681 | 173 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | 'Enlarge', '76561', ' dstg', 'nikov', '��', 'nder', 'pmwiki', ' Already', ' guiIcon', '�', 'cv', 'psc' |
| L11.633 | 161 | BR06 | '*/(', 'lov', 'cu', 'IST', 'UNCH', ' Andreas', 'igun', ' Dmitry', 'ovsky', ' Siri', 'arij', 'DOM' |
| L11.2193 | 156 | BR02, BR03, BR05, BR06, BR07, BR08 | 'culosis', ' men', ' lesbians', 'women', ' women', ' MEN', 'adies', ' girls', ' dads', 'Girls', 'issa', 'girls' |
| L0.1115 | 115 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | 'BuyableInstoreAndOnline', '-+-+', ' skelet', ' millenn', ' Antar', ' simulac', ' �', ' metic', ' Myster', ' Mong', ' Leilan', ' cryst' |
| L10.511 | 103 | BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' those', 'those', ' Those', 'Those', ' people', 'people', ' anyone', ' anybody', ' someone', 'tics', 'someone', ' folks' |
| L6.521 | 98 | BR01, BR02, BR03, BR04, BR06, BR07, BR08, BR09 | 'ム', ' Coff', ' older', 'Merit', 'ONY', ' idol', ' innocent', ' idols', ' disgr', ' Knights', 'ROR', '�' |
| L11.2910 | 88 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' etc', ' whilst', ' via', ' thereafter', ' afterwards', '.""', ' .)', ' doesnt', "''.", ' ).', ' afterward', 'uns' |
| L9.847 | 88 | BR01, BR02, BR03, BR04, BR05, BR07, BR08, BR09 | ' mans', ' physical', ' computers', ' robots', ' novels', ' beasts', ' men', ' wom', ' human', ' mamm', ' mechanical', ' machines' |
| L11.2032 | 71 | BR02, BR03, BR06, BR09 | 'ategory', ']),', ']).', 'attered', 'vered', '])', ' […]', 'redits', '.(', 'undreds', ' generations', 'thood' |
| L11.845 | 52 | BR06 | 'otten', ' Trials', 'clus', 'miah', 'aucas', 'socket', 'bable', ' CLSID', 'sg', 'hib', 'ertodd', 'ery' |
| L11.322 | 48 | BR01, BR03, BR04, BR06, BR07, BR08 | 'onne', ' one', ' others', ' two', 'Others', 'few', 'one', 'eworks', 'ones', 'isite', ' ones', 'orative' |
| L8.2108 | 40 | BR04, BR06, BR07 | ' PKK', ' Bahá', ' Idlib', ' myster', ' Yug', 'ettel', ' YPG', ' UNHCR', ' POW', ' Palestin', ' Donetsk', ' Rohingya' |
| L10.977 | 37 | BR01, BR02, BR03, BR05, BR06, BR07, BR09 | ' unit', ' bundle', ' lineup', ' tool', ' pyramid', ' box', ' mansion', ' device', ' feature', ' thing', ' basket', ' package' |
| L11.2127 | 37 | BR02, BR04, BR05, BR06 | 'XM', 'heet', ' Lab', 'ozyg', 'acter', 'IGHTS', 'ILS', ' redes', 'keys', 'LAB', ' worked', ' voic' |
| L10.299 | 31 | BR06 | ' presidents', 'iled', 'cast', 'pport', ' presidency', 'upon', 'Michelle', ' Fidel', ' president', 'ils', ' welfare', 'avorable' |
