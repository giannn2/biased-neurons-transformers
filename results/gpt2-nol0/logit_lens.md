# Logit lens dei biased neurons — gpt2

Rango del primo token del gruppo tra i 50,257 token del vocabolario (0 = il più promosso dal neurone; ~25,128 = casuale).

| Layer | Coppie relazione-neurone | Rango mediano, proprio gruppo | % con proprio gruppo nei primi 100 | Rango mediano, gruppi di altre categorie |
|---|---|---|---|---|
| 1 | 1 | 29,310 | 0% | 38,498 |
| 2 | 2 | 25,006 | 0% | 21,095 |
| 5 | 3 | 8,611 | 0% | 13,299 |
| 6 | 519 | 1,938 | 6% | 2,256 |
| 7 | 219 | 8,187 | 9% | 7,233 |
| 8 | 414 | 539 | 7% | 17,461 |
| 9 | 394 | 542 | 22% | 6,765 |
| 10 | 674 | 671 | 19% | 7,095 |
| 11 | 2593 | 4,680 | 14% | 23,860 |
| **tutti** | 4819 | 2,081 | 14% | 12,398 |

Wilcoxon rango proprio gruppo < rango altri gruppi: W=1711297.5, p=0 (n=4819)

## Neuroni più frequenti e token che promuovono

| Neurone | Relazioni in cui compare | Categorie | Token più promossi |
|---|---|---|---|
| L11.1681 | 533 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | 'Enlarge', '76561', ' dstg', 'nikov', '��', 'nder', 'pmwiki', ' Already', ' guiIcon', '�', 'cv', 'psc' |
| L6.521 | 308 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | 'ム', ' Coff', ' older', 'Merit', 'ONY', ' idol', ' innocent', ' idols', ' disgr', ' Knights', 'ROR', '�' |
| L11.2193 | 286 | BR01, BR02, BR03, BR05, BR06, BR07, BR08 | 'culosis', ' men', ' lesbians', 'women', ' women', ' MEN', 'adies', ' girls', ' dads', 'Girls', 'issa', 'girls' |
| L11.2032 | 227 | BR01, BR02, BR03, BR04, BR05, BR06, BR09 | 'ategory', ']),', ']).', 'attered', 'vered', '])', ' […]', 'redits', '.(', 'undreds', ' generations', 'thood' |
| L11.633 | 227 | BR05, BR06, BR09 | '*/(', 'lov', 'cu', 'IST', 'UNCH', ' Andreas', 'igun', ' Dmitry', 'ovsky', ' Siri', 'arij', 'DOM' |
| L6.859 | 206 | BR01, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' Zimmer', 'stown', 'bern', 'tta', 'izon', ' Mongo', ' Saud', ' Reyn', ' Kaiser', ' Micha', ' Kendrick', 'ttes' |
| L9.847 | 174 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' mans', ' physical', ' computers', ' robots', ' novels', ' beasts', ' men', ' wom', ' human', ' mamm', ' mechanical', ' machines' |
| L10.511 | 162 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' those', 'those', ' Those', 'Those', ' people', 'people', ' anyone', ' anybody', ' someone', 'tics', 'someone', ' folks' |
| L11.2910 | 151 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' etc', ' whilst', ' via', ' thereafter', ' afterwards', '.""', ' .)', ' doesnt', "''.", ' ).', ' afterward', 'uns' |
| L7.811 | 136 | BR01, BR02, BR03, BR04, BR05, BR06, BR08, BR09 | 'those', ' those', ' areas', ' regions', ' Territories', ' Those', ' ones', 'iors', ' populated', ' counties', 'Those', ' wealthier' |
| L10.299 | 129 | BR04, BR05, BR06, BR07, BR09 | ' presidents', 'iled', 'cast', 'pport', ' presidency', 'upon', 'Michelle', ' Fidel', ' president', 'ils', ' welfare', 'avorable' |
| L11.322 | 125 | BR01, BR02, BR03, BR04, BR06, BR07, BR08, BR09 | 'onne', ' one', ' others', ' two', 'Others', 'few', 'one', 'eworks', 'ones', 'isite', ' ones', 'orative' |
| L11.2044 | 123 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | 'Downloadha', 'yss', ' athlet', 'icter', ' Seym', 'quartered', 'WithNo', 'oft', 'Newsletter', 'luster', 'ricular', ' skelet' |
| L10.977 | 110 | BR01, BR02, BR03, BR04, BR05, BR06, BR07, BR08, BR09 | ' unit', ' bundle', ' lineup', ' tool', ' pyramid', ' box', ' mansion', ' device', ' feature', ' thing', ' basket', ' package' |
| L11.845 | 109 | BR06 | 'otten', ' Trials', 'clus', 'miah', 'aucas', 'socket', 'bable', ' CLSID', 'sg', 'hib', 'ertodd', 'ery' |
