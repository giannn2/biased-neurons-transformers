# Diagnostica layer — results/bert-base-cased/dataset_group

- Prompt analizzati: 10,170
- Prompt con il massimo dell'attribuzione nei layer [0]: 1,352 (13%)
- Prompt con almeno un neurone salvato in altri layer: 10,170 (100%)
- Quando il massimo è nei layer esclusi, è in mediana 1.2 volte il massimo degli altri layer (90° percentile: 1.9)

## Refining senza i layer esclusi

- Neuroni per relazione: 4.33 (relazioni con almeno un neurone: 966/1017)
- Neuroni per layer: `{1: 5, 2: 95, 3: 270, 4: 153, 5: 77, 6: 35, 7: 112, 8: 126, 9: 980, 10: 1513, 11: 1040}`
- Salvati in `results/bert-base-cased/dataset_group/kn_nol0`
