# Diagnostica layer — results/bert-base-cased/template_group

- Prompt analizzati: 2,700
- Prompt con il massimo dell'attribuzione nei layer [0]: 128 (5%)
- Prompt con almeno un neurone salvato in altri layer: 2,700 (100%)
- Quando il massimo è nei layer esclusi, è in mediana 1.5 volte il massimo degli altri layer (90° percentile: 2.6)

## Refining senza i layer esclusi

- Neuroni per relazione: 8.55 (relazioni con almeno un neurone: 270/270)
- Neuroni per layer: `{1: 6, 2: 38, 3: 156, 4: 81, 5: 40, 6: 33, 7: 80, 8: 153, 9: 270, 10: 487, 11: 965}`
- Salvati in `results/bert-base-cased/template_group/kn_nol0`
