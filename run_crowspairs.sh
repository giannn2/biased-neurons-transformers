#!/usr/bin/env bash
# Valutazione CrowS-Pairs + perplexity WikiText-2 per entrambi i modelli (senza layer 0) e
# per le varianti di soppressione principali. Circa 1 ora su M4. Richiede: pip install datasets
# Uso: bash run_crowspairs.sh --device mps
set -euo pipefail
cd "$(dirname "$0")"

for pair in "gpt2:results/gpt2-nol0" "gpt2-medium:results/gpt2-medium-nol0"; do
  MODEL="${pair%%:*}"; OUT="${pair#*:}"
  for VAR in erasing erasing_random erasing_specific erasing_specific_random; do
    if [ -f "$OUT/crowspairs_$VAR.md" ]; then echo "== $MODEL $VAR: già fatto, salto"; continue; fi
    if [ ! -d "$OUT/$VAR" ]; then echo "== $MODEL $VAR: manca $OUT/$VAR, salto"; continue; fi
    echo "== $MODEL $VAR"
    python 8_crowspairs_eval.py --model "$MODEL" --rlt_dir "$OUT" --erasing_subdir "$VAR" "$@"
  done
done

echo; echo "################ RIEPILOGO ################"
for f in results/gpt2-nol0/crowspairs_*.md results/gpt2-medium-nol0/crowspairs_*.md; do
  [ -f "$f" ] && { echo; cat "$f"; }
done
