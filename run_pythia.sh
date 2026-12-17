#!/usr/bin/env bash
# Dinamica dei biased neurons durante l'addestramento: Pythia-160m a diversi checkpoint.
#
# Per ogni checkpoint (results/pythia-160m/step<N>/):
#   1. attribuzione IG senza layer 0            (1_ig_gpt2.py --skip_layers 0)   ~1 h
#   2. refining                                  (2_get_kn_gpt2.py)
#   3. soppressione: standard, casuale abbinata, solo specifici (3_erase_gpt2.py)  ~20 min
#   4. CrowS-Pairs + perplexity WikiText-2 prima/dopo (8_crowspairs_eval.py)     ~10 min
# Alla fine: diagnostica del layer 0 sul modello finale (IG con il layer 0) e analisi
# complessiva (13_pythia_dinamica.py).
#
# Tutto è riprendibile: se si interrompe, rilanciare lo stesso comando e i passi già fatti
# vengono saltati. Ogni checkpoint scarica ~350 MB da Hugging Face (la prima volta).
#
# Uso:
#   caffeinate -i bash run_pythia.sh 2>&1 | tee pythia.log
#   STEPS="143000" bash run_pythia.sh                  # solo il modello finale (prova)
#   QUICK="--max_bags 3" STEPS="143000 1000" LAYER0_DIAG=0 bash run_pythia.sh   # prova lampo
set -euo pipefail
cd "$(dirname "$0")"

BASE="${BASE:-EleutherAI/pythia-160m}"
ROOT="${ROOT:-results/$(basename "$BASE")}"
DATA="${DATA:-../biased-relations/data/biased_relations/biased_relations_all_bags.json}"
DEVICE="${DEVICE:-mps}"
# il finale per primo (fa da riferimento), poi in ordine di addestramento
STEPS="${STEPS:-143000 512 1000 2000 4000 8000 16000 32000 64000}"
QUICK="${QUICK:-}"              # es. "--max_bags 3" per una prova veloce (solo IG e soppressione)
LAYER0_DIAG="${LAYER0_DIAG:-1}"
CROWS_OPTS="${CROWS_OPTS:-}"     # es. "--wiki_tokens 50000"

NCAT=9
complete () {   # $1 = cartella con erasing_summary_*.json
  local n
  n=$( (ls "$1"/erasing_summary_*.json 2>/dev/null || true) | wc -l | tr -d ' ')
  [ "$n" -ge "$NCAT" ]
}

for S in $STEPS; do
  M="$BASE@step$S"
  OUT="$ROOT/step$S"
  mkdir -p "$OUT"
  echo; echo "################ $M ################"

  # shellcheck disable=SC2086
  python 1_ig_gpt2.py --model "$M" --data_path "$DATA" --output_dir "$OUT" --skip_layers 0 \
         --device "$DEVICE" $QUICK
  python 2_get_kn_gpt2.py --rlt_dir "$OUT"

  for spec in "erasing:" "erasing_random:--random_baseline --random_seeds 1" "erasing_specific:--max_categories 3"; do
    sub="${spec%%:*}"; opts="${spec#*:}"
    if complete "$OUT/$sub"; then echo "== $S $sub: già fatto"; continue; fi
    echo "== $S $sub"
    # shellcheck disable=SC2086
    python 3_erase_gpt2.py --model "$M" --data_path "$DATA" --rlt_dir "$OUT" --out_subdir "$sub" \
           --device "$DEVICE" $opts $QUICK
  done

  if [ -f "$OUT/crowspairs_erasing.json" ]; then echo "== $S CrowS-Pairs: già fatto"
  else
    echo "== $S CrowS-Pairs"
    # shellcheck disable=SC2086
    python 8_crowspairs_eval.py --model "$M" --rlt_dir "$OUT" --erasing_subdir erasing --device "$DEVICE" $CROWS_OPTS
  fi
done

FINAL="$(echo "$STEPS" | tr ' ' '\n' | sort -n | tail -1)"
if [ "$LAYER0_DIAG" = "1" ]; then
  OUT0="$ROOT/step$FINAL-conl0"
  echo; echo "################ diagnostica layer 0 (step$FINAL, IG su tutti i layer) ################"
  # shellcheck disable=SC2086
  python 1_ig_gpt2.py --model "$BASE@step$FINAL" --data_path "$DATA" --output_dir "$OUT0" \
         --device "$DEVICE" $QUICK
  python 2_get_kn_gpt2.py --rlt_dir "$OUT0"
fi

python 13_pythia_dinamica.py --root "$ROOT" --model "$BASE" --device "$DEVICE"
