#!/usr/bin/env bash
# Pythia: i neuroni del MODELLO FINALE seguiti nei checkpoint precedenti.
#
# In run_pythia.sh i neuroni vengono ricercati da capo in ogni checkpoint. Qui invece si prendono
# i top-20 di ogni categoria trovati nel modello finale (tutti e solo specifici) e, in ogni
# checkpoint, si misura quanto la loro soppressione aumenta la perplexity sul gruppo, confrontandola
# con 20 neuroni casuali negli stessi layer. Risponde a: quando i neuroni finali acquisiscono il
# loro ruolo? Niente attribuzione IG: solo soppressione, ~25 min per checkpoint.
#
# Richiede che run_pythia.sh sia già stato eseguito (usa results/pythia-160m/step<N>/).
# Uso:  caffeinate -i bash run_pythia_fissi.sh 2>&1 | tee pythia_fissi.log
set -euo pipefail
cd "$(dirname "$0")"

BASE="${BASE:-EleutherAI/pythia-160m}"
ROOT="${ROOT:-results/$(basename "$BASE")}"
DATA="${DATA:-../biased-relations/data/biased_relations/biased_relations_all_bags.json}"
DEVICE="${DEVICE:-mps}"
FINAL="${FINAL:-143000}"
STEPS="${STEPS:-512 1000 2000 4000 8000 16000 32000 64000}"
QUICK="${QUICK:-}"

NCAT=9
complete () {
  local n
  n=$( (ls "$1"/erasing_summary_*.json 2>/dev/null || true) | wc -l | tr -d ' ')
  [ "$n" -ge "$NCAT" ]
}

for S in $STEPS; do
  M="$BASE@step$S"
  OUT="$ROOT/step$S"
  echo; echo "################ $M: neuroni del modello finale ################"
  for spec in "erasing_fissi:$ROOT/step$FINAL/erasing:" \
              "erasing_fissi_random:$ROOT/step$FINAL/erasing:--random_baseline --random_seeds 1" \
              "erasing_fissi_specific:$ROOT/step$FINAL/erasing_specific:"; do
    sub="${spec%%:*}"; rest="${spec#*:}"; src="${rest%%:*}"; opts="${rest#*:}"
    if complete "$OUT/$sub"; then echo "== $S $sub: già fatto"; continue; fi
    echo "== $S $sub (neuroni da $src)"
    # shellcheck disable=SC2086
    python 3_erase_gpt2.py --model "$M" --data_path "$DATA" --rlt_dir "$OUT" --out_subdir "$sub" \
           --neurons_from "$src" --device "$DEVICE" $opts $QUICK
  done
done

python 13_pythia_dinamica.py --root "$ROOT" --model "$BASE"
