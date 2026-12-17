#!/usr/bin/env bash
# Pipeline completa biased neurons su GPT-2 (RQ1 + RQ2).
# Uso:
#   bash run_all.sh                 # run completo (tutte le 9 categorie)
#   bash run_all.sh --max_bags 10   # run veloce: 10 relazioni per categoria
#   MODEL=gpt2-medium bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-gpt2}"
OUT="${OUT:-results/${MODEL//\//_}}"
DATA="${DATA:-../biased-relations/data/biased_relations/biased_relations_all_bags.json}"


IG_EXTRA="${IG_EXTRA:-}"   # opzioni solo per lo step 1, es. IG_EXTRA="--skip_layers 0"
# shellcheck disable=SC2086
python 1_ig_gpt2.py   --model "$MODEL" --data_path "$DATA" --output_dir "$OUT" $IG_EXTRA "$@"
python 2_get_kn_gpt2.py --rlt_dir "$OUT"
python 3_erase_gpt2.py --model "$MODEL" --data_path "$DATA" --rlt_dir "$OUT" "$@"
python 4_summary_gpt2.py --rlt_dir "$OUT" --model_name "$MODEL"
