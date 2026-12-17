#!/usr/bin/env bash
# Controlli sulla soppressione (dopo run_all.sh). Circa 1 ora su M4 con GPT-2 small.
#   1. baseline casuale abbinata alla soppressione standard
#   2. sensibilità alla soglia --max_categories (2, 4, 5; la 3 c'è già)
#   3. baseline casuale abbinata alla soppressione specifica (≤ 3 categorie)
# Ogni variante finisce in una sottocartella di results/<modello>/; le varianti già
# complete vengono saltate, quindi se si interrompe basta rilanciarlo.
# Uso: bash run_controls.sh --device mps
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-gpt2}"
OUT="${OUT:-results/${MODEL//\//_}}"
DATA="${DATA:-../biased-relations/data/biased_relations/biased_relations_all_bags.json}"
NCAT=$(ls "$OUT"/kn/kn_bag-*.json | wc -l | tr -d ' ')

erase () {   # $1 = sottocartella, poi opzioni extra
  local sub="$1"; shift
  local done_n
  done_n=$( (ls "$OUT/$sub"/erasing_summary_*.json 2>/dev/null || true) | wc -l | tr -d ' ')
  if [ "$done_n" -ge "$NCAT" ]; then echo "== $sub: già completa, salto"; return; fi
  echo "== $sub"
  python 3_erase_gpt2.py --model "$MODEL" --data_path "$DATA" --rlt_dir "$OUT" --out_subdir "$sub" "$@"
}

erase erasing_random --random_baseline "$@"
erase erasing_specific --max_categories 3 "$@"
erase erasing_specific_k2 --max_categories 2 "$@"
erase erasing_specific_k4 --max_categories 4 "$@"
erase erasing_specific_k5 --max_categories 5 "$@"
erase erasing_specific_random --max_categories 3 --random_baseline "$@"

python 6_compare_controls.py --rlt_dir "$OUT"
