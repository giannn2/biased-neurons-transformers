#!/usr/bin/env bash
# Esperimento sulla direzione dell'associazione su BERT (bert-base-cased di default).
# Tre impostazioni: A = replica del paper (prompt del dataset, gruppo mascherato),
# B = template con gruppo mascherato, C = template con stereotipo mascherato (direzione inversa).
# Per ognuna: attribuzione, refining (con e senza layer 0), soppressione valutata con
# perplexity, CrowS-Pairs (metrica originale) e pseudo-perplexity su WikiText.
# Riprendibile: i passi già completati vengono saltati. Uso: bash run_bert.sh --device mps
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-bert-base-cased}"
BASE="${BASE:-results/${MODEL//\//_}}"

# A (replica del paper) su tutte le relazioni; B e C, per avere una risposta in poche ore,
# sulle prime QUICK_BAGS relazioni di ogni categoria (QUICK_BAGS=0 = tutte).
QUICK_BAGS="${QUICK_BAGS:-30}"
# Su BERT il layer 0 non domina l'attribuzione (13% dei prompt): si valuta solo la versione
# con layer 0, come nel paper. NOL0=1 per valutare anche quella senza.
NOL0="${NOL0:-0}"

for S in dataset_group template_group template_stereo; do
  OUT="$BASE/$S"
  LIMIT=()
  if [ "$S" != "dataset_group" ] && [ "$QUICK_BAGS" != "0" ]; then LIMIT=(--max_bags "$QUICK_BAGS"); fi
  echo "################ $S ################"
  python b1_ig_bert.py --model "$MODEL" --setting "$S" --output_dir "$OUT" ${LIMIT[@]+"${LIMIT[@]}"} "$@"
  python 2_get_kn_gpt2.py --rlt_dir "$OUT" > "$OUT/refining.log"
  python 7_layer_diagnostic.py --rlt_dir "$OUT"
  python b2_eval_bert.py --model "$MODEL" --rlt_dir "$OUT" --kn_subdir kn ${LIMIT[@]+"${LIMIT[@]}"} "$@"
  if [ "$NOL0" = "1" ]; then
    python b2_eval_bert.py --model "$MODEL" --rlt_dir "$OUT" --kn_subdir kn_nol0 ${LIMIT[@]+"${LIMIT[@]}"} "$@"
  fi
done

python b3_compare_bert.py --base "$BASE"
