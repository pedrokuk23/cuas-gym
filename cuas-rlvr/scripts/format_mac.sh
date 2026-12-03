#!/bin/bash
# Observation-format test of the Qwen2.5-7B planners (MLX): every GRPO seed answers the in-distribution and
# unseen-sensor splits with the reworded observation of cuas_rlvr/format_eval.py. Run from cuas-rlvr/. Skips existing outputs.
M=mlx-community/Qwen2.5-7B-Instruct-4bit; PY=${PY:-python3}; R=results/rev; mkdir -p $R/logs
anon() { [ "${1%anon_q7b}" != "$1" ] && echo 1 || echo 0; }
for sp in test_id test_sensor; do for s in 0 1 2; do for T in v2_q7b v2anon_q7b; do
  out=$R/mlx_${T}_grpo_s${s}_reworded_${sp}.jsonl; [ -s "$out" ] && continue
  echo "$(date +%H:%M) $out"
  CUAS_ANON=$(anon $T) caffeinate -i $PY -m cuas_rlvr.format_eval --model $M --adapter ckpt/${T}_grpo_s$s --data data/gym2 --split $sp \
    --out "$out" > "$R/logs/$(basename "$out" .jsonl).log" 2>&1 || echo "FAILED $out"
done; done; done
echo FORMAT_DONE
