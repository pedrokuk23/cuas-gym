#!/bin/bash
# Revision runs of the Qwen2.5-7B planners (MLX): distant tile, noisy stated ranges, probes for seeds 1 and 2.
# Run from cuas-rlvr/ after `python3 -m cuas_rlvr.revision.noise make`. Skips outputs that already exist.
M=mlx-community/Qwen2.5-7B-Instruct-4bit; PY=${PY:-python3}; R=results/rev; mkdir -p $R/logs
run() { local out=$1; shift; [ -s "$out" ] && return
  caffeinate -i $PY -m cuas_rlvr.eval_mlx --model $M "$@" --out "$out" > "$R/logs/$(basename "$out" .jsonl).log" 2>&1 || echo "FAILED $out"; }
anon() { [ "${1%anon_q7b}" != "$1" ] && echo 1 || echo 0; }
for T in v2_q7b v2anon_q7b; do for s in 0 1 2; do
  CUAS_ANON=$(anon $T) run $R/mlx_${T}_grpo_s${s}_test_tile2.jsonl --adapter ckpt/${T}_grpo_s$s --data data/gym2_tile2 --split test_tile2
done; done
for L in 10 25; do for sp in test_id test_sensor; do for T in v2_q7b v2anon_q7b; do
  CUAS_ANON=$(anon $T) run $R/mlx_${T}_grpo_s0_noise${L}_${sp}.jsonl --adapter ckpt/${T}_grpo_s0 --data data/gym2_noise$L --split $sp
done; done; done
for s in 1 2; do
  for T in v2_q7b v2anon_q7b; do
    CUAS_ANON=$(anon $T) run $R/probe_explore_${T}_grpo_s${s}.jsonl --adapter ckpt/${T}_grpo_s$s --data data/gym2 --split test_sensor --samples 8 --temp 1.0
  done
  [ -s $R/probe_swap_v2anon_q7b_grpo_s${s}.jsonl ] || CUAS_ANON=1 caffeinate -i $PY -m cuas_rlvr.probe_swap --model $M --adapter ckpt/v2anon_q7b_grpo_s$s --data data/gym2 --split test_id --out $R/probe_swap_v2anon_q7b_grpo_s${s}.jsonl
done
