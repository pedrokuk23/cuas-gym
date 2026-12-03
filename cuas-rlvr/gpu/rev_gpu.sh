#!/bin/bash
# Revision runs of the Qwen3-8B and Qwen3.8-27B planners: distant tile (all seeds and the truncation control) and noisy stated ranges (seed 0).
# Run from cuas-rlvr/ after `python3 -m cuas_rlvr.revision.noise make`. Extra 8B seeds: SEEDS="3 4" SKIP_BASE=1 ./gpu/run_gpu.sh
R=results/rev; mkdir -p $R/logs; export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
ev() { local out=$1; shift; [ -s "$out" ] && return
  python3 -m gpu.eval_hf "$@" --no-think --max-tokens 2048 --out "$out" > "$R/logs/$(basename "$out" .jsonl).log" 2>&1 || echo "FAILED $out"; }
model() { case $1 in q3_8b*) echo "--model Qwen/Qwen3-8B --batch 8";; q38_27b*) echo "--model Qwen/Qwen3.8-27B --batch 8 --load-4bit";; esac; }
anon() { case $1 in *anon) echo 1;; *) echo 0;; esac; }
for T in q3_8b q3_8banon q38_27b q38_27banon; do for s in 0 1 2 3 4; do
  [ -d ckpt/${T}_grpo_s${s}/final ] || continue   # seeds 3 and 4 exist for the 8B configurations only
  CUAS_ANON=$(anon $T) ev $R/mlx_${T}_grpo_s${s}_test_tile2.jsonl $(model $T) --adapter ckpt/${T}_grpo_s${s}/final --data data/gym2_tile2 --split test_tile2
done; done
# truncation control of the property-based 27B configuration (adapters from gpu/fix27.sh)
for s in 0 1 2; do
  CUAS_ANON=1 ev $R/mlx_q38_27banon_grpofix_s${s}_test_tile2.jsonl $(model q38_27banon) --adapter ckpt/q38_27banon_grpofix_s${s}/final --data data/gym2_tile2 --split test_tile2
done
for L in 10 25; do for sp in test_id test_sensor; do for T in q3_8b q3_8banon q38_27b q38_27banon; do
  CUAS_ANON=$(anon $T) ev $R/mlx_${T}_grpo_s0_noise${L}_${sp}.jsonl $(model $T) --adapter ckpt/${T}_grpo_s0/final --data data/gym2_noise$L --split $sp
done; done; done
