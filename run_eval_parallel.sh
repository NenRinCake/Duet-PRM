#!/usr/bin/env bash
# run_eval_parallel.sh: data-parallel evaluation with one model replica and 1/N of the problems per GPU.
# Merge all shards after scoring. Useful when tensor parallelism is limited by model architecture,
# such as num_key_value_heads, or its communication overhead dominates the many short scoring requests.
# For this workload, independent data-parallel replicas can be faster than tensor parallelism.
#
# Usage: bash run_eval_parallel.sh <mode> <prm_or_-> <traj> <problems> <out> [num_shards]
#   mode: ours / scalar / skywork; run majority voting directly in one process without a GPU.
#   prm_or_-: PRM model identifier or checkpoint location.
#   num_shards: defaults to 4; set it to the available GPU count.
#
# Pass options such as --dual_score through EXTRA_ARGS to every shard and the final merge.
# This keeps scoring and merge configuration aligned without editing the launcher.
#   EXTRA_ARGS="--dual_score" bash run_eval_parallel.sh ours /path/prm-merged-v5 \
#       runs/eval/trajectories.jsonl /path/test.jsonl runs/eval/bon_v5.json 8
#
# Example with the legacy single-score model:
#   bash run_eval_parallel.sh ours /path/prm-merged-v2 runs/eval/trajectories.jsonl \
#       /path/test.jsonl runs/eval/bon_ours_v2.json 4
set -e

MODE="${1:?mode: ours/scalar/skywork}"
PRM="${2:?prm权重路径}"
TRAJ="${3:?trajectories.jsonl路径}"
PROBLEMS="${4:?problems文件路径}"
OUT="${5:?输出文件路径}"
NUM_SHARDS="${6:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-12288}"
MAX_GEN="${MAX_GEN:-512}"
EXTRA_ARGS="${EXTRA_ARGS:-}"   # For example: --dual_score, or --dual_score --plan_combine multiply.

mkdir -p "$(dirname "$OUT")"

echo "============================================================"
echo "数据并行评测: mode=$MODE, $NUM_SHARDS 张卡各独立打分 1/$NUM_SHARDS 的题"
echo "============================================================"

echo "  清理同名旧分片文件 (避免和这次的新分片混合误合并)..."
rm -f "${OUT}".shard*.json "${OUT}".shard*.log
echo ""

PIDS=()
for ((i=0; i<NUM_SHARDS; i++)); do
    echo "  启动分片 $i -> GPU $i"
    CUDA_VISIBLE_DEVICES=$i python eval_bon.py \
        --mode "$MODE" --prm "$PRM" \
        --traj "$TRAJ" --problems "$PROBLEMS" \
        --out "$OUT" \
        --tp 1 --num_shards "$NUM_SHARDS" --shard_id "$i" \
        --max_model_len "$MAX_MODEL_LEN" --max_gen "$MAX_GEN" \
        $EXTRA_ARGS \
        > "${OUT}.shard${i}.log" 2>&1 &
    PIDS+=($!)
done

echo "  ${NUM_SHARDS} 个分片进程已启动 (PID: ${PIDS[*]}), 等待全部完成..."
echo "  实时看进度: tail -f ${OUT}.shard0.log  (换数字看其他分片)"
FAIL=0
for pid in "${PIDS[@]}"; do
    wait "$pid" || FAIL=1
done
if [ "$FAIL" -ne 0 ]; then
    echo "  ⚠ 至少一个分片进程出错, 检查 ${OUT}.shard*.log"
    exit 1
fi
echo "  全部分片完成。"

echo ""
echo "============================================================"
echo "合并分片结果, 出最终报告"
echo "============================================================"
python eval_bon.py --mode merge \
    --shard_glob "${OUT}.shard*.json" \
    --traj "$TRAJ" --problems "$PROBLEMS" \
    --out "$OUT" \
    $EXTRA_ARGS

echo ""
echo "完成. 最终报告: $OUT"
