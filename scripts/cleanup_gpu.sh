#!/bin/bash
# 清理所有 FastWAM 训练残留进程

echo "=== 清理前 GPU 状态 ==="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null
echo ""

echo ">>> 杀训练相关进程..."
# 按进程名
pkill -f 'train_zero1.sh' 2>/dev/null && echo "  killed train_zero1.sh" || true
pkill -f 'train.py'       2>/dev/null && echo "  killed train.py" || true
pkill -f 'accelerate.*launch' 2>/dev/null && echo "  killed accelerate launch" || true
pkill -f 'torchrun'       2>/dev/null && echo "  killed torchrun" || true
pkill -f 'torch.distributed.run' 2>/dev/null && echo "  killed torch distributed" || true
# 按脚本路径（杀掉 nohup bash -c 的父进程）
pkill -f 'train_zero1'     2>/dev/null && echo "  killed train_zero1 parent" || true

sleep 3

echo ">>> 杀 GPU 上残留的 python 进程..."
GPU_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
for pid in $GPU_PIDS; do
    CMD=$(ps -p $pid -o cmd --no-headers 2>/dev/null)
    if echo "$CMD" | grep -qE 'python.*fastwam|train\.py|deepspeed|accelerate'; then
        kill -9 $pid 2>/dev/null && echo "  killed GPU pid=$pid ($CMD | head -c 80)"
    fi
done

sleep 2

echo ""
echo "=== 清理后 GPU 状态 ==="
REMAINING=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
if [ "$REMAINING" -eq 0 ]; then
    echo "GPU 已完全清理干净"
else
    echo "仍有 $REMAINING 个 GPU 进程:"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null
fi
