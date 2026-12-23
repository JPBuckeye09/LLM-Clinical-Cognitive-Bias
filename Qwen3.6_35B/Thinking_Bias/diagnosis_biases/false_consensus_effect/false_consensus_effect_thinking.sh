#!/bin/bash
#SBATCH --job-name=false_consensus_thinking
#SBATCH --account=YOUR_ACCOUNT_ID
#SBATCH --time=168:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=2
#SBATCH --mem=128GB
#SBATCH --partition=nextgen
#SBATCH --output=output/false_consensus_thinking_%j.out
#SBATCH --error=output/false_consensus_thinking_%j.err

module load vllm/0.23.0


export HUGGINGFACE_HUB_TOKEN=$HF_TOKEN
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/fs/ess/PDE0022/jaysalp/qwen36/hf_cache
export OMP_NUM_THREADS=2

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_TIMEOUT=600000


# cd to folder containing python script and this slurm script

while :
do
    export VLLM_API_PORT=$(shuf -i 49152-65535 -n 1)
    if ! netstat -atun | grep -q "$VLLM_API_PORT"; then
        echo "VLLM_API_PORT: $VLLM_API_PORT"
        break
    fi
done

vllm serve Qwen/Qwen3.6-35B-A3B \
    --port $VLLM_API_PORT \
    --tensor-parallel-size 2 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 16 \
    --disable-custom-all-reduce \
    --enforce-eager \
    --reasoning-parser qwen3 &

VLLM_PID=$!

# Wait for server to be ready
echo "Waiting for vLLM server to start..."
for i in $(seq 1 600); do
    if curl -s http://localhost:$VLLM_API_PORT/health > /dev/null 2>&1; then
        echo "Server ready after $((i*5)) seconds"
        break
    fi
    sleep 5
done

python false_consensus_effect_thinking.py --port $VLLM_API_PORT

kill $VLLM_PID