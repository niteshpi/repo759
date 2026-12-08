#!/bin/bash
#SBATCH --job-name=HW07_Task2
#SBATCH --output=task2_%j.out
#SBATCH --error=task2_%j.err
#SBATCH --partition=instruction
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1

module load nvidia/cuda

# Record which GPU this job ran on.
nvidia-smi --query-gpu=name --format=csv,noheader

nvcc task2.cu reduce.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task2

# Warm-up run (output discarded): absorbs one-time GPU startup cost.
./task2 1024 1024 > /dev/null

# Part (b): N = 2^10 ... 2^30 for two block sizes.
# Each line of task2_<tpb>.dat is: N time_ms
for tpb in 1024 256; do
    out="task2_${tpb}.dat"
    : > "$out"
    for p in $(seq 10 30); do
        N=$((2 ** p))
        result=$(./task2 "$N" "$tpb")
        time_ms=$(echo "$result" | sed -n '2p')
        echo "$N $time_ms" >> "$out"
        echo "N=$N tpb=$tpb -> sum=$(echo "$result" | sed -n '1p') time=${time_ms} ms"
    done
done

# Correctness checks: N not a power of 2, and a block size that is not a power of 2.
echo "check N=1000000 tpb=1024 and tpb=100:"
./task2 1000000 1024
./task2 1000000 100
