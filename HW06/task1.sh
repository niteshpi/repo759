#!/bin/bash
#SBATCH --job-name=HW06_Task1
#SBATCH --output=task1_%j.out
#SBATCH --error=task1_%j.err
#SBATCH --partition=instruction
#SBATCH --time=00:20:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1

module load nvidia/cuda

nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task1

# Warm-up run (output discarded): absorbs one-time GPU startup cost
# (e.g. kernel JIT compilation) so the first timed run is not inflated.
./task1 32 1024 > /dev/null

# Scaling sweep for part (c): n = 2^5 ... 2^14 for two block sizes.
# Each line of task1_<tpb>.dat is: n time_ms
for tpb in 1024 256; do
    out="task1_${tpb}.dat"
    : > "$out"
    for p in $(seq 5 14); do
        n=$((2 ** p))
        result=$(./task1 "$n" "$tpb")
        time_ms=$(echo "$result" | sed -n '2p')
        echo "$n $time_ms" >> "$out"
        echo "n=$n tpb=$tpb -> last=$(echo "$result" | sed -n '1p') time=${time_ms} ms"
    done
done
