#!/bin/bash
#SBATCH --job-name=HW07_Task1
#SBATCH --output=task1_%j.out
#SBATCH --error=task1_%j.err
#SBATCH --partition=instruction
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1

module load nvidia/cuda

nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task1

# task1 prints 9 lines: (first, last, time_ms) for int, float, double.
# Times are lines 3, 6, 9. Each .dat line: x time_int time_float time_double
times() { echo "$1" | sed -n '3p;6p;9p' | tr '\n' ' '; }

# Warm-up run (output discarded): absorbs one-time GPU startup cost.
./task1 64 16 > /dev/null

# Part (b): n = 2^5 ... 2^14 for two block_dims.
for bd in 16 32; do
    out="task1_bd${bd}.dat"
    : > "$out"
    for p in $(seq 5 14); do
        n=$((2 ** p))
        result=$(./task1 "$n" "$bd")
        echo "$n $(times "$result")" >> "$out"
        echo "n=$n bd=$bd -> $(echo "$result" | tr '\n' ' ')"
    done
done

# Part (c): block_dim sweep at n = 2^14.
out="task1_n16384.dat"
: > "$out"
for bd in 4 8 16 32; do
    result=$(./task1 16384 "$bd")
    echo "$bd $(times "$result")" >> "$out"
    echo "n=16384 bd=$bd -> $(echo "$result" | tr '\n' ' ')"
done

# Correctness check with n not a multiple of block_dim.
echo "check n=1000 bd=32 (float and double first/last should agree closely):"
./task1 1000 32
