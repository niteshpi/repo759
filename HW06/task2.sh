#!/bin/bash
#SBATCH --job-name=HW06_Task2
#SBATCH --output=task2_%j.out
#SBATCH --error=task2_%j.err
#SBATCH --partition=instruction
#SBATCH --time=00:40:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1

module load nvidia/cuda

nvcc task2.cu stencil.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task2

# Warm-up run (output discarded): absorbs one-time GPU startup cost
# (e.g. kernel JIT compilation) so the first timed run is not inflated.
./task2 1024 128 1024 > /dev/null

# Scaling sweep for part (c): n = 2^10 ... 2^29, R = 128, two block sizes.
# The second block size must be >= 2R+1 = 257, so 512 is used (256 is too small).
# Each line of task2_<tpb>.dat is: n time_ms
R=128
for tpb in 1024 512; do
    out="task2_${tpb}.dat"
    : > "$out"
    for p in $(seq 10 29); do
        n=$((2 ** p))
        result=$(./task2 "$n" "$R" "$tpb")
        time_ms=$(echo "$result" | sed -n '2p')
        echo "$n $time_ms" >> "$out"
        echo "n=$n R=$R tpb=$tpb -> last=$(echo "$result" | sed -n '1p') time=${time_ms} ms"
    done
done
