#!/bin/bash
#SBATCH --job-name=HW06_Task1_CPU
#SBATCH --output=task1_cpu_%j.out
#SBATCH --error=task1_cpu_%j.err
#SBATCH --partition=instruction
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20

# Part 1(d): CPU scaling baseline for comparison with the GPU matmul.
# Builds the HW03 OpenMP mmul (HW02 mmul2 i-k-j loop, float) from ../HW03
# without modifying it, then sweeps n. The HW03 program prints
# C[0], C[last], time_ms -- the time is the last line.
#
#   task1_cpu_t1.dat  : 1 thread  (sequential), n = 2^5 ... 2^12
#   task1_cpu_t20.dat : 20 threads (multicore), n = 2^5 ... 2^14
# n >= 2^13 is skipped for 1 thread to stay within the partition time limit
# (2^13 alone would take several minutes; extrapolate with n^3 instead).

g++ ../HW03/task1.cpp ../HW03/matmul.cpp -I../HW03 -Wall -O3 -std=c++17 -fopenmp -o cpu_mmul

run_sweep() {
    local threads=$1 max_p=$2
    local out="task1_cpu_t${threads}.dat"
    : > "$out"
    for p in $(seq 5 "$max_p"); do
        n=$((2 ** p))
        time_ms=$(./cpu_mmul "$n" "$threads" | tail -n 1)
        echo "$n $time_ms" >> "$out"
        echo "n=$n t=$threads -> time=${time_ms} ms"
    done
}

run_sweep 1 12
run_sweep 20 14
