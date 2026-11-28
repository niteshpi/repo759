#!/bin/bash
#SBATCH --job-name=HW06_Task2_CPU
#SBATCH --output=task2_cpu_%j.out
#SBATCH --error=task2_cpu_%j.err
#SBATCH --partition=instruction
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20

# Part 2(d): CPU scaling baseline for comparison with the GPU stencil.
# Builds the HW03 OpenMP convolve (HW02 task2 convolution) from ../HW03
# without modifying it, then sweeps the image size. The HW03 program prints
# output[0], output[last], time_ms -- the time is the last line.
#
# Note: HW03 convolve is a 2D convolution on an n x n image with a fixed
# 3 x 3 mask (9 multiply-adds per element), while the GPU stencil is 1D with
# R = 128 (257 multiply-adds per element). To line the x-axis up with task2,
# each line records the TOTAL element count N = n*n:
#
#   task2_cpu_t1.dat  : 1 thread  (sequential), N = 2^10 ... 2^28
#   task2_cpu_t20.dat : 20 threads (multicore), N = 2^10 ... 2^28
# Each line is: N time_ms

g++ ../HW03/task2.cpp ../HW03/convolution.cpp -I../HW03 -Wall -O3 -std=c++17 -fopenmp -o cpu_conv

run_sweep() {
    local threads=$1
    local out="task2_cpu_t${threads}.dat"
    : > "$out"
    for p in $(seq 5 14); do
        side=$((2 ** p))
        N=$((side * side))
        time_ms=$(./cpu_conv "$side" "$threads" | tail -n 1)
        echo "$N $time_ms" >> "$out"
        echo "n=${side}x${side} (N=$N) t=$threads -> time=${time_ms} ms"
    done
}

run_sweep 1
run_sweep 20
