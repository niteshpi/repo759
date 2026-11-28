#!/bin/bash
#SBATCH --job-name=HW06_Task1_Single
#SBATCH --output=task1_standalone_%j.out
#SBATCH --error=task1_standalone_%j.err
#SBATCH --partition=instruction
#SBATCH --time=00:05:00
#SBATCH --mem=16G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1

module load nvidia/cuda

nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 -o task1
./task1 2000 1024
