#!/bin/bash

# Request an interactive session with specific parameters
#SBATCH --partition=a6000
#SBATCH --nodelist=mp-gpu4-a6000-1
#SBATCH --job-name=embeddings
#SBATCH --output=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.err
#

python visualize_embeddings.py   