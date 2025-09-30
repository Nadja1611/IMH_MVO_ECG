#!/bin/bash

# Request an interactive session with specific parameters
#SBATCH --partition=a100
#SBATCH --nodelist=mp-gpu4-a100-2
#SBATCH --job-name=ptbxl_scratch
#SBATCH --output=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.err
#
python domain_specific_transfer_ptbxl_scratch.py  --data_dir /scratch/nadja/PTBXL/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/