#!/bin/bash

# Request an interactive session with specific parameters
#SBATCH --partition=a100
#SBATCH --nodelist=mp-gpu4-a100-1
#SBATCH --job-name=lp_all
#SBATCH --output=/home/nadja/MVO_IMH_Project/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_IMH_Project/bash_outputs/%x_%j.err
#
python linear_probing_progress.py --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/epoch100_cropa.pth 
