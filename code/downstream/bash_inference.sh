#!/bin/bash

# Request an interactive session with specific parameters
#SBATCH --partition=a100
#SBATCH --nodelist=mp-gpu4-a100-2
#SBATCH --job-name=inference
#SBATCH --output=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.err
#
python inference.py --fold 0 
python inference.py --fold 1 
python inference.py --fold 2 
python inference.py --fold 3 
python inference.py --fold 4 