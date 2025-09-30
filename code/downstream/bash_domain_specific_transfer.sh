#!/bin/bash
# Request an interactive session with specific parameters
#SBATCH --partition=a6000
#SBATCH --nodelist=mp-gpu4-a6000-1
#SBATCH --job-name=ptbxl_transfer
#SBATCH --output=/home/nadja/MVO_IMH_Project/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_IMH_Project/bash_outputs/%x_%j.err
python domain_specific_transfer_ptbxl.py --filter_ptbxl 'stemi_non-stemi_normal_multilabel' --drop_path_rate 0.1 --model_name ejepa_random --dataset ptbxl --data_dir /scratch/nadja/PTBXL/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/ --task multilabel
