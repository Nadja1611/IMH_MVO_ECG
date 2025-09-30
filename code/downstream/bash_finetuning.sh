#!/bin/bash
# Request an interactive session with specific parameters
#SBATCH --partition=a6000
#SBATCH --nodelist=mp-gpu4-a6000-2
#SBATCH --job-name=block
#SBATCH --output=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.err
python domain_specific_transfer_ptbxl.py --filter_ptbxl 'all' --drop_path_rate 0.5 --model_name ejepa_random --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/epoch100_nocropa.pth --dataset ptbxl --data_dir /scratch/nadja/PTBXL/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/ --task multilabel
