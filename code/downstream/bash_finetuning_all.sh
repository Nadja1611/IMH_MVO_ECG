#!/bin/bash

# Request an interactive session with specific parameters
#SBATCH --partition=a100
#SBATCH --nodelist=mp-gpu4-a100-2
#SBATCH --job-name=finetuning_boot
#SBATCH --output=/home/nadja/MVO_IMH_Project/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_IMH_Project/bash_outputs/%x_%j.err
#
#python finetuning_progress.py   --metrics_dir /home/nadja/MVO_Project_multilabel/metrics/ptbxl_fine --model_name ejepa_random --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --pathology mvo --dataset mvo --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python finetuning_all_bootstrap.py   --metrics_dir /home/nadja/MVO_Project_multilabel/metrics/ptbxl_fine --model_name ejepa_random --ckpt_dir /home/nadja/MVO_IMH_Project/WEIGHTS/weights_transfer_learning/ptbxl_multilabel_subset_stemi_non-stemi_normal_multilabel_drop_path_0.5_epoch100_cropa_5.pth --data_mvo /home/nadja/MVO_Paper_clean_250/ --pathology mvo --dataset mvo --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
