#!/bin/bash

# Request an interactive session with specific parameters
#SBATCH --partition=a100
#SBATCH --nodelist=mp-gpu4-a100-1
#SBATCH --job-name=res_time_subsets
#SBATCH --output=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.err

python resnet_timing_subsets.py --data_name before --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python resnet_timing_subsets.py --data_name 0-12 --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python resnet_timing_subsets.py --data_name 12-36 --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python resnet_timing_subsets.py --data_name 36-120 --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
