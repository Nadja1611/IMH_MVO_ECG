#!/bin/bash

# Request an interactive session with specific parameters
#SBATCH --partition=a6000
#SBATCH --nodelist=mp-gpu4-a6000-2
#SBATCH --job-name=trop_signif_lp
#SBATCH --output=/home/nadja/MVO_IMH_Project/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_IMH_Project/bash_outputs/%x_%j.err
#

python linear_probing_troponin_bootstrap.py --data_name before --ckpt_dir /home/nadja/MVO_IMH_Project/WEIGHTS/weights_transfer_learning/ptbxl_multilabel_subset_stemi_non-stemi_normal_multilabel_drop_path_0.5_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python linear_probing_troponin_bootstrap.py --data_name 0-12 --ckpt_dir /home/nadja/MVO_IMH_Project/WEIGHTS/weights_transfer_learning/ptbxl_multilabel_subset_stemi_non-stemi_normal_multilabel_drop_path_0.5_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python linear_probing_troponin_bootstrap.py --data_name 12-36 --ckpt_dir /home/nadja/MVO_IMH_Project/WEIGHTS/weights_transfer_learning/ptbxl_multilabel_subset_stemi_non-stemi_normal_multilabel_drop_path_0.5_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python linear_probing_troponin_bootstrap.py --data_name 36-120 --ckpt_dir /home/nadja/MVO_IMH_Project/WEIGHTS/weights_transfer_learning/ptbxl_multilabel_subset_stemi_non-stemi_normal_multilabel_drop_path_0.5_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
