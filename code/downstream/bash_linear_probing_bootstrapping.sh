#!/bin/bash
# Request an interactive session with specific parameters
#SBATCH --partition=a6000
#SBATCH --nodelist=mp-gpu4-a6000-1
#SBATCH --job-name=lp_bootstrap
#SBATCH --output=/home/nadja/MVO_IMH_Project/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_IMH_Project/bash_outputs/%x_%j.err



python linear_probing_bootstrapping.py --ckpt_dir /home/nadja/MVO_IMH_Project/WEIGHTS/weights_transfer_learning/ptbxl_multilabel_subset_all_drop_path_0.5_epoch100_cropa_8.pth  --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python linear_probing_bootstrapping.py --ckpt_dir /home/nadja/MVO_IMH_Project/WEIGHTS/weights_transfer_learning/ptbxl_multilabel_subset_stemi_non-stemi_normal_multilabel_drop_path_0.5_epoch100_cropa_5.pth   --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python linear_probing_bootstrapping.py --ckpt_dir /home/nadja/MVO_IMH_Project/WEIGHTS/weights_jepa_pretraining/epoch100_cropa.pth   --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python linear_probing_bootstrapping.py --ckpt_dir /home/nadja/MVO_IMH_Project/WEIGHTS/weights_transfer_learning_scratch/ptbxl_multilabel_subset_all_scratch_100.pth  --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python linear_probing_bootstrapping.py --ckpt_dir /home/nadja/MVO_IMH_Project/WEIGHTS/weights_transfer_learning_scratch/ptbxl_multilabel_subset_stemi_non-stemi_normal_multilabel_scratch_100.pth  --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
 