#!/bin/bash

# Request an interactive session with specific parameters
#SBATCH --partition=a100
#SBATCH --nodelist=mp-gpu4-a100-1
#SBATCH --job-name=finetuning
#SBATCH --output=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.out
#SBATCH --error=/home/nadja/MVO_Paper_clean_250/bash_outputs/%x_%j.err
#
#python train_ours_roc_paper_overall.py   --data_percentage 1.0 --metrics_dir /home/nadja/MVO_Project_multilabel/metrics/ptbxl_fine --model_name ejepa_random --ckpt_dir /home/nadja/MVO_Paper_clean/weights_ptbxl_transfer/ptbxl_multilabel_subset_stemi_non-stemi_normal_multilabel_drop_path_0.5_epoch100_baseline_cpsc_mimic_block_10.pth  --data_mvo /home/nadja/MVO_Paper_clean/downstream/training_data --pathology mvo --dataset mvo --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
#python finetuning_progress.py   --metrics_dir /home/nadja/MVO_Project_multilabel/metrics/ptbxl_fine --model_name ejepa_random --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --pathology mvo --dataset mvo --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
#python resnet.py   --task multilabel
#python linear_probing_troponin_correct_split_all.py --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth
#python linear_probing_troponin.py  --data_name 36-120 --data_percentage 1.0 --metrics_dir /home/nadja/MVO_Project_multilabel/metrics/ptbxl_fine --model_name ejepa_random --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --pathology mvo --dataset mvo --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
#python linear_probing_progress.py   --data_percentage 1.0 --metrics_dir /home/nadja/MVO_Project_multilabel/metrics/ptbxl_fine --model_name ejepa_random --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/epoch100_cropa.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --pathology mvo --dataset mvo --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python train_troponin_all.py --data_name before --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python train_troponin_all.py --data_name 0-12 --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python train_troponin_all.py --data_name 12-36 --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
python train_troponin_all.py --data_name 36-120 --ckpt_dir /home/nadja/MVO_Paper_clean_250/weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth  --data_mvo /home/nadja/MVO_Paper_clean_250/ --data_dir /gpfs/data/fs72515/nadja_g/ECG_JEPA/physionet/files/ptb-xl/1.0.3/ --task multilabel
