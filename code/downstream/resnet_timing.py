#%%
import os
import sys
import re
import csv
import logging
from datetime import datetime
from pathlib import Path

import yaml
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc as auc_sk
from scipy import stats
from helpers import ci_bounds, save_metrics_to_csv, save_fold_roc_metrics
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from timm.scheduler import CosineLRScheduler

from collections import defaultdict

# Append parent directory to sys.path for module imports
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(parent_dir)

# Project-specific imports
from ecg_data_250Hz import *
from engine_training import *
from linear_probe_utils import train_multilabel

from resnet_utils import ResNet50_1D
from augmentation import *

#%%


def parse():
    parser = argparse.ArgumentParser("ECG downstream training")

    parser.add_argument(
        "--output_dir",
        default="./output/linear_eval",
        type=str,
        metavar="PATH",
        help="output directory",
    )

    parser.add_argument(
        "--dropout",
        default=0.25,  
        type=float,
        help=0.2,
    )
    parser.add_argument(
        "--batch_size",
        default=32,  
        type=int,
    )
    parser.add_argument(
        "--learning_rate",
        default=5e-6,  
        type=float,
    )
    parser.add_argument(
        "--data_name",
        default="12-36",
        type=str,
        help="for troponin analysis, which time slot to chose",
    )
    
    parser.add_argument(
        "--num_epochs",
        default=150,  
        type=int,
    )
    
    parser.add_argument(
        "--weight_decay",
        default=0.005,  
        type=float,
        help = 'weight decay of optimizer'
    )
    parser.add_argument(
        "--task", default="multilabel", type=str, help="downstream task"
    )
    parser.add_argument(
        "--validation", default="crossval", type=str, help="crossvalidation or bootstrapping"
    )
    parser.add_argument(
        "--test_on", default="all", type=str, help="do we test on all data or just a subset?"
    )

    # Use parse_known_args instead of parse_args
    args, unknown = parser.parse_known_args()

    with open(
        os.path.realpath(f"../configs/downstream/linear_eval/linear_eval_ejepa.yaml"),
        "r",
    ) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    for k, v in vars(args).items():
        if v:
            config[k] = v

    return config



#%%
def main(config):

    os.makedirs(config["output_dir"], exist_ok=True)
    current_time = datetime.now().strftime("%Y%m%d-%H%M%S")

    # Create log filename with current time
    log_filename = os.path.join(
        config["output_dir"],
        f"log_{config['task']}_{current_time}.txt",
    )
    # Configure logging
    logging.basicConfig(
        filename=log_filename,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    # Log the config dictionary
    logging.info("Configuration:")
    logging.info(yaml.dump(config, default_flow_style=False))

    #%%
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    #%%
    # Initialize TensorBoard writer
    run_name = (
        f"ResNet_{config['task']}"
        f"data"
    )

    #%%
    csv_base = Path("./csv/csv_resnet")
    csv_dir = csv_base / run_name
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / f"metrics.csv"
    #%%
    #### define empty lists where metrics will be saved
    MEAN_AUC = []
    Fold_mean_auc = []
    Fold_mean_acc = []
    Fold_mean_f1 = []
    Fold_mean_acc_class = []
    Fold_mean_auc_class = []
    Fold_mean_f1_class = []
    Fold_mean_auprc = []
    Fold_mean_auprc_per_class = []
    Fold_mean_recall = []
    Fold_mean_recall_per_class = []
    Fold_mean_precision = []
    Fold_mean_precision_per_class = []
    Fold_mean_acc = []
    Fold_mean_auc_mvo_trop, Fold_mean_auc_imh_trop, Fold_mean_auc_mvo, Fold_mean_auc_imh = [], [], [], []
    patient_test_ids = []
    #%%
    ### load all existing data between 2 hours before PCI and 120h after ###
    data_path = f"./training_data_250_all/"

    ID = torch.load(os.path.join(data_path, "IDs_train.pt"), weights_only=False)
    ID = [s.lstrip('0') for s in ID]
    ID = [s.replace('.pt', '') for s in ID]
    waves_train = torch.load(os.path.join(data_path,  "ecgs_train.pt"), weights_only=False)
    labels_train = torch.load(os.path.join(data_path, "mvo_train.pt"), weights_only=False)
     # Find rows exactly matching [0, 1, 0]
    mask = (labels_train == torch.tensor([0, 1, 0])).all(dim=1)
    # Replace them with [0, 0, 1]
    labels_train[mask] = torch.tensor([0, 0, 1])

    print('shape of ecgs, ', waves_train.shape, flush = True) 
    print('shape of ids, ', len(ID), flush = True) 
    print('shape of labels, ', labels_train.shape, flush = True) 

#%% ### data we want to test on, i.e if data_name==before, only ECGs from before are loaded here
    data_path = f"./training_data_250_times/{config['data_name']}"
    ID_time = torch.load(os.path.join(data_path, "IDs_test.pt"), weights_only=False)
    ID_time = [s.lstrip('0') for s in ID_time]
    ID_time = [s.replace('.pt', '') for s in ID_time]
    waves_time = torch.load(os.path.join(data_path,  "ecgs_test.pt"), weights_only=False)
    labels_time = torch.load(os.path.join(data_path, "mvo_test.pt"), weights_only=False)
     # Find rows exactly matching [0, 1, 0]
    mask_time = (labels_time == torch.tensor([0, 1, 0])).all(dim=1)
    # Replace them with [0, 0, 1]
    labels_time[mask_time] = torch.tensor([0, 0, 1])
    print('shape of ecgs, ', waves_time.shape, flush = True) 
    print('shape of ids, ', len(ID_time), flush = True) 
    print('shape of labels, ', labels_time.shape, flush = True)     


    #%%
    # === Create patient dictionary for splits from ID only
    patients = defaultdict(list)
    for i, fname in enumerate(ID_time):
        pid, time_str = fname.replace('.pt', '').split('_')
        label = labels_time[i]
        time_val = float(time_str)
        ## consists of: 'Pat_ID', [(Pat_ID_time.pt, time, label),....]
        patients[pid].append((fname, time_val, label))

    print(f"Patient count: {len(patients)}", flush=True)
    #%%
    # === Bootstrap/Crossval splits 
    patient_ids = list(patients.keys())
    patient_labels = [multilabel_to_class(patients[pid][0][-1]) for pid in patient_ids]
    splits = crossval_split_ids(patients, patient_ids, patient_labels, n_folds=5, seed = 142)
    #%%
    # === Define transforms ===
    aug = {
        "rand_augment": {
            "use": True,
            "kwargs": {
                "op_names": ["shift", "cutout", "drop", "flip", "erase", "sine", "partial_sine", "partial_white_noise"],
                "level": 10,
                "num_layers": 2,
                "prob": 0.5,
            },
        },
        "train_transforms": [
            {"highpass_filter": {"fs": 250, "cutoff": 0.67}},
            {"lowpass_filter": {"fs": 250, "cutoff": 40}},
        ],
        "eval_transforms": [
            {"highpass_filter": {"fs": 250, "cutoff": 0.67}},
            {"lowpass_filter": {"fs": 250, "cutoff": 40}},
        ],
    }

    train_transforms = get_transforms_from_config(aug["train_transforms"])
    if aug["rand_augment"]["use"]:
        print("We use RandAug", flush=True)
        randaug = get_rand_augment_from_config(aug["rand_augment"]["kwargs"])
        train_transforms.append(randaug)
    train_transforms = Compose(train_transforms + [ToTensor()])
    test_transforms = Compose(get_transforms_from_config(aug["eval_transforms"]) + [ToTensor()])

    #%%
    ## now we loop over created folds
    waves_train_copy = np.copy(waves_train)
    labels_train_copy = np.copy(labels_train)
    #troponin_train_copy = np.copy(troponin_train)
    ID_copy = np.copy(ID)

    #%%
    fold = 0
    for fold_idx, (train_ids, val_ids, test_ids) in enumerate(splits):
        fold += 1

        # Initialize empty lists before training loop
        All_probs, All_targets = [], []
        # Create training, validation and test folds
        train_mask = [id_str in train_ids for id_str in ID_time]
        val_mask   = [id_str in val_ids   for id_str in ID_time]
        test_mask  = [id_str in test_ids  for id_str in ID_time]
        print('IDs in training', train_ids, flush = True)

        ### we combine test with val patients as a set #####
        union_testval = test_ids.union(val_ids)
        #### we figure out which patients to remove from all data, such that there is no train and val/test overlap ###
        patients_to_remove = {s.split("_")[0] for s in union_testval}
        ##### we extract the indices from training data that we are allowed keep #####
        keep_indices = [i for i, s in enumerate(ID) if s.split("_")[0] not in patients_to_remove]

        # After crossval split, we define the training data from the test set , as additional training data
        ids_train_add, waves_train_add, labels_train_add = np.array(ID_time)[train_mask], waves_time[train_mask], labels_time[train_mask]
        ids_val, waves_val, labels_val  = np.array(ID_time)[val_mask], waves_time[val_mask], labels_time[val_mask]
        ids_test, waves_test, labels_test  = np.array(ID_time)[test_mask], waves_time[test_mask], labels_time[test_mask]

  
        ####---------- Here, we combine training data subset from test set with original training data --------------######## 
        waves_train = np.concatenate((waves_train_copy[keep_indices],  waves_train_add), axis=0)
        labels_train = np.concatenate((labels_train_copy[keep_indices], labels_train_add), axis=0)
        ids_train = np.concatenate((np.array(ID_copy[keep_indices]),  ids_train_add), axis=0)

        # Extract patient IDs (everything before "_") from each split
        set_train_patients = {s.split("_")[0] for s in ids_train}
        set_val_patients   = {s.split("_")[0] for s in ids_val}
        set_test_patients  = {s.split("_")[0] for s in ids_test}

        # Check pairwise intersections (now by patient, not by full string)
        inter_train_val  = set_train_patients & set_val_patients
        inter_train_test = set_train_patients & set_test_patients
        inter_val_test   = set_val_patients & set_test_patients

        # Triple intersection 
        inter_all = set_train_patients & set_val_patients & set_test_patients

        # Print if any overlaps exist
        if inter_train_val or inter_train_test or inter_val_test:
            print("Data leakage detected!")
            print("Train ∩ Val:", inter_train_val)
            print("Train ∩ Test:", inter_train_test)
            print("Val ∩ Test:", inter_val_test)
        else:
            print("No patient overlap across splits.")

        if not inter_train_val and not inter_train_test and not inter_val_test and not inter_all:
            print("No common elements between train, val, and test sets.", flush= True)


        ######---------- Print statistics -------------#####
        print(f"Fold {fold_idx+1}: Train={len(waves_train)}, Val={len(waves_val)}, Test={len(waves_test)})")
        print(len(labels_test), flush = True)


        # Assume args.data_percentage exists and is a float in (0, 1] 

        ### take only eight leads
        waves_train = np.concatenate(
            (waves_train[:, :2, :], waves_train[:, 6:, :]), axis=1
        )
        waves_val = np.concatenate(
            (waves_val[:, :2, :], waves_val[:, 6:, :]), axis=1)

        waves_test = np.concatenate(
            (waves_test[:, :2, :], waves_test[:, 6:, :]), axis=1
        )
        #%%
        ### we save the testing data 


        print('shape of training data after subsampling', waves_train.shape, flush = True)
        
        if config["task"] == "multilabel":
            _, n_labels = labels_train.shape

        else:
            """ for the regression case, the output should be one number"""
            n_labels = 1

        device = "cuda" if torch.cuda.is_available() else "cpu"


        num_workers = config["dataloader"]["num_workers"]

        print('shape after subsampling, ', waves_train.shape, flush = True)
            
        if config["task"] == "multilabel":
            _, n_labels = labels_train.shape
        else:
            n_labels = len(np.unique(labels_train))

        device = "cuda" if torch.cuda.is_available() else "cpu"


        #### we load the dataset for linear probing , no augmentations used
        train_dataset = ECGDataset(waves_train, labels_train)
        val_dataset = ECGDataset(waves_val, labels_val)
        test_dataset = ECGDataset(waves_test, labels_test)
        bs = config["batch_size"]

        train_loader = DataLoader(
            train_dataset, batch_size=bs, shuffle=True, num_workers=num_workers
        )
        val_loader = DataLoader(
            val_dataset, batch_size=bs, shuffle=True, num_workers=num_workers
        )
        test_loader = DataLoader(
            test_dataset, batch_size=bs, shuffle=False, num_workers=num_workers
        )

        #### ---- training settings ----- ###
        num_epochs = config["num_epochs"]
        lr = config["learning_rate"]
        print('learning rate, ', lr, flush = True)

        ####---- loss function for classifcation --- ###
        criterion = (
            nn.BCEWithLogitsLoss()
            if config["task"] == "multilabel"
            else nn.CrossEntropyLoss()
        )

        ### define linear classifier ###
        model = ResNet50_1D(num_classes=3, input_channels=8, dropout=config['dropout']).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=config["weight_decay"],
            )


        iterations_per_epoch = len(train_loader)

        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=num_epochs * iterations_per_epoch,
            cycle_mul=1,
            lr_min=lr * 0.1,
            cycle_decay=0.1,
            warmup_lr_init=lr * 0.1,
            warmup_t=10,
            cycle_limit=1,
            t_in_epochs=True,
        )
    
        # tensorboard directory
        log_dir = Path("./tensorboard") / run_name
        fold_log_dir = Path(log_dir) / f"new_splitting_fold_{fold}_{lr}_{bs}_epochs_{num_epochs}_lastweight_data_wo_philips"
        writer = SummaryWriter(log_dir=str(fold_log_dir))
        writer.flush()
        
        logging.info(f"Start training...")
        print(f"Start training...")

        if config["task"] == "multilabel":
            acc, acc_per_class, auc, auc_per_class, f1, f1_per_class, auprc_macro, auprc_per_class, recall_macro, recall_per_class,precision_macro, precision_per_class, y_probs, y_true = train_multilabel(
                num_epochs,
                model,
                optimizer,
                criterion,
                scheduler,
                train_loader,
                val_loader,
                test_loader,
                device,
                print_every=True,
                writer = writer
            )


        # Save resnet weights
        weight_dir = Path(f'./WEIGHTS/weights_resnet_timings/Classifier_all')
        weight_dir.mkdir(parents=True, exist_ok=True)
        save_path = weight_dir / f"weights_fold_{fold_idx}.pth"
        torch.save(model.state_dict(), save_path)

       
        All_probs.append(y_probs)
        All_targets.append(y_true)
        auc_test = auc if auc is not None else float('nan')
        
        logging.info(f"AUC: {auc_test:.3f}, F1: {f1:.3f}")
        print(f"AUC: {auc_test:.3f}, F1: {f1:.3f}")


        Fold_mean_acc.append(acc)
        Fold_mean_acc_class.append(acc_per_class)

        Fold_mean_auc.append(auc)
        Fold_mean_auc_class.append(auc_per_class)

        Fold_mean_f1.append(f1)
        Fold_mean_f1_class.append(f1_per_class)

        Fold_mean_auprc.append(auprc_macro)
        Fold_mean_auprc_per_class.append(auprc_per_class)

        Fold_mean_recall.append(recall_macro)
        Fold_mean_recall_per_class.append(recall_per_class)

        Fold_mean_precision.append(precision_macro)
        Fold_mean_precision_per_class.append(precision_per_class)   

        print(Fold_mean_auc, flush = True)
        print("length of the list is ", len(Fold_mean_auc), flush=True)
        print('mean AUC over the folds, ', Fold_mean_auc, flush = True)


        ####### save the computed metrics in a csv file #######
        save_metrics_to_csv(
            fold=fold,
            Fold_mean_acc=Fold_mean_acc,
            Fold_mean_auc=Fold_mean_auc,
            Fold_mean_auprc=Fold_mean_auprc,
            Fold_mean_f1=Fold_mean_f1,
            Fold_mean_precision=Fold_mean_precision,
            Fold_mean_recall=Fold_mean_recall,
            Fold_mean_auc_class=Fold_mean_auc_class,
            csv_path=csv_path,
            ci_bounds=ci_bounds
        )
        #### save everything for ROC plots later on
        output_dir = f"./ROC/roc_results_resnet_timings/auc_all_{config['data_name']}"
        os.makedirs(output_dir, exist_ok = True)
        save_fold_roc_metrics(
            fold_idx=fold_idx,
            All_probs=All_probs,
            All_targets=All_targets,
            n_classes=3,
            config=config,
            output_dir=output_dir
        )
        writer.flush()






if __name__ == "__main__":
    config = parse()

    main(config)

