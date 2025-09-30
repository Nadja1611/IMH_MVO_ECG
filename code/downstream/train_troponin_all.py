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
import wfdb
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_curve, auc as auc_sk
from scipy import stats
from helpers import ci_bounds, save_metrics_to_csv, save_fold_roc_metrics, logistic_regression_troponin
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ExponentialLR
from timm.scheduler import CosineLRScheduler

from collections import defaultdict

# Append parent directory to sys.path for module imports
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(parent_dir)

# Project-specific imports
from ecg_data_250Hz import *
from engine_training import *
from models import load_encoder
from linear_probe_utils import (
    features_dataloader,
    train_multilabel,
    LinearClassifier, Finetune_Classifier
)
from augmentation import *

#%%


def parse():
    parser = argparse.ArgumentParser("ECG downstream training")

    parser.add_argument(
        "--ckpt_dir",
        default="../weights/multiblock_epoch100.pth",
        type=str,
        metavar="PATH",
        help="pretrained encoder checkpoint",
    )

    parser.add_argument(
        "--output_dir",
        default="./output/linear_eval",
        type=str,
        metavar="PATH",
        help="output directory",
    )

    parser.add_argument(
        "--dropout",
        default=0.2,  
        type=float,
        help=0.0,
    )
        
    parser.add_argument(
        "--data_name",
        default="12-36",
        type=str,
        help="for troponin analysis, which time slot to chose",
    )
    parser.add_argument(
        "--batch_size",
        default=128,  
        type=int,
    )
    parser.add_argument(
        "--learning_rate",
        default=0.00025,  
        type=float,
    )
    parser.add_argument(
        "--learning_rate_ft",
        default=0.000005,  
        type=float,
    )
    parser.add_argument(
        "--min_lr",
        default=0.5,  
        type=float,
    )
    parser.add_argument(
        "--num_epochs",
        default=10,  
        type=int,
    )
    parser.add_argument(
        "--num_warmup_epochs",
        default=40,  
        type=int,
    )
    parser.add_argument(
        "--test_on", default="all", type=str, help="do we test on all data or just a subset?"
    )
    parser.add_argument(
        "--lr_ft_decay",
        default=0.99,  
        type=float,
    )
    parser.add_argument(
        "--drop_path",
        default=0.1,  
        type=float,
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
    ckpt_name = os.path.splitext(os.path.basename(config["ckpt_dir"]))[0]
    log_filename = os.path.join(
        config["output_dir"],
        f"log_{ckpt_name}_{config['task']}_{current_time}.txt",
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
    seed = 142
    torch.manual_seed(seed)
    np.random.seed(seed)

    #%%
    # Initialize TensorBoard writer
    run_name = (
        f"FT_troponin_ckpt_{ckpt_name}_{config['data_name']}"
        f"mixed"
    )

    #%%
    project_root = Path(__file__).resolve().parents[2]

    csv_base = project_root / "csv" / f"csv_ft_troponin_{config['data_name']}"
    csv_dir = csv_base / run_name
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / f"metrics_{ckpt_name}.csv"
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
    data_path = project_root / "data" / "DATA_250_old" / "training_data_250"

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
    data_path = project_root / "data" / "DATA_250_old" / "training_data_250_troponin" / config['data_name']
    ID_time = torch.load(os.path.join(data_path, "IDs_test.pt"), weights_only=False)
    ID_time = [s.lstrip('0') for s in ID_time]
    ID_time = [s.replace('.pt', '') for s in ID_time]
    waves_time = torch.load(os.path.join(data_path,  "ecgs_test.pt"), weights_only=False)
    labels_time = torch.load(os.path.join(data_path, "mvo_test.pt"), weights_only=False)
     # Find rows exactly matching [0, 1, 0]
    mask_time = (labels_time == torch.tensor([0, 1, 0])).all(dim=1)
    # Replace them with [0, 0, 1]
    labels_time[mask_time] = torch.tensor([0, 0, 1])
    troponin_time = torch.load(os.path.join(data_path, "troponin_test.pt"), weights_only=False)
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
        print('IDs in testing', test_ids, flush = True)

        ### we combine test with val patients as a set #####
        union_testval = test_ids.union(val_ids)
        #### we figure out which patients to remove from all data, such that there is no train and val/test overlap ###
        patients_to_remove = {s.split("_")[0] for s in union_testval}
        ##### we extract the indices from training data that we are allowed keep #####
        keep_indices = [i for i, s in enumerate(ID) if s.split("_")[0] not in patients_to_remove]

        # After crossval split, we define the training data from the test set , as additional training data
        ids_train_add, waves_train_add, labels_train_add, troponin_train_add = np.array(ID_time)[train_mask], waves_time[train_mask], labels_time[train_mask], troponin_time[train_mask]
        ids_val, waves_val, labels_val, troponin_val  = np.array(ID_time)[val_mask], waves_time[val_mask], labels_time[val_mask], troponin_time[val_mask]
        ids_test, waves_test, labels_test, troponin_test   = np.array(ID_time)[test_mask], waves_time[test_mask], labels_time[test_mask],  troponin_time[test_mask]

  
        ####---------- Here, we combine training data subset from test set with original training data --------------######## 
        waves_train = np.concatenate((waves_train_copy[keep_indices],  waves_train_add), axis=0)
        labels_train = np.concatenate((labels_train_copy[keep_indices], labels_train_add), axis=0)
       # troponin_train = np.concatenate((troponin_train_copy,  troponin_train_add), axis=0)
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
        
        if config['validation'] == 'crossval':
            # Base directory for saving test data in project root
            test_data_dir = project_root / "data" / "INPUT_troponin" / f"data_all_{ckpt_name}_{config['data_name']}"
            test_data_dir.mkdir(parents=True, exist_ok=True)

            data_to_save = {
                'ecgs_test': waves_test,
                'mvo_test': labels_test,
                'id_test': ids_test
            }

            # Path for this fold
            input_save_path = test_data_dir / f"input_fold_{fold}.pt"

            # Save with PyTorch
            torch.save(data_to_save, input_save_path)

            print(f"Inputs saved to {input_save_path}", flush=True)
        
        ################ define loggings and devide


        if config["task"] == "multilabel":
            _, n_labels = labels_train.shape

        else:
            """ for the regression case, the output should be one number"""
            n_labels = 1

        device = "cuda" if torch.cuda.is_available() else "cpu"

        ### loading pretrained encoder ###
        logging.info(f"Loading encoder from {config['ckpt_dir']}...")
        print(f"Loading encoder from {config['ckpt_dir']}...")
        encoder, embed_dim = load_encoder(ckpt_dir=config["ckpt_dir"], drop_path_rate=config['drop_path'], drop_rate=0.0)
        encoder = encoder.to(device)
        ### freeze the encoder for linear probing
        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad = False


        num_workers = config["dataloader"]["num_workers"]

        print('shape after subsampling, ', waves_train.shape, flush = True)
            
        if config["task"] == "multilabel":
            _, n_labels = labels_train.shape
        else:
            n_labels = len(np.unique(labels_train))

        device = "cuda" if torch.cuda.is_available() else "cpu"


        #### we load the dataset for linear probing , no augmentations used
        train_dataset = ECGDataset(waves_train, labels_train, train_transforms)
        val_dataset = ECGDataset(waves_val, labels_val, test_transforms)
        test_dataset = ECGDataset(waves_test, labels_test, test_transforms)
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

        train_loader_linear = features_dataloader(
            encoder, train_loader, batch_size=bs, shuffle=True, device=device
        )
        val_loader_linear = features_dataloader(
            encoder, val_loader, batch_size=bs, shuffle=False, device=device
        )
        test_loader_linear = features_dataloader(
            encoder, test_loader, batch_size=bs, shuffle=False, device=device
        )

        #### ---- training settings ----- ###
        num_epochs_linear = config["num_warmup_epochs"]
        num_epochs = config["num_epochs"]
        lr = config["learning_rate"]
        lr_ft = config["learning_rate_ft"]
        print('learning rates, ', lr, lr_ft, flush = True)

        ## ---- decay for exponential moving average in finetuning ---- ###
        decay = config['lr_ft_decay']

        ####---- loss function for classifcation --- ###
        criterion = (
            nn.BCEWithLogitsLoss()
            if config["task"] == "multilabel"
            else nn.CrossEntropyLoss()
        )

        ### define linear classifier ###
        linear_model = LinearClassifier(embed_dim, n_labels).to(device)
        optimizer = optim.AdamW(linear_model.parameters(), lr=lr)
        iterations_per_epoch = len(train_loader_linear)
        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=num_epochs * iterations_per_epoch,
            cycle_mul=1,
            lr_min=lr * config['min_lr'],
            cycle_decay=0.1,
            warmup_lr_init=lr * 0.1,
            warmup_t=10,
            cycle_limit=1,
            t_in_epochs=True,
        )

        acc, acc_per_class, auc, auc_per_class, f1, f1_per_class, auprc_macro, auprc_per_class, recall_macro, recall_per_class,precision_macro, precision_per_class, y_probs, y_true = train_multilabel(
            num_epochs_linear,
            linear_model,
            optimizer,
            criterion,
            scheduler,
            train_loader_linear,
            val_loader_linear,
            test_loader_linear,
            device,
            print_every=True,
            writer = None
        )



        ### now the finetuning starts 
        print("\nPhase 2: Fine-tuning encoder and classifier together...", flush=True)
        # Unfreeze encoder
        for param in encoder.parameters():
            param.requires_grad = True

        # Create full model: encoder + classifier
        full_model = Finetune_Classifier(encoder, linear_model).to(device)
    
        # New optimizer: encoder gets tiny LR, classifier keeps original LR
        optimizer = optim.AdamW([
            {'params': encoder.parameters(), 'lr': lr_ft},
            {'params': linear_model.parameters(), 'lr': lr}],
            betas=(0.9, 0.95),
            weight_decay=config["weight_decay"]
        )    
        scheduler = ExponentialLR(optimizer, decay, last_epoch=-1)
        

        log_dir = project_root / "TENSORBOARD" / run_name
        log_dir.mkdir(parents=True, exist_ok=True) 
        fold_log_dir = Path(log_dir) / f"fold_{fold}_drop_path_{config['drop_path']}_lr_ft_{lr_ft}_{bs}_warmup_{config['num_warmup_epochs']}_epochs_{num_epochs}_exp_decay_{decay}_augmentations_scheduler_changed_adam_new"
        writer = SummaryWriter(log_dir=str(fold_log_dir))
        writer.flush()


        acc, acc_per_class, auc, auc_per_class, f1, f1_per_class, auprc_macro, auprc_per_class, recall_macro, recall_per_class,precision_macro, precision_per_class, y_probs, y_true = train_multilabel(
            num_epochs,
            full_model,
            optimizer,
            criterion,
            scheduler,
            train_loader,
            val_loader,
            test_loader,
            device,
            print_every=True,
            writer = writer,
        )


        weight_dir = project_root / "WEIGHTS" / f"weights_troponin/FT_{config['data_name']}_{ckpt_name}"
        weight_dir.mkdir(parents=True, exist_ok=True)
        model_save_path = weight_dir / f"weights_fold_{fold}.pth"

        # Get the full state dict
        full_state_dict = full_model.state_dict()

        # Extract just the encoder weights (with 'encoder.' stripped)
        encoder_state_dict = {
            k.replace("encoder.", ""): v
            for k, v in full_state_dict.items()
            if k.startswith("encoder.")
        }

        # Save both the full model and the encoder separately
        torch.save({
            "full_model": full_state_dict,
            "encoder": encoder_state_dict
        }, model_save_path)


        #torch.save(linear_model.state_dict(), linear_save_path)    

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
        print('mean AUC over the folds, ', np.mean(Fold_mean_auc), flush = True)
        print('Std over the folds, ', np.std(Fold_mean_auc), flush = True)
        print('AUCs per classes, ', (Fold_mean_auc_class), flush = True)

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
        output_dir = project_root / "ROC" / "roc_results_ft_troponin" / f"auc_all_{config['data_name']}"
        os.makedirs(output_dir, exist_ok = True)
        save_fold_roc_metrics(
            fold_idx=fold_idx,
            All_probs=All_probs,
            All_targets=All_targets,
            n_classes=3,
            config=config,
            output_dir=output_dir
        )


        ############# do logistic regression troponin #############
        auc_mvo, auc_imh = logistic_regression_troponin(troponin_train_add, troponin_test, labels_train_add, labels_test)
        Fold_mean_auc_imh_trop.append(auc_imh)
        Fold_mean_auc_mvo_trop.append(auc_mvo)
        print(auc_per_class, flush = True)
        Fold_mean_auc_imh.append(auc_per_class[1])
        Fold_mean_auc_mvo.append(auc_per_class[0])
    
        print('IMH: trop and ours :', Fold_mean_auc_imh_trop, Fold_mean_auc_imh, flush = True)
        print('MVO: trop and ours :', Fold_mean_auc_mvo_trop, Fold_mean_auc_mvo, flush = True)


        ### collect test patient ids for later on 
        patient_test_ids.append(ids_test)

 
        # Create output directory
        output_dir_troponin = project_root / "AUC" / "auc_results_troponin"
        output_dir_troponin.mkdir(parents=True, exist_ok=True)

        # Build full file path with correct filename
        save_path = os.path.join(output_dir_troponin, f"auc_all_{config['data_name']}.npz")

        # Save results
        np.savez_compressed(
            save_path,
            mvo_trop=Fold_mean_auc_mvo_trop,
            imh_trop=Fold_mean_auc_imh_trop,
            mvo=Fold_mean_auc_mvo,
            imh=Fold_mean_auc_imh
        )


        writer.flush()

        

if __name__ == "__main__":
    config = parse()
    main(config)
