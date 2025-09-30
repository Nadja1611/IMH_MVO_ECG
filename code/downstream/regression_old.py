import yaml
import argparse
import wfdb
import numpy as np
import matplotlib.pyplot as plt
import sys, os
import logging  # Import the logging module
from datetime import datetime  # Import the datetime module
from pathlib import Path
import re
from torch.utils.tensorboard import SummaryWriter
from collections import defaultdict
import csv
from scipy.stats import linregress, stats

# Get the current working directory
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(parent_dir)
from ecg_data_500Hz import *
from engine_training import bootstrap_split, crossval_split
from timm.scheduler import CosineLRScheduler
from ecg_data_500Hz import ECGDataset
from torch.utils.data import DataLoader
from models import load_encoder
from linear_probe_utils import (
    features_dataloader,
    train_multilabel,
    LinearClassifier,
    SimpleLinearRegression, train_regression
)
import torch.optim as optim
import torch.nn as nn
import re

def confidence_interval(data, confidence=0.95):
    a = np.array(data)
    n = len(a)
    mean = np.mean(a)
    se = stats.sem(a)  # Standard error of the mean
    h = se * stats.t.ppf((1 + confidence) / 2., n-1)  # Margin of error
    return mean, h




def parse():
    parser = argparse.ArgumentParser("ECG downstream training")

    # parser.add_argument('--model_name',
    #                     default="ejepa_random",
    #                     type=str,
    #                     help='resume from checkpoint')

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
        "--data_mvo",
        default="",  # "/mount/ecg/cpsc_2018/"
        type=str,
        help="dataset mvo directory",
    )
    parser.add_argument(
        "--dropout",
        default=0.0,  # "/mount/ecg/cpsc_2018/"
        type=float,
        help=0.0,
    )

    parser.add_argument("--dataset", default="ptbxl", type=str, help="dataset name")

    parser.add_argument(
        "--data_dir",
        default="/mount/ecg/ptb-xl-1.0.3/",  # "/mount/ecg/cpsc_2018/"
        type=str,
        help="dataset directory",
    )

    parser.add_argument(
        "--task", default="multilabel", type=str, help="downstream task"
    )

    parser.add_argument(
        "--data_percentage",
        default=1.0,
        type=float,
        help="data percentage (from 0 to 1) to use in few-shot learning",
    )

    parser.add_argument(
        "--lr",
        default=0.001,
        type=float,
        help="learning rate",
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
from scipy import stats

def ci_bounds(data, confidence=0.95):
    """
    Compute the confidence interval bounds for a given data array.
    
    Parameters:
        data (array-like): Input data.
        confidence (float): Confidence level, default is 0.95.
    
    Returns:
        lower_bound (float): Lower bound of the confidence interval.
        upper_bound (float): Upper bound of the confidence interval.
    """
    data = np.array(data)
    n = len(data)
    mean = np.mean(data)
    sem = stats.sem(data)
    margin = sem * stats.t.ppf((1 + confidence) / 2., n - 1)
    return mean - margin, mean + margin 

def main(config):
    os.makedirs(config["output_dir"], exist_ok=True)
    project_root = Path(__file__).resolve().parents[2]

    data_path = project_root / "data" / "DATA_250_old" / "training_data_250"

    current_time = datetime.now().strftime("%Y%m%d-%H%M%S")

    # Create log filename with current time
    ckpt_name = os.path.splitext(os.path.basename(config["ckpt_dir"]))[0]
    log_filename = os.path.join(
        config["output_dir"],
        f"log_{ckpt_name}_{config['task']}_{config['dataset']}_{current_time}.txt",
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


    seed = 0
    torch.manual_seed(seed)
    np.random.seed(seed)
    logging.info(f"Loading {config['dataset']} dataset...")
    print(f"Loading {config['dataset']} dataset...")



        # Initialize TensorBoard writer
    hparams = {
        'data_percentage': config['data_percentage']
        }









    # waves_train, waves_test, labels_train, labels_test = waves_from_config(config)
    list_of_folders = os.listdir(data_path)

    list_of_folders = [f for f in os.listdir(data_path) if f != ".DS_Store"]
    All_probs, All_targets = [], []
    is_all = None
    mvo_all = None
    ids_all = None
    is_all = None


    # waves_train, waves_test, labels_train, labels_test = waves_from_config(config)
    acc_all, auc_all, auprc_all, f1_all, f1_ours_all, auc_ours_all, recall_all, precision_all, hamming_all = [],[], [], [], [], [], [], [], []
    # Initialize per-class metric storage

    ACC, AUC, All_probs, All_targets = [], [], [], []
    fold = 0
    is_all = None
    mvo_all = None
    ids_all = None
    is_all = None

    ID = torch.load(os.path.join(data_path, "IDs_train.pt"), weights_only=False)
    print(ID[:10])
    waves = torch.load(os.path.join(data_path,  "ecgs_train.pt"))
    labels = torch.load(os.path.join(data_path,  "IS_size_train.pt"), weights_only=False)
    imhs = torch.load(os.path.join(data_path,  "mvo_train.pt"), weights_only=False)
    # Convert labels to a list if it's not already

    # Ensure labels is a list or tensor
    if isinstance(labels, torch.Tensor):
        labels = labels.tolist()

    # Step 1: Filter indices where label is not None and > 0
    valid_indices = [i for i, l in enumerate(labels) if l is not None and l > 0]

    # Step 2: Filter all arrays accordingly
    ID = ID[valid_indices]
    waves = waves[valid_indices]
    imhs = imhs[valid_indices]
    labels = [labels[i] * 100 for i in valid_indices]

    # Convert labels back to tensor
    labels = torch.tensor(labels, dtype=torch.float32)

    # Create a boolean mask: label must not be None and must be > 0
    valid_mask = [label is not None and label > 0 for label in labels]

    # Apply mask to filter all three tensors/lists
    ID = [id_ for id_, valid in zip(ID, valid_mask) if valid]
    waves = waves[valid_mask]
    mvos = imhs[valid_mask][:,0:1]
    imhs = imhs[valid_mask][:,1:2]
    labels= [label for label, valid in zip(labels, valid_mask) if valid]

    # Optional: convert labels to tensor again
    labels = torch.tensor(labels, dtype=torch.float32)
    imhs = torch.tensor(imhs, dtype = torch.float32)
    mvos = torch.tensor(mvos, dtype = torch.float32)
       
    print('lab ,', labels[:10], imhs[:10], mvos[:10], flush = True)
    print(ID[:10], flush = True)

    print(f"Loaded {len(ID)} samples", flush = True)

    # Update patients dict
    patients = defaultdict(list)
    for i, fname in enumerate(ID):
        pid, time_str = fname.replace('.pt', '').split('_')
        label = labels[i]
        imh = imhs[i]
        mvo = mvos[i]
        time_val = float(time_str)
        patients[pid].append((fname, time_val, label, imh))

    print(len(patients), flush = True)    
    train_candidates = [
        pid for pid, files in patients.items()
        if any(t > 0 for _, t, _, _ in files)
    ]
    
    print('train cand ', len(train_candidates), flush = True)    



    #bootstrap_splits = bootstrap_split(patients,  num_iterations=500)
    bootstrap_splits = crossval_split(patients)

    MAEs = []
    MSEs = []
    R2s = []
    Pearsons = []
   
    OUT, IMH, GT, MVO  = [], [], [], []

    for i, (train_files, val_files, test_files) in enumerate(bootstrap_splits):
        step = i
        Probs, Targets = [], []
        # Extract patient IDs
        print('files in testing, ', test_files, flush = True)
        print('files in training, ', train_files, flush = True)
        train_ids = {f.split('_')[0] for f in train_files}
        val_ids = {f.split('_')[0] for f in val_files}
        test_ids = {f.split('_')[0] for f in test_files}

        # Check for overlaps
        train_test_overlap = train_ids & test_ids
        val_test_overlap = val_ids & test_ids
        train_val_overlap = train_ids & val_ids  # Optional check

        if train_test_overlap:
            print(f"[Iteration {i}] 🚨 Train-Test Leakage: {train_test_overlap}")
        if val_test_overlap:
            print(f"[Iteration {i}] 🚨 Val-Test Leakage: {val_test_overlap}")
        if train_val_overlap:
            print(f"[Iteration {i}] ⚠️  Train-Val Overlap (normal if not explicitly split): {train_val_overlap}")

        train_ids = set(bootstrap_splits[i][0])
        val_ids   = set(bootstrap_splits[i][1])
        test_ids  = set(bootstrap_splits[i][2])
        # Map IDs to indices
        train_idx = [i for i, ecg_id in enumerate(ID) if ecg_id in train_ids]
        val_idx   = [i for i, ecg_id in enumerate(ID) if ecg_id in val_ids]
        test_idx  = [i for i, ecg_id in enumerate(ID) if ecg_id in test_ids]



        waves_train = waves[train_idx]
        waves_val = waves[val_idx]
        waves_test = waves[test_idx]
        labels_train = labels[train_idx]
        labels_val = labels[val_idx]
        labels_test = labels[test_idx]
        imhs_train = imhs[train_idx]
        imhs_val = imhs[val_idx]
        imhs_test = imhs[test_idx]
        mvos_train = mvos[train_idx]
        mvos_val = mvos[val_idx]
        mvos_test = mvos[test_idx]

        print(len(labels_test), flush = True)

        SEED = 42  # Or any fixed number
        np.random.seed(SEED)
        # Assume args.data_percentage exists and is a float in (0, 1]
        if config['data_percentage'] < 1.0:
            train_size = int(len(waves_train) * config['data_percentage'])
            val_size = int(len(waves_val) * config['data_percentage'])

            indices_train = np.random.permutation(len(waves_train))[:train_size]
            indices_val = np.random.permutation(len(waves_val))[:val_size]

            waves_train = waves_train[indices_train]
            labels_train = labels_train[indices_train]
            imhs_train = imhs_train[indices_train]
            mvos_train = mvos_train[indices_train]

            waves_val = waves_val[indices_val]
            labels_val = labels_val[indices_val]
            imhs_val = imhs_val[indices_val]
            mvos_val = mvos_val[indices_val]



        ### take only eight leads
        waves_train = np.concatenate(
            (waves_train[:, :2, :], waves_train[:, 6:, :]), axis=1
        )
        waves_val = np.concatenate((waves_val[:, :2, :], waves_val[:, 6:, :]), axis=1)
        waves_test = np.concatenate(
            (waves_test[:, :2, :], waves_test[:, 6:, :]), axis=1
        )
        print('shape of training data after subsampling', waves_train.shape, flush = True)
        print('task is ', config['task'], flush = True)


        device = "cuda" if torch.cuda.is_available() else "cpu"

        logging.info(f"Loading encoder from {config['ckpt_dir']}...")
        print(f"Loading encoder from {config['ckpt_dir']}...")
        encoder, embed_dim = load_encoder(ckpt_dir=config["ckpt_dir"])
        encoder = encoder.to(device)

        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad = False

        data_percentage = config["data_percentage"]
        n_trial = 1 if data_percentage == 1.0 else 3
        # Initialize empty lists before training loop


        logging.info(f"Start training...")
        print(f"Start training...")
        for n in range(n_trial):
            num_samples = len(waves_train)


            num_workers = config["dataloader"]["num_workers"]


        print('shape after subsampling, ', waves_train.shape, flush = True)
            


        device = "cuda" if torch.cuda.is_available() else "cpu"

        logging.info(f"Loading encoder from {config['ckpt_dir']}...")
        print(f"Loading encoder from {config['ckpt_dir']}...")
        encoder, embed_dim = load_encoder(ckpt_dir=config["ckpt_dir"])
        encoder = encoder.to(device)

        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad = False

        data_percentage = config["data_percentage"]
        n_trial = 1 if data_percentage == 1 else 3

        logging.info(f"Start training...")
        print(f"Start training...")
        for n in range(n_trial):
            num_samples = len(waves_train)


            num_workers = config["dataloader"]["num_workers"]
            train_dataset = ECGDataset(waves_train, labels_train, regression = True)
            val_dataset = ECGDataset(waves_val, labels_val, regression = True)
            test_dataset = ECGDataset(waves_test, labels_test, regression = True)


            train_loader = DataLoader(
                train_dataset, batch_size=32, shuffle=True, num_workers=num_workers
            )
            val_loader = DataLoader(
                val_dataset, batch_size=32, shuffle=False, num_workers=num_workers
            )
            test_loader = DataLoader(
                test_dataset, batch_size=32, shuffle=False, num_workers=num_workers
            )

            bs = config["dataloader"]["batch_size"]
            print('the batch size is ', bs, flush = True)
            train_loader_linear = features_dataloader(
                encoder, train_loader, batch_size=bs, shuffle=True, device=device
            )
            val_loader_linear = features_dataloader(
                encoder, val_loader, batch_size=bs, shuffle=True, device=device
            )
            test_loader_linear = features_dataloader(
                encoder, test_loader, batch_size=bs, shuffle=False, device=device
            )

            num_epochs = config["train"]["epochs"]
            num_epochs = 50
            #lr = config["train"]["lr"]
            lr = config['lr']
            print('learning rate', lr, flush = True)
            criterion = nn.MSELoss()
      
            
            linear_model = SimpleLinearRegression(embed_dim).to(device)
            optimizer = optim.AdamW(linear_model.parameters(), lr=lr)
            iterations_per_epoch = len(train_loader_linear)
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

            if config['task'] == 'regression':
                    mse, rmse, mae, r2, pearson_r, all_outputs, all_labels = train_regression(
                    num_epochs,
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
            # Accumulate results
            GT.extend(all_labels.tolist())
            OUT.extend(all_outputs.tolist())
            IMH.extend(imhs_test.tolist())
            MVO.extend(mvos_test.tolist())

            # Convert to flattened NumPy arrays
            gt = np.array(GT).flatten()
            preds = np.array(OUT).flatten()
            imhs_test = np.array(IMH).flatten()
            mvos_test = np.array(MVO).flatten()

            # Check that all arrays are the same length
            print('shapes, ', imhs_test.shape, gt.shape, flush=True)
            assert gt.shape == preds.shape == imhs_test.shape, "Mismatched array lengths!"

            MSEs.append(rmse)
            MAEs.append(mae)
            R2s.append(r2)
            Pearsons.append(pearson_r)  # Added Pearson
            logging.info(f"Trial {n + 1}: R2: {r2:.3f}, MAE: {mae:.3f}, Pearson's r: {pearson_r:.3f}")
            print(f"Trial {n + 1}: R2: {r2:.3f}, MAE: {mae:.3f}, Pearson's r: {pearson_r:.3f}")
            print('the length of the list and values are , ', len(MSEs), MSEs, R2s, Pearsons, flush = True)
            mean_mse = np.mean(MSEs)
            std_mse = np.std(MSEs)
            mean_mae = np.mean(MAEs)
            std_mae = np.std(MAEs)
            mean_r2 = np.mean(R2s)
            std_r2 = np.std(R2s)
            mean_pearson = np.mean(Pearsons)  # Mean Pearson
            std_pearson = np.std(Pearsons)    # Std Pearson

            # Calculate mean and CI for each metric
            mean_mse, ci_mse = confidence_interval(MSEs)
            mean_mae, ci_mae = confidence_interval(MAEs)
            mean_r2, ci_r2 = confidence_interval(R2s)
            mean_pearson, ci_pearson = confidence_interval(Pearsons)

            logging.info(f"Mean MSE: {mean_mse:.3f} ± {ci_mse:.3f}, MAE: {mean_mae:.3f} ± {ci_mae:.3f}, R²: {mean_r2:.3f} ± {ci_r2:.3f}, Pearson's r: {mean_pearson:.3f} ± {ci_pearson:.3f}")
            print(f"Mean MSE: {mean_mse:.3f} ± {ci_mse:.3f}, MAE: {mean_mae:.3f} ± {ci_mae:.3f}, R²: {mean_r2:.3f} ± {ci_r2:.3f}, Pearson's r: {mean_pearson:.3f} ± {ci_pearson:.3f}")




            # Set LaTeX-like style without real LaTeX
            plt.rcParams.update({
                'font.family': 'serif',
                'mathtext.fontset': 'cm',  # Computer Modern
                'axes.labelsize': 24,
                'xtick.labelsize': 24,
                'ytick.labelsize': 24,
                'legend.fontsize': 24,
                'text.usetex': False  # Important: keep False
            })

            # Fit regression line
            slope, intercept, r_value, p_value, std_err = linregress(gt, preds)
            line = slope * gt + intercept

            # Axis limits
            x_min, x_max = gt.min(), gt.max()
            y_min, y_max = preds.min(), preds.max()
            x_margin = 0.15 * (x_max - x_min)
            y_margin = 0.15 * (y_max - y_min)
            x_lim = (-5,65)
            y_lim = (-5, 65)

            soft_red = '#C62828'    # softer and warmer red (less dark than #A10000)
            tan = '#C9A02B'    # stronger, deeper tan with mustard hue
            petrol = '#77B5A9'     # remains unchanged (MVO-/IMH-)


            # Prepare figure
            plt.figure(figsize=(7, 7))

            # Masks for combinations
            mask_mvo1_imh1 = (mvos_test == 1) & (imhs_test == 1)
            mask_mvo1_imh0 = (mvos_test == 1) & (imhs_test == 0)
            mask_mvo0_imh0 = (mvos_test == 0) & (imhs_test == 0)

            # Scatter plots
            plt.scatter(gt[mask_mvo1_imh1], preds[mask_mvo1_imh1], alpha=0.6, label='MVO$^+$/IMH$^+$', color=soft_red)
            plt.scatter(gt[mask_mvo1_imh0], preds[mask_mvo1_imh0], alpha=0.6, label='MVO$^+$/IMH$^-$', color=tan)
            plt.scatter(gt[mask_mvo0_imh0], preds[mask_mvo0_imh0], alpha=0.6, label='MVO$^-$/IMH$^-$', color=petrol)

            # Regression and ideal line
            plt.plot(gt, line, color='black', linestyle='-', linewidth=2)
            plt.plot([gt.min(), gt.max()], [gt.min(), gt.max()], 'k--', linewidth=2)

            # Labels with LaTeX-style formatting
            plt.xlabel(r'True Infarct Volume [% LV]',fontsize=22)
            plt.ylabel(r'Predicted Infarct Volume [% LV]',fontsize=22)
            plt.xlim(x_lim)
            plt.ylim(y_lim)
            plt.legend()
            if 'stemi' in ckpt_name:
                plt.title('Linear Probing', fontsize = 24)
            else:
                plt.title('Linear Probing', fontsize = 24)
            # Pearson's r annotation
            x_pos = x_lim[1] - 0.02 * (x_lim[1] - x_lim[0])
            y_pos = y_lim[0] + 0.02 * (y_lim[1] - y_lim[0])
            plt.text(x_pos, y_pos, rf'$r = {mean_pearson:.2f}$',
                    ha='right', va='bottom', fontsize=24,
                    bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))

            # Final layout
            plt.grid(True)

            plt.tight_layout()

            # Save
            plt.savefig(f'Lin_prob_regression_all_BL_colored_by_MVO_IMH_combined_{ckpt_name}.png')
            plt.savefig(f'Lin_prob_regression_all_BL_colored_by_MVO_IMH_combined_{ckpt_name}.svg')
            plt.close()


 
    # Log epoch metrics

if __name__ == "__main__":
    config = parse()

    main(config)
