import os
import sys
import re
import csv
import logging
from datetime import datetime
from pathlib import Path
import umap
import yaml
import argparse
import numpy as np
import matplotlib.pyplot as plt
import wfdb
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_curve, auc as auc_sk
from scipy import stats
from helpers import ci_bounds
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
from ecg_data_500Hz import *
from engine_training import *
from models import load_encoder
from linear_probe_utils import features_dataloader



from sklearn.decomposition import PCA
import seaborn as sns
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.patches import Patch

# Define colormaps

soft_red = '#C62828'   # warm side (positive)
petrol = '#77B5A9'     # cool side (negative)

# Define your colors
colors = [petrol, '#ffffff', soft_red]  # diverging: cool → neutral → warm
cmap_name = 'petrol_softred'

# Create the colormap
custom_cmap = mcolors.LinearSegmentedColormap.from_list(cmap_name, colors, N=256)


def parse():
    parser = argparse.ArgumentParser("ECG downstream training")

    # parser.add_argument('--model_name',
    #                     default="ejepa_random",
    #                     type=str,
    #                     help='resume from checkpoint')

    parser.add_argument(
        "--ckpt_dir",
        default="../weights/ptbxl_stemi_non-stemi_normal_epoch100_cropa_5.pth",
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

def main(config):
    os.makedirs(config["output_dir"], exist_ok=True)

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
    data_path = '../DATA_250/training_data_250/'
    logging.info(f"Loading {config['dataset']} dataset...")
    print(f"Loading {config['dataset']} dataset...")




    ID_train = torch.load(os.path.join(data_path, "IDs_train.pt"), weights_only=False)
    waves_train = torch.load(os.path.join(data_path,  "ecgs_train.pt"))
    labels_train = torch.load(os.path.join(data_path, "mvo_train.pt"))

    binary_labels = []

    for raw_id in ID_train:
        if isinstance(raw_id, bytes):
            raw_id = raw_id.decode("utf-8")

        try:
            # assuming raw_id is something like "698_-0.3.pt"
            timing_str = raw_id.replace('.pt', '').split('_')[-1]
            timing_value = float(timing_str)
        except ValueError:
            raise ValueError(f"Could not convert ID '{raw_id}' to float.")

        # 1 if positive, 0 otherwise
        binary = torch.tensor([1, 1]) if 0 < timing_value < 6 else \
         torch.tensor([0, 0]) if timing_value < 0 else \
         torch.tensor([2, 2]) if 6 < timing_value < 24 else \
         torch.tensor([3, 3])
        binary_labels.append(binary)

    # Stack all tensors into one tensor [N, 2]
    binary_labels_tensor = torch.stack(binary_labels)
    # Update patients dict
    ID = [s.lstrip('0') for s in ID_train]


    # Get all unique patient IDs from IDs_train
    all_patient_ids = {s.split('_')[0].lstrip('0') for s in ID_train}


    SEED = 42  # Or any fixed number
    np.random.seed(SEED)
    # Assume args.data_percentage exists and is a float in (0, 1] 

    ### take only eight leads
    waves_train = np.concatenate(
        (waves_train[:, :2, :], waves_train[:, 6:, :]), axis=1
    )
    

    print('shape of training data after subsampling', waves_train.shape, flush = True)


    device = "cuda" if torch.cuda.is_available() else "cpu"

    logging.info(f"Loading encoder from {config['ckpt_dir']}...")
    print(f"Loading encoder from {config['ckpt_dir']}...")
    encoder, embed_dim = load_encoder(ckpt_dir=config["ckpt_dir"])
    encoder = encoder.to(device)

    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False


    dataset_with_labels = ECGDataset(waves_train, labels_train)

    all_labels = []
    all_features = []
    all_patients = []


    dataloader_with_labels = torch.utils.data.DataLoader(
        dataset_with_labels, batch_size=128, shuffle=False, num_workers=2
    )

    with torch.no_grad():
        for wave, target in dataloader_with_labels:
            print(target, flush = True)
            repr = encoder.representation(wave.to(device))  # (bs, dim)
            all_features.append(repr.cpu())
            all_labels.append(target[:, :])
    all_patients = np.array(ID)


    # Create embeddings folder
    save_dir = "embeddings"
    os.makedirs(save_dir, exist_ok=True)

    # Save everything into one file
    save_path = os.path.join(save_dir, "embeddings.pt")
    torch.save({
        "patients": all_patients,
        "labels": all_labels,
        "features": all_features
    }, save_path)

    print(f"Saved embeddings to {save_path}", flush = True)

 
if __name__ == "__main__":
    config = parse()
    main(config)