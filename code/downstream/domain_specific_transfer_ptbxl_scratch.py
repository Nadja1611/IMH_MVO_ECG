import yaml
import argparse
import numpy as np
import matplotlib.pyplot as plt
import sys, os
import logging  # Import the logging module
from datetime import datetime  # Import the datetime module
from pathlib import Path
import re
# Get the current working directory
current_dir = os.getcwd()
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(parent_dir)
from ecg_data_250Hz import *

from torch.utils.data import DataLoader
from models import load_encoder_not_pretrained
from linear_probe_utils import FinetuningPTBXL
import torch.nn as nn
from augmentation import *
import util.misc as misc
from engine_training import evaluate, train_one_epoch
from util.losses import build_loss_fn
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from util.optimizer import get_optimizer_from_config
from util.perf_metrics import build_metric_fn, is_best_metric
import torch
from utils_ptbxl_transfer import *
import time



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
        "--drop_path_rate", default=0.1, type=float
    )
    
    parser.add_argument(
        "--filter_ptbxl", default='stemi_non-stemi_normal_multilabel', type=str
    )
    parser.add_argument(
        "--output_dir",
        default="../weights_ptbxl_scratch/",
        type=str,
        metavar="PATH",
        help="output directory",
    )

    parser.add_argument("--dataset", default="ptbxl", type=str, help="dataset name")

    parser.add_argument(
        "--data_dir",
        default="/scratch/nadja/PTBXL/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/",
        type=str,
        help="dataset directory",
    )

    parser.add_argument(
        "--task", default="multilabel", type=str, help="downstream task"
    )

    parser.add_argument(
        "--lr", default=0.00001, type=float, help="downstream task"
    )

    parser.add_argument(
        "--batch_size", default=128, type=float, help="batch size specification"
    )
    parser.add_argument(
        "--weight_decay", default=0.05, type=float, help="weight decay"
    )

    

    # Use parse_known_args instead of parse_args
    args, unknown = parser.parse_known_args()

    with open(
        os.path.realpath(f"../configs/downstream/finetuning/finetuning_ptbxl.yaml"),
        "r",
    ) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    for k, v in vars(args).items():
        if v:
            config[k] = v

    return config


def main(config):
    ### make lists for train and val losses
    Loss_train, Loss_val = [], []

    ### make output dir for saving weights
    os.makedirs(config["output_dir"], exist_ok=True)

    current_time = datetime.now().strftime("%Y%m%d-%H%M%S")

    # Create log filename with current time
    log_filename = os.path.join(
        config["output_dir"],
        f"PTBXL_log_scratch_{config['lr']}_{config['filter_ptbxl']}_{current_time}.txt",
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


    task = config["task"]
    config["metric"]["task"] = task


    drop_rate = config['drop_path_rate']
    # Extract and sanitize data name
    data_name = 'PTBXL'

    ##############  define data augmentation. ###############
    aug = {
        "rand_augment": {
            "use": True,
            "kwargs": {
                "op_names": [
                    "shift",
                    "cutout",
                    "drop",
                    "flip",
                    "erase",
                    "sine",
                    "partial_sine",
                    "partial_white_noise",
                ],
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
    randaug_config = aug.get("rand_augment", {})
    use_randaug = randaug_config.get("use", False)
    if use_randaug:
        randaug_kwargs = randaug_config.get("kwargs", {})
        train_transforms.append(get_rand_augment_from_config(randaug_kwargs))
    test_transforms = get_transforms_from_config(aug["eval_transforms"])

    train_transforms = Compose(train_transforms + [ToTensor()])
    test_transforms = Compose(test_transforms + [ToTensor()])
    ##############  end transforms  ###############



    # load dataset
    logging.info(f"Loading {config['dataset']} dataset...")
    print(f"Loading {config['dataset']} dataset...")
    waves_train, waves_test, labels_train, labels_test = waves_from_config(config)

    ### filter the dataset by classes
    if config['filter_ptbxl'] == 'stemi_non-stemi':
        waves_train, labels_train = filter_stemi_vs_nonstemi(waves_train, labels_train)
        waves_test, labels_test = filter_stemi_vs_nonstemi(waves_test, labels_test)
    if config['filter_ptbxl'] == 'all': 
        waves_train, labels_train = (waves_train, labels_train)
        waves_test, labels_test = (waves_test, labels_test)
    if config['filter_ptbxl'] == 'stemi_non-stemi_normal_multilabel': 
        waves_train, labels_train = filter_multilabel_stemi_nonstemi_normal(waves_train, labels_train)
        waves_test, labels_test = filter_multilabel_stemi_nonstemi_normal(waves_test, labels_test)
    if config['filter_ptbxl'] == 'stemi_non-stemi_normal':   
        waves_train, labels_train = filter_mi_sttc_normal_only(waves_train, labels_train)
        waves_test, labels_test = filter_mi_sttc_normal_only(waves_test, labels_test)


    ###### a few checks of data ##########
    print(labels_test, flush = True)
    print('mean ', waves_train[0][0].mean(), flush = True)
    print('shape ', waves_train.shape, flush = True)
    print(labels_test.shape, flush = True)
    print(np.unique(len(labels_train)), flush=True)
    #######################################



    if task == "multilabel":
        _, n_labels = labels_train.shape
        config["metric"]["num_labels"] = n_labels
        print(f"Number of labels: {n_labels}", flush = True)
        n = n_labels

    ##########3###### create ecg datasets ################
    train_dataset = ECGDataset(waves_train, labels_train, train_transforms)
    test_dataset = ECGDataset(waves_test, labels_test, test_transforms)
    data_loader_train = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["dataloader"]["num_workers"],
    )
    data_loader_test = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["dataloader"]["num_workers"],
    )


    ######## specify training settings #############
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Loading encoder from scratch...")
    encoder, embed_dim = load_encoder_not_pretrained()
    encoder = encoder.to(device)
    model = FinetuningPTBXL(encoder, encoder_dim=embed_dim, num_labels=n).to(
        device
    )
    lr = config['lr']
    print('learning rate is ', lr, flush = True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=config["weight_decay"],
    )

    loss_scaler = NativeScaler()
    criterion = (
        nn.BCEWithLogitsLoss()
        if config["task"] == "multilabel"
        else nn.CrossEntropyLoss()
    )
    output_act = nn.Sigmoid() if config["task"] == "multilabel" else nn.Softmax(dim=-1)
    best_loss = float("inf")

    metric_fn, best_metrics = build_metric_fn(config["metric"])
    metric_fn.to(device)
    ### -----------------------------------#######

    # Start training
    start_time = time.time()
    use_amp = True

    output_dir = config["output_dir"]
    log_writer = None

    for epoch in range(100):
        ########### training step #########
        train_stats = train_one_epoch(
            model,
            criterion,
            data_loader_train,
            optimizer,
            device,
            epoch,
            loss_scaler,
            log_writer,
            config["train"],
            use_amp=use_amp,
        )
        #### append training loss 
        Loss_train.append(train_stats['loss'])
        
        #### validation step 
        (
        valid_stats, metrics
        ) = evaluate(
            model,
            criterion,
            data_loader_test,
            device,
            metric_fn,
            output_act,
            use_amp=use_amp,
        )

        ### append validation loss 
        Loss_val.append(valid_stats["loss"])

        #### plot losses #####
        plt.plot(Loss_train, label = 'training loss')
        plt.plot(Loss_val, label = 'validation loss')
        plt.legend()
        plt.savefig(f"{config['output_dir']}/ptbxl_multilabel_subset_{config['filter_ptbxl']}_scratch_lr_{config['lr']}.png")
        plt.close()

        # Log epoch metrics
        logging.info(f"Epoch: {epoch}")
        logging.info(f"Training Loss: {train_stats['loss']:.4f}")
        logging.info(f"Validation Loss: {valid_stats['loss']:.4f}")

        print(f"Epoch: {epoch}")
        print(f"Training Loss: {train_stats['loss']:.4f}")
        print(f"Validation Loss: {valid_stats['loss']:.4f}")


        for metric_name, metric_class in metric_fn.items():
            curr_metric = metrics[metric_name]

            # Convert NumPy array or Tensor with one element to float
            if isinstance(curr_metric, (np.ndarray, torch.Tensor)):
                if curr_metric.size == 1:
                    curr_metric = float(curr_metric)
                else:
                    logging.info(f"{metric_name}: {curr_metric}")
                    continue  # Skip non-scalar values

            logging.info(f"{metric_name}: {curr_metric:.3f}")
            print(f"{metric_name}: {curr_metric:.3f}")



            if is_best_metric(metric_class, best_metrics[metric_name], curr_metric):
                best_metrics[metric_name] = curr_metric

            logging.info(f"Best {metric_name}: {best_metrics[metric_name]:.3f}")
            print(f"Best {metric_name}: {best_metrics[metric_name]:.3f}")


        print(
            "========================================================================================"
        )
        model.to("cpu")
        torch.save(
            {
                "encoder": model.encoder.state_dict(),
                "epoch": epoch,
            },
            f"{config['output_dir']}/ptbxl_multilabel_subset_{config['filter_ptbxl']}_scratch_{epoch + 1}.pth",
        )
        model.to("cuda")


if __name__ == "__main__":
    config = parse()

    main(config)
