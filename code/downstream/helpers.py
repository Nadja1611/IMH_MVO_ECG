import numpy as np
from scipy import stats
import csv 
import os
from sklearn.metrics import roc_auc_score, roc_curve, auc as auc_sk
from sklearn.linear_model import LogisticRegression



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



def save_metrics_to_csv(
    fold,
    Fold_mean_acc,
    Fold_mean_auc,
    Fold_mean_auprc,
    Fold_mean_f1,
    Fold_mean_precision,
    Fold_mean_recall,
    Fold_mean_auc_class,
    csv_path,
    ci_bounds
):
    """
    Berechnet Konfidenzintervalle, mittelt die Metriken und speichert sie in eine CSV-Datei.

    Parameter
    ---------
    fold : int
        Aktueller Schritt / Fold-Nummer.
    Fold_mean_acc, Fold_mean_auc, Fold_mean_auprc, Fold_mean_f1, Fold_mean_precision, Fold_mean_recall : list[float]
        Listen mit Metrikwerten für jeden Fold.
    Fold_mean_auc_class : list[list[float]]
        Per-Klasse-AUC-Werte für jeden Fold.
    csv_path : str
        Pfad zur CSV-Datei.
    ci_bounds : callable
        Funktion zur Berechnung der Konfidenzintervalle (low, high) aus einer Liste von Werten.
    """

    # Compute confidence intervals for overall metrics
    lower_auc, upper_auc = ci_bounds(Fold_mean_auc)
    lower_f1, upper_f1 = ci_bounds(Fold_mean_f1)
    lower_auprc, upper_auprc = ci_bounds(Fold_mean_auprc)
    lower_acc, upper_acc = ci_bounds(Fold_mean_acc)

    # Per-class AUC mean + CI
    per_class_auc = np.mean(np.array(Fold_mean_auc_class), axis=0)
    per_class_auc_ci_lows = []
    per_class_auc_ci_highs = []

    for i in range(len(per_class_auc)):
        per_class_values = [fold_vals[i] for fold_vals in Fold_mean_auc_class if len(fold_vals) > i]
        if len(per_class_values) >= 2:
            low, high = ci_bounds(per_class_values)
        else:
            low, high = np.nan, np.nan
        per_class_auc_ci_lows.append(low)
        per_class_auc_ci_highs.append(high)

    # ---- Save to CSV ----
    write_header = not os.path.exists(csv_path)

    with open(csv_path, mode='a', newline='') as f:
        writer_csv = csv.writer(f)

        if write_header:
            header = [
                "Step", "Accuracy", "AUC", "AUPRC", "F1", "Precision", "Recall",
                "CI_AUC_low", "CI_AUC_high", "CI_AUPRC_low", "CI_AUPRC_high",
                "CI_F1_low", "CI_F1_high", "CI_ACC_low", "CI_ACC_high"
            ]
            header += [f"AUC_class_{i}" for i in range(len(per_class_auc))]
            header += [f"CI_AUC_class_{i}_low" for i in range(len(per_class_auc))]
            header += [f"CI_AUC_class_{i}_high" for i in range(len(per_class_auc))]
            writer_csv.writerow(header)

        row = [
            fold,
            np.mean(Fold_mean_acc),
            np.mean(Fold_mean_auc),
            np.mean(Fold_mean_auprc),
            np.mean(Fold_mean_f1),
            np.mean(Fold_mean_precision),
            np.mean(Fold_mean_recall),
            lower_auc,
            upper_auc,
            lower_auprc,
            upper_auprc,
            lower_f1,
            upper_f1,
            lower_acc,
            upper_acc
        ]
        row += list(per_class_auc)
        row += per_class_auc_ci_lows
        row += per_class_auc_ci_highs
        writer_csv.writerow(row)


def save_metrics_to_csv_regression(
    fold,
    Fold_mean_r2,
    Fold_mean_pearson,
    Fold_mean_ccc,
    Fold_mean_rmse,
    Fold_mean_mae,
    csv_path,
    ci_bounds
):
    """
    Berechnet Konfidenzintervalle, mittelt die Regressionsmetriken und speichert sie in eine CSV-Datei.

    Parameter
    ---------
    fold : int
        Aktueller Schritt / Fold-Nummer.
    Fold_mean_r2, Fold_mean_pearson, Fold_mean_ccc, Fold_mean_rmse, Fold_mean_mae : list[float]
        Listen mit Metrikwerten für jeden Fold.
    csv_path : str
        Pfad zur CSV-Datei.
    ci_bounds : callable
        Funktion zur Berechnung der Konfidenzintervalle (low, high) aus einer Liste von Werten.
    """

    # Compute confidence intervals
    lower_r2, upper_r2 = ci_bounds(Fold_mean_r2)
    lower_pearson, upper_pearson = ci_bounds(Fold_mean_pearson)
    lower_ccc, upper_ccc = ci_bounds(Fold_mean_ccc)
    lower_rmse, upper_rmse = ci_bounds(Fold_mean_rmse)
    lower_mae, upper_mae = ci_bounds(Fold_mean_mae)

    # ---- Save to CSV ----
    write_header = not os.path.exists(csv_path)

    with open(csv_path, mode='a', newline='') as f:
        writer_csv = csv.writer(f)

        if write_header:
            header = [
                "Step", 
                "R2", "Pearson_r", "CCC", "RMSE", "MAE",
                "CI_R2_low", "CI_R2_high",
                "CI_Pearson_low", "CI_Pearson_high",
                "CI_CCC_low", "CI_CCC_high",
                "CI_RMSE_low", "CI_RMSE_high",
                "CI_MAE_low", "CI_MAE_high"
            ]
            writer_csv.writerow(header)

        row = [
            fold,
            np.mean(Fold_mean_r2),
            np.mean(Fold_mean_pearson),
            np.mean(Fold_mean_ccc),
            np.mean(Fold_mean_rmse),
            np.mean(Fold_mean_mae),
            lower_r2, upper_r2,
            lower_pearson, upper_pearson,
            lower_ccc, upper_ccc,
            lower_rmse, upper_rmse,
            lower_mae, upper_mae
        ]
        writer_csv.writerow(row)


def save_fold_roc_metrics(fold_idx, All_probs, All_targets, n_classes, config, output_dir):
    """
    Saves per-class ROC curves and AUCs for a given fold.

    Parameters
    ----------
    fold_idx : int
        The index of the current fold (outer loop).
    All_probs : list[np.ndarray]
        List of probability arrays (samples x classes) for each run inside the fold.
    All_targets : list[np.ndarray]
        List of one-hot encoded ground truth arrays (samples x classes).
    n_classes : int
        Number of classes.
    config : dict
        Configuration dict (used for naming output files).
    output_dir : str
        Directory where results will be saved.
    """

    mean_fpr = np.linspace(0, 1, 100)

    # Store interpolated TPRs and AUCs for each class
    tpr_folds = [[] for _ in range(n_classes)]
    auc_folds = [[] for _ in range(n_classes)]

    # Compute ROC per class for each run inside the fold
    for probs, targets in zip(All_probs, All_targets):
        for i, idx in enumerate(range(n_classes)):  
            fpr, tpr, _ = roc_curve(targets[:, idx], probs[:, idx])
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tpr_folds[i].append(interp_tpr)
            auc_score = auc_sk(fpr, tpr)
            auc_folds[i].append(auc_score)

    # Save raw per-fold results
    save_path = os.path.join(output_dir, f"roc_fold_{fold_idx}.npz")
    np.savez(
        save_path,
        mean_fpr=mean_fpr,
        tpr_folds=tpr_folds,  # list of arrays per class
        auc_folds=auc_folds   # list of floats per class
    )

    print(f"[Fold {fold_idx}] Saved ROC metrics to {save_path}", flush=True)  


def normalize_train(x):
    x_np = x if isinstance(x, np.ndarray) else x.cpu().numpy()
    mean = np.mean(x_np, axis=0, keepdims=True)
    std = np.std(x_np, axis=0, keepdims=True)
    x_norm = (x_np - mean) / std
    return x_norm, mean, std

def normalize_test(x, mean, std):
    return (x - mean) / std

def logistic_regression_troponin(troponin_train, troponin_test, labels_train, labels_test):
        ### perform logistic regression for troponin estimation
        X_train_norm, mean_troponin, std_troponin = normalize_train(troponin_train.reshape(-1,1))
        # Normalize test using train mean/std
        X_test_norm = normalize_test(troponin_test.reshape(-1,1), mean_troponin, std_troponin)
        ## Define labels for trianing and testing for classes MVO and IMH
        y_mvo_train = labels_train[:,0]
        y_imh_train = labels_train[:,1]
        y_mvo_test = labels_test[:,0]
        y_imh_test = labels_test[:,1]

        ## dfefine logistic regression model for IMH
        model = LogisticRegression()
        model.fit(X_train_norm, y_imh_train)
        print("Intercept trop alone imh:", model.intercept_, flush = True)
        print("Coefficients trop alone imh:", model.coef_, flush = True)
        # ROC Curve
        pred_log_imh = model.predict_proba(X_test_norm)[:, 1]
        auc_imh = roc_auc_score(y_imh_test, pred_log_imh)


        # Fit logistic regression model MVO
        model_mvo = LogisticRegression()
        model_mvo.fit(X_train_norm, y_mvo_train)
        print("Intercept trop and ecg mvo:", model_mvo.intercept_, flush = True)
        print("Coefficients trop and ecg mvo:", model_mvo.coef_, flush = True)
        # ROC Curve
        pred_log_mvo = model_mvo.predict_proba(X_test_norm)[:, 1]
        auc_mvo = roc_auc_score(y_mvo_test, pred_log_mvo)

        return auc_mvo, auc_imh

