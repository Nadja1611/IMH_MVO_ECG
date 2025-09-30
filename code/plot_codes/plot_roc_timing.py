import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d
from matplotlib.patches import Polygon

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.labelsize': 22,
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
    'legend.fontsize': 24,
    'figure.figsize': (30,5),
    'text.usetex': False
})



# Dunklere Farben für ours
color_mvo_resnet = '#C62828'     # Dark Red
color_imh_resnet = '#77B5A9'
# Hellere Varianten für ours
color_mvo_ours = '#C62828'       # Dark Red
color_imh_ours = '#77B5A9'      # Dunkler Petrol

# Zeitintervalle & Titel
intervals = ["before", "0-12", "12-36", "36-120"]
titles = [
    "before PCI",
    "0-12h after PCI",
    "12-36h after PCI",
    "36-120h after PCI"
]

methods = {
    "ours": "../downstream/ROC/roc_results_ft_timings_subsets/auc_all_{}",
    "ResNet-50": "../downstream/ROC/roc_results_resnet_timings_subsets/auc_all_{}"
}

classes = ["MVO", "IMH"]
mean_fpr = np.linspace(0, 1, 100)


def load_and_compute_mean_std(folder_path, class_idx):
    files = sorted([f for f in os.listdir(folder_path) if f.endswith(".npz")])
    tprs, aucs = [], []
    for f in files:
        data = np.load(os.path.join(folder_path, f))
        tpr_folds = data['tpr_folds'][class_idx]
        auc_folds = data['auc_folds'][class_idx]
        tprs.append(np.array(tpr_folds))
        aucs.append(np.array(auc_folds))
    tprs = np.concatenate(tprs, axis=0)
    mean_tpr = np.mean(tprs, axis=0)
    std_tpr = np.std(tprs, axis=0)

    # Glätten
    mean_tpr = gaussian_filter1d(mean_tpr, sigma=2)
    std_tpr = gaussian_filter1d(std_tpr, sigma=2)

    mean_auc = np.mean(np.concatenate(aucs))
    std_auc = np.std(np.concatenate(aucs))
    return mean_tpr, std_tpr, mean_auc, std_auc


# --- Subplots ---
fig, axes = plt.subplots(1, 4, figsize=(30, 8), sharey=True)
plt.subplots_adjust(top=0.82, wspace=0.25)

auc_info_all = {}

for ax, interval, title in zip(axes, intervals, titles):
    auc_info = {cls: {} for cls in classes}
    for cls_idx, cls_name in enumerate(classes):
        for method, folder_template in methods.items():
            folder = folder_template.format(interval)
            mean_tpr, std_tpr, mean_auc, std_auc = load_and_compute_mean_std(folder, cls_idx)
            linestyle = '-' if method == "ours" else ':'

            # Farbwahl
            if cls_idx == 0:  # MVO
                color = color_mvo_ours if method == "ours" else color_mvo_resnet
            else:             # IMH
                color = color_imh_ours if method == "ours" else color_imh_resnet

            # Hatch für ResNet-50, none für ours
            hatch_style = None if method == "ours" else '\\'

            # Plot ROC
            ax.plot(mean_fpr, mean_tpr,
                    color=color,
                    linestyle=linestyle, linewidth=6,
                    label=f"{cls_name} {method}")

            # Anstatt ax.fill_between:
            verts = np.vstack([
                np.column_stack([mean_fpr, np.clip(mean_tpr - std_tpr, 0, 1)]),
                np.column_stack([mean_fpr[::-1], np.clip(mean_tpr[::-1] + std_tpr[::-1], 0, 1)])
            ])
            poly = Polygon(verts, facecolor=color, alpha=0.2, edgecolor=None,
                        hatch=None if method=="ours" else '\\', zorder=0)
            ax.add_patch(poly)
            auc_info[cls_name][method] = (mean_auc, std_auc)

    auc_info_all[interval] = auc_info

    # Diagonale
    ax.plot([0, 1], [0, 1], 'k--', linewidth=3)

    # Achsen & Titel
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('False Positive Rate')
    if ax == axes[0]:
        ax.set_ylabel('True Positive Rate')
    ax.set_title(title, fontsize=26)
    ax.grid(True, linewidth=1.2)
    for spine in ax.spines.values():
        spine.set_linewidth(3)   # dickere Boxen

    # AUC legend
    auc_handles, auc_labels = [], []
    for cls_idx, cls_name in enumerate(classes):
        for method in methods:
            if cls_idx == 0:
                color = color_mvo_ours if method == "ours" else color_mvo_resnet
            else:
                color = color_imh_ours if method == "ours" else color_imh_resnet
            linestyle = '-' if method == "ours" else ':'
            auc_val, auc_std = auc_info[cls_name][method]
            auc_handles.append(Line2D([0], [0], color=color, linestyle=linestyle, linewidth=6))
            auc_labels.append(f"{auc_val:.2f} ± {auc_std:.2f}")
    legend_auc = ax.legend(
        auc_handles, auc_labels,
        loc='lower right',
        frameon=True,
        fontsize=22,
        title="AUC ± std",
        title_fontsize=24
    )
    legend_auc.get_frame().set_linewidth(2.5)

# --- Gemeinsame Legende ---
top_legend_handles = [
    Line2D([0], [0], color=color_mvo_ours, linestyle='-', linewidth=6),
    Line2D([0], [0], color=color_mvo_resnet, linestyle=':', linewidth=6),
    Line2D([0], [0], color=color_imh_ours, linestyle='-', linewidth=6),
    Line2D([0], [0], color=color_imh_resnet, linestyle=':', linewidth=6)
]
top_legend_labels = ['MVO ours', 'MVO ResNet-50', 'IMH ours', 'IMH ResNet-50']

fig.legend(
    top_legend_handles, top_legend_labels,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.15),
    ncol=4,
    frameon=True,
    handlelength=2,
    fontsize=25,
    edgecolor='gray',
    facecolor='white',
    shadow=True
)
plt.tight_layout()
plt.savefig("roc_timing_subsets.svg", bbox_inches='tight')
plt.show()
