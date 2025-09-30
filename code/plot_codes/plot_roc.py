import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from pathlib import Path

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.labelsize': 24,
    'xtick.labelsize': 24,
    'ytick.labelsize': 24,
    'legend.fontsize': 24,
    'figure.figsize': (14, 11),
    'text.usetex': False
})

color_mvo = '#C62828'     # red
color_imh = '#77B5A9'     # petrol
project_root = Path(__file__).resolve().parents[2]

methods = {
    "ours": project_root / "ROC"  / "roc_results_ft" / "auc_all_all",
    "ResNet-50": project_root / "ROC" / "roc_results_resnet" / "auc_all_all"
}

classes = ["MVO", "IMH"]  # class 0 = MVO, class 1 = IMH
mean_fpr = np.linspace(0, 1, 100)
fig, ax = plt.subplots(figsize=(15.5, 11))  
plt.subplots_adjust(top=0.88)
def load_and_compute_mean_std(folder_path, class_idx):
    files = sorted([f for f in os.listdir(folder_path) if f.endswith(".npz")])
    tprs = []
    aucs = []
    for f in files:
        data = np.load(os.path.join(folder_path, f))
        tpr_folds = data['tpr_folds'][class_idx]  # list of 5 arrays
        auc_folds = data['auc_folds'][class_idx]
        tprs.append(np.array(tpr_folds))
        aucs.append(np.array(auc_folds))
    tprs = np.concatenate(tprs, axis=0)
    mean_tpr = np.mean(tprs, axis=0)
    std_tpr = np.std(tprs, axis=0)
    mean_auc = np.mean(np.concatenate(aucs))
    std_auc = np.std(np.concatenate(aucs))
    return mean_tpr, std_tpr, mean_auc, std_auc

# Store AUC info for second legend
auc_info = {cls: {} for cls in classes}

for cls_idx, cls_name in enumerate(classes):
    for method, folder in methods.items():
        mean_tpr, std_tpr, mean_auc, std_auc = load_and_compute_mean_std(folder, cls_idx)
        linestyle = '-' if method == "ours" else ':'
        alpha_fill = 0.15
        ax.plot(mean_fpr, mean_tpr, color=color_mvo if cls_idx == 0 else color_imh,
                linestyle=linestyle, linewidth=6, label=f"{cls_name} {method}")
        # Anstatt ax.fill_between:
        verts = np.vstack([
            np.column_stack([mean_fpr, np.clip(mean_tpr - std_tpr, 0, 1)]),
            np.column_stack([mean_fpr[::-1], np.clip(mean_tpr[::-1] + std_tpr[::-1], 0, 1)])
        ])
        poly = Polygon(verts, facecolor=color_mvo if cls_idx == 0 else color_imh, alpha=0.2, edgecolor=None,
                    hatch=None if method=="ours" else '\\', zorder=0)
        ax.add_patch(poly)
        auc_info[cls_name][method] = (mean_auc, std_auc)

        auc_info[cls_name][method] = (mean_auc, std_auc)

# Diagonal
ax.plot([0, 1], [0, 1], 'k--', linewidth=3)

# Axes
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.05)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.grid(True, linewidth=0.8)

for spine in ax.spines.values():
    spine.set_linewidth(4)

# --- First legend (top) ---
top_legend_handles = [
    Line2D([0], [0], color=color_mvo, linestyle='-', linewidth=10),
    Line2D([0], [0], color=color_mvo, linestyle=':', linewidth=10),
    Line2D([0], [0], color=color_imh, linestyle='-', linewidth=10),
    Line2D([0], [0], color=color_imh, linestyle=':', linewidth=10)
]
top_legend_labels = ['MVO ours', 'MVO ResNet-50', 'IMH ours', 'IMH ResNet-50']

# --- First legend (top) ---
legend_top = ax.legend(
    top_legend_handles, top_legend_labels,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.12),  # higher than 1.08 but fully inside
    ncol=4,
    frameon=True,
    handlelength=2,
    fontsize=24,
    edgecolor='gray',
    facecolor='white',
    shadow=True
)
legend_top.get_frame().set_linewidth(3)
ax.add_artist(legend_top)
plt.subplots_adjust(top=0.88)  # gives extra top space for legend

# --- Second legend (inside, lower right) ---
auc_handles = []
auc_labels = []
for cls_idx, cls_name in enumerate(classes):
    for method in methods:
        color = color_mvo if cls_idx == 0 else color_imh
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
    title_fontsize=22
)
legend_auc.get_frame().set_linewidth(2)

plt.savefig("roc.svg")
plt.show()
