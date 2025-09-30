#%%
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

#%%
project_root = Path(__file__).resolve().parents[2]

results_before = np.load(project_root / "AUC" / "auc_results_troponin/auc_before_before.npz")
mvo_before_subset = results_before['mvo']
mvo_before_troponin = results_before['mvo_trop']
imh_before_subset = results_before['imh']
imh_before_troponin = results_before['imh_trop']
results_before = np.load(project_root / "AUC" / "auc_results_troponin/auc_all_before.npz")

mvo_before_full = results_before['mvo']
imh_before_full = results_before['imh']

#%%

# 0-12 hours
results_0_12_subset = np.load(project_root / "AUC" / "auc_results_troponin/auc_0-12_0-12.npz")
mvo_0_12_subset = results_0_12_subset['mvo']
mvo_0_12_troponin = results_0_12_subset['mvo_trop']
imh_0_12_subset = results_0_12_subset['imh']
imh_0_12_troponin = results_0_12_subset['imh_trop']

results_0_12_full = np.load(project_root / "AUC" / "auc_results_troponin/auc_all_0-12.npz")
mvo_0_12_full = results_0_12_full['mvo']
imh_0_12_full = results_0_12_full['imh']

#%%
# 12-36 hours

# 12-36 hours
results_12_36_subset =np.load(project_root / "AUC" / "auc_results_troponin/auc_12-36_12-36.npz")
mvo_12_36_subset = results_12_36_subset['mvo']
mvo_12_36_troponin = results_12_36_subset['mvo_trop']
imh_12_36_subset = results_12_36_subset['imh']
imh_12_36_troponin = results_12_36_subset['imh_trop']

results_12_36_full = np.load(project_root / "AUC" / "auc_results_troponin/auc_all_12-36.npz")
mvo_12_36_full = results_12_36_full['mvo']
imh_12_36_full = results_12_36_full['imh']
#%%
# 36-120 hours
results_36_120_subset = np.load(project_root / "AUC" / 'auc_results_troponin/auc_36-120_36-120.npz')
mvo_36_120_subset = results_36_120_subset['mvo']
mvo_36_120_troponin = results_36_120_subset['mvo_trop']
imh_36_120_subset = results_36_120_subset['imh']
imh_36_120_troponin = results_36_120_subset['imh_trop']

results_36_120_full = np.load(project_root / "AUC" / 'auc_results_troponin/auc_all_36-120.npz')
mvo_36_120_full = results_36_120_full['mvo']
imh_36_120_full = results_36_120_full['imh']

#%%


#%%



# %%
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.labelsize': 22,
    'xtick.labelsize': 24,
    'ytick.labelsize': 24,
    'legend.fontsize': 22,
    'figure.figsize': (20, 8),
    'text.usetex': False
})

# x-axis categories
time_points = ["Before PCI", "<12h after PCI", "12-36h after PCI", "36-120h after PCI"]
x = np.arange(len(time_points))

# --- MVO data ---
mvo_troponin_mean = [
    mvo_before_troponin.mean(), 
    mvo_0_12_troponin.mean(), 
    mvo_12_36_troponin.mean(), 
    mvo_36_120_troponin.mean()
]
mvo_troponin_err = [
    mvo_before_troponin.std(), 
    mvo_0_12_troponin.std(), 
    mvo_12_36_troponin.std(), 
    mvo_36_120_troponin.std()
]

mvo_ecg_jepa_mean = [
    mvo_before_subset.mean(), 
    mvo_0_12_subset.mean(), 
    mvo_12_36_subset.mean(), 
    mvo_36_120_subset.mean()
]
mvo_ecg_jepa_err = [
    mvo_before_subset.std(), 
    mvo_0_12_subset.std(), 
    mvo_12_36_subset.std(), 
    mvo_36_120_subset.std()
]

mvo_ecg_jepa_full_mean = [
    mvo_before_full.mean(), 
    mvo_0_12_full.mean(), 
    mvo_12_36_full.mean(), 
    mvo_36_120_full.mean()
]
mvo_ecg_jepa_full_err = [
    mvo_before_full.std(), 
    mvo_0_12_full.std(), 
    mvo_12_36_full.std(), 
    mvo_36_120_full.std()
]

# --- IMH data ---
imh_troponin_mean = [
    imh_before_troponin.mean(), 
    imh_0_12_troponin.mean(), 
    imh_12_36_troponin.mean(), 
    imh_36_120_troponin.mean()
]
imh_troponin_err = [
    imh_before_troponin.std(), 
    imh_0_12_troponin.std(), 
    imh_12_36_troponin.std(), 
    imh_36_120_troponin.std()
]

imh_ecg_jepa_mean = [
    imh_before_subset.mean(), 
    imh_0_12_subset.mean(), 
    imh_12_36_subset.mean(), 
    imh_36_120_subset.mean()
]
imh_ecg_jepa_err = [
    imh_before_subset.std(), 
    imh_0_12_subset.std(), 
    imh_12_36_subset.std(), 
    imh_36_120_subset.std()
]

imh_ecg_jepa_full_mean = [
    imh_before_full.mean(), 
    imh_0_12_full.mean(), 
    imh_12_36_full.mean(), 
    imh_36_120_full.mean()
]
imh_ecg_jepa_full_err = [
    imh_before_full.std(), 
    imh_0_12_full.std(), 
    imh_12_36_full.std(), 
    imh_36_120_full.std()
]
plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.labelsize': 28,   
    'xtick.labelsize': 24,
    'ytick.labelsize': 24,
    'figure.figsize': (20, 8),
    'text.usetex': False
})

time_points = ["Before PCI", "<12h after PCI", "12-36h after PCI", "36-120h after PCI"]
x = np.arange(len(time_points))

fig, axes = plt.subplots(1, 2, figsize=(20, 10), sharey=True)
titles = ["MVO Prediction", "IMH Prediction"]
my_red = '#C62828'
my_petrol = '#77B5A9'
my_petrol_dark = '#448B7C'  # darker teal for full JEPA
shade_color = '#77B5A9'   # blue shaded region
shade_alpha = 0.2

# Plot data for both subplots
for ax, title in zip(axes, titles):
    # Select data depending on axis
    if title == "MVO Prediction":
        mean_data = [mvo_troponin_mean, mvo_ecg_jepa_mean, mvo_ecg_jepa_full_mean]
        err_data  = [mvo_troponin_err,  mvo_ecg_jepa_err,  mvo_ecg_jepa_full_err]
    else:
        mean_data = [imh_troponin_mean, imh_ecg_jepa_mean, imh_ecg_jepa_full_mean]
        err_data  = [imh_troponin_err,  imh_ecg_jepa_err,  imh_ecg_jepa_full_err]

    # Plot lines
    ax.errorbar(x, mean_data[0], yerr=err_data[0], fmt='-o', capsize=6, color=my_red, label="Troponin", linewidth=6)
    ax.errorbar(x, mean_data[1], yerr=err_data[1], fmt='--o', capsize=6, color=my_petrol, label="ECG-JEPA", linewidth=6)
    ax.errorbar(x, mean_data[2], yerr=err_data[2], fmt='-o', capsize=6, color=my_petrol_dark, label="ECG-JEPA full", linewidth=6)

    # Shade only regions where Troponin is worse than either ECG-JEPA or ECG-JEPA full
    for i in range(len(x)):
        if mean_data[0][i] < mean_data[1][i] or mean_data[0][i] < mean_data[2][i]:
            ax.axvspan(i-0.4, i+0.4, color=shade_color, alpha=shade_alpha)
    ax.yaxis.grid(True, linestyle='--', linewidth=1.2, alpha=0.3)
    ax.xaxis.grid(True, linestyle='--', linewidth=1.2, alpha=0.3)

    # Add horizontal reference lines
    for y in np.arange(0.4, 0.91, 0.1):   # dashed grid at 0.4, 0.5, 0.6, ...
        ax.axhline(y, color='gray', linestyle='--', linewidth=1.5, alpha=0.3)

    # Axes formatting
    ax.set_xticks(x)
    ax.set_xticklabels(time_points, rotation=20)
    ax.set_ylim(0.35, 0.9)
    ax.set_ylabel("AUC", fontsize=28)
    ax.set_title(title, fontsize=30)

    # Make box thicker
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)

# Create a single legend above both subplots
handles, labels = axes[0].get_legend_handles_labels()
legend = fig.legend(
    handles, labels,
    loc='upper center', ncol=3,
    fontsize=26,
    frameon=True,
    shadow=True
)
legend.get_frame().set_linewidth(3)
legend.set_bbox_to_anchor((0.5, 1.055))

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('troponin.svg', bbox_inches='tight')
plt.show()
