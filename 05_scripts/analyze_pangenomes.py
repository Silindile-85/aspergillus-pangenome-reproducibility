import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

BASE_DIR = "/mnt/c/Users/Siphiwengesihled/Downloads/Funannotate_Pangenomes"
OUT_DIR = os.path.join(BASE_DIR, "Pangenome_Plots_and_Tables")
os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = [
    ("1_SA_Afumigatus", "1. SA A. fumigatus (n=14)"),
    ("2_All_Afumigatus", "2. All A. fumigatus (n=24)"),
    ("3_SA_Section_Nigri", "3. SA Section Nigri (n=9)"),
    ("4_Combined_Section_Nigri", "4. Combined Section Nigri (n=22)")
]

summary_rows = []
freq_data = {}
accum_data = {}
singleton_data = {}

def heaps_law(n, k, gamma):
    return k * (n ** gamma)

for folder_name, label in DATASETS:
    gc_path = os.path.join(BASE_DIR, folder_name, "Orthogroups", "Orthogroups.GeneCount.tsv")
    if not os.path.exists(gc_path):
        print(f"WARNING: Missing {gc_path}, skipping...")
        continue

    df = pd.read_csv(gc_path, sep="\t")
    # Drop Orthogroup and Total columns to get strain matrix
    strain_cols = [c for c in df.columns if c not in ["Orthogroup", "Total"]]
    mat = (df[strain_cols].values > 0).astype(int)
    n_genomes = len(strain_cols)
    n_ogs = mat.shape[0]

    # Occupancy per orthogroup
    occ = mat.sum(axis=1)

    # Classification tiers
    strict_core = int(np.sum(occ == n_genomes))
    soft_thresh = int(np.floor(0.95 * n_genomes))
    if soft_thresh == n_genomes:
        soft_thresh = n_genomes - 1
    soft_core = int(np.sum((occ >= soft_thresh) & (occ < n_genomes)))
    cloud = int(np.sum(occ == 1))
    shell = int(n_ogs - strict_core - soft_core - cloud)

    # Frequency distribution (1 to N)
    freqs = [int(np.sum(occ == k)) for k in range(1, n_genomes + 1)]
    freq_data[label] = (n_genomes, freqs)

    # Strain-specific (singleton) orthogroups per isolate
    singleton_mask = (occ == 1)
    singletons_per_strain = mat[singleton_mask].sum(axis=0)
    singleton_df = pd.DataFrame({
        "Strain": strain_cols,
        "Singletons": singletons_per_strain,
        "Origin": ["International (GCA)" if s.startswith("GCA_") else "South Africa" for s in strain_cols]
    }).sort_values("Singletons", ascending=False)
    singleton_data[label] = singleton_df

    # Accumulation curves (100 random permutations)
    rng = np.random.default_rng(42)
    n_perm = 100
    pan_curves = np.zeros((n_perm, n_genomes))
    core_curves = np.zeros((n_perm, n_genomes))

    for p in range(n_perm):
        perm_idx = rng.permutation(n_genomes)
        sub_mat = mat[:, perm_idx]
        cum_sum = np.cumsum(sub_mat, axis=1)
        pan_curves[p, :] = np.sum(cum_sum > 0, axis=0)
        core_curves[p, :] = np.sum(cum_sum == np.arange(1, n_genomes + 1), axis=0)

    pan_mean = pan_curves.mean(axis=0)
    pan_sd = pan_curves.std(axis=0)
    core_mean = core_curves.mean(axis=0)
    core_sd = core_curves.std(axis=0)

    # Fit Heaps' law to pangenome mean curve (n >= 2)
    x_vals = np.arange(2, n_genomes + 1)
    popt, _ = curve_fit(heaps_law, x_vals, pan_mean[1:], p0=[pan_mean[0], 0.1], maxfev=10000)
    gamma = popt[1]

    accum_data[label] = (np.arange(1, n_genomes + 1), pan_mean, pan_sd, core_mean, core_sd, gamma)

    summary_rows.append({
        "Dataset": label,
        "Genomes_N": n_genomes,
        "Total_Orthogroups": n_ogs,
        "Strict_Core_100pct": strict_core,
        "Strict_Core_pct": round(100 * strict_core / n_ogs, 2),
        "Soft_Core_95_99pct": soft_core,
        "Soft_Core_pct": round(100 * soft_core / n_ogs, 2),
        "Shell_2_to_94pct": shell,
        "Shell_pct": round(100 * shell / n_ogs, 2),
        "Cloud_Singletons": cloud,
        "Cloud_pct": round(100 * cloud / n_ogs, 2),
        "Heaps_Gamma": round(gamma, 4),
        "Pangenome_Status": "Open" if gamma > 0 else "Closed"
    })

summary_df = pd.DataFrame(summary_rows)
tsv_out = os.path.join(OUT_DIR, "Pangenome_Summary_4Datasets.tsv")
summary_df.to_csv(tsv_out, sep="\t", index=False)
print("\n=== PANGENOME SUMMARY TABLE ===")
print(summary_df.to_string(index=False))

# --- GENERATE 4-PANEL PUBLICATION FIGURE ---
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)

# Panel A: Stacked Bar of Pangenome Tiers (%)
ax = axes[0, 0]
labels_short = [r["Dataset"].split(" (")[0] for _, r in summary_df.iterrows()]
x = np.arange(len(summary_df))
colors = ["#1b4f72", "#2e86c1", "#f39c12", "#e74c3c"]
tiers = ["Strict_Core_pct", "Soft_Core_pct", "Shell_pct", "Cloud_pct"]
tier_names = ["Strict Core (100%)", "Soft-Core (95–99%)", "Shell (2 to <95%)", "Cloud (Singletons)"]

bottom = np.zeros(len(summary_df))
for col, name, color in zip(tiers, tier_names, colors):
    vals = summary_df[col].values
    bars = ax.bar(x, vals, bottom=bottom, label=name, color=color, width=0.58, edgecolor="white")
    for idx, v in enumerate(vals):
        if v >= 5.0:
            ax.text(x[idx], bottom[idx] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    bottom += vals

ax.set_xticks(x)
ax.set_xticklabels(labels_short, rotation=15, ha="right", fontsize=10, fontweight="bold")
ax.set_ylabel("Percentage of Orthogroups (%)", fontsize=11, fontweight="bold")
ax.set_title("A. Pangenome Architecture Across Datasets", fontsize=12, fontweight="bold", loc="left")
ax.set_ylim(0, 105)
ax.legend(loc="upper right", frameon=True, fontsize=9)

# Panel B: Gene Frequency U-Curve (Normalized by % of Genomes)
ax = axes[0, 1]
line_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
for (label, (n_g, freqs)), c in zip(freq_data.items(), line_colors):
    pct_genomes = np.linspace(100 / n_g, 100, n_g)
    ax.plot(pct_genomes, freqs, marker="o", markersize=4, linewidth=1.8, label=label, color=c)

ax.set_xlabel("Percentage of Genomes Sharing Orthogroup (%)", fontsize=11, fontweight="bold")
ax.set_ylabel("Number of Orthogroups", fontsize=11, fontweight="bold")
ax.set_title("B. Orthogroup Occupancy Distribution (U-Curve)", fontsize=12, fontweight="bold", loc="left")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(fontsize=9)

# Panel C: Pangenome vs. Core-Genome Accumulation Curves
ax = axes[1, 0]
for (label, (ns, pan_m, pan_s, core_m, core_s, gamma)), c in zip(accum_data.items(), line_colors):
    short_lbl = f"{label.split(' (')[0]} (γ={gamma:.3f})"
    ax.plot(ns, pan_m, linewidth=2, color=c, label=short_lbl)
    ax.fill_between(ns, pan_m - pan_s, pan_m + pan_s, color=c, alpha=0.15)
    ax.plot(ns, core_m, linewidth=1.5, linestyle="--", color=c)

ax.set_xlabel("Number of Genomes Added", fontsize=11, fontweight="bold")
ax.set_ylabel("Number of Orthogroups (Solid=Pan, Dashed=Core)", fontsize=11, fontweight="bold")
ax.set_title("C. Pangenome & Core-Genome Accumulation (Heaps' Law)", fontsize=12, fontweight="bold", loc="left")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(fontsize=8.5, loc="center right")

# Panel D: Strain-Specific Orthogroups in Combined Datasets (SA vs International)
ax = axes[1, 1]
comb_afum = singleton_data.get("2. All A. fumigatus (n=24)", pd.DataFrame())
comb_nigri = singleton_data.get("4. Combined Section Nigri (n=22)", pd.DataFrame())

if not comb_afum.empty and not comb_nigri.empty:
    comb_afum["Clade"] = "A. fumigatus"
    comb_nigri["Clade"] = "Section Nigri"
    both = pd.concat([comb_afum, comb_nigri], ignore_index=True)

    groups = [
        both[(both["Clade"] == "A. fumigatus") & (both["Origin"] == "South Africa")]["Singletons"],
        both[(both["Clade"] == "A. fumigatus") & (both["Origin"] == "International (GCA)")]["Singletons"],
        both[(both["Clade"] == "Section Nigri") & (both["Origin"] == "South Africa")]["Singletons"],
        both[(both["Clade"] == "Section Nigri") & (both["Origin"] == "International (GCA)")]["Singletons"],
    ]
    box_labels = ["SA\nA. fumigatus", "Intl\nA. fumigatus", "SA\nSec. Nigri", "Intl\nSec. Nigri"]
    bp = ax.boxplot(groups, labels=box_labels, patch_artist=True, widths=0.5)
    box_colors = ["#5dade2", "#aed6f1", "#58d68d", "#abebc6"]
    for patch, bc in zip(bp["boxes"], box_colors):
        patch.set_facecolor(bc)

    # Overlay individual strain points
    for i, grp in enumerate(groups, start=1):
        jitter = np.random.default_rng(i).normal(0, 0.05, size=len(grp))
        ax.scatter(np.repeat(i, len(grp)) + jitter, grp, color="#1c2833", alpha=0.75, s=25, zorder=3)

ax.set_ylabel("Strain-Specific (Cloud) Orthogroups", fontsize=11, fontweight="bold")
ax.set_title("D. Strain-Specific Gene Repertoire (SA vs. International)", fontsize=12, fontweight="bold", loc="left")
ax.grid(True, axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
fig_out = os.path.join(OUT_DIR, "Fig1_Pangenome_Architecture_4Datasets.png")
plt.savefig(fig_out, dpi=300)
print(f"\nSaved summary table to: {tsv_out}")
print(f"Saved 4-panel figure to: {fig_out}")
