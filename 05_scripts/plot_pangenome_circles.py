import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE_DIR = "/mnt/c/Users/Siphiwengesihled/Downloads/Funannotate_Pangenomes"
OUT_DIR = os.path.join(BASE_DIR, "Pangenome_Plots_and_Tables")
os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = [
    ("1_SA_Afumigatus", "1. South African A. fumigatus (n = 14)"),
    ("2_All_Afumigatus", "2. All A. fumigatus: SA vs. International (n = 24)"),
    ("3_SA_Section_Nigri", "3. South African Section Nigri (n = 9)"),
    ("4_Combined_Section_Nigri", "4. Combined Section Nigri: SA vs. International (n = 22)")
]

def draw_pangenome_circle(ax, mat, strain_cols, title):
    n_ogs, n_genomes = mat.shape
    occ = mat.sum(axis=1)

    # Tier classification
    soft_thresh = int(np.floor(0.95 * n_genomes))
    if soft_thresh == n_genomes:
        soft_thresh = n_genomes - 1

    tier_code = np.zeros(n_ogs, dtype=int)
    tier_code[occ == n_genomes] = 0                                   # Strict Core
    tier_code[(occ >= soft_thresh) & (occ < n_genomes)] = 1           # Soft-Core
    tier_code[(occ > 1) & (occ < soft_thresh)] = 2                    # Shell
    tier_code[occ == 1] = 3                                           # Cloud

    # Sort orthogroups: Core -> Soft-Core -> Shell -> Cloud, then by occupancy descending
    # Within singletons, group by strain index so strain-specific blocks form clean wedges
    singleton_strain = np.argmax(mat, axis=1)
    sort_keys = np.lexsort((singleton_strain, -occ, tier_code))
    mat_sorted = mat[sort_keys, :]
    tier_sorted = tier_code[sort_keys]

    # Sort strains: South African strains inner rings, International (GCA_) outer rings
    sa_idx = sorted([i for i, s in enumerate(strain_cols) if not s.startswith("GCA_")],
                    key=lambda i: strain_cols[i])
    intl_idx = sorted([i for i, s in enumerate(strain_cols) if s.startswith("GCA_")],
                      key=lambda i: strain_cols[i])
    ordered_strain_idx = sa_idx + intl_idx
    ordered_strains = [strain_cols[i] for i in ordered_strain_idx]
    mat_sorted = mat_sorted[:, ordered_strain_idx]

    # Polar coordinate grid (leave a 22-degree gap at the top for ring labels)
    gap_rad = np.deg2rad(22.0)
    usable_rad = 2 * np.pi - gap_rad
    # Start clockwise just past 12 o'clock
    theta_edges = np.linspace(gap_rad / 2.0, 2 * np.pi - gap_rad / 2.0, n_ogs + 1)

    # Radial layout
    r_inner_tier = 2.2
    r_tier_width = 0.45
    r_rings_start = r_inner_tier + r_tier_width + 0.12
    ring_width = 5.2 / n_genomes
    r_edges = np.array([r_rings_start + i * ring_width for i in range(n_genomes + 1)])

    # Configure polar axis
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, r_edges[-1] + 0.9)
    ax.axis("off")

    # 1. Draw Inner Tier Ring (Core, Soft-Core, Shell, Cloud)
    tier_colors = {
        0: "#1b4f72",  # Strict Core
        1: "#2e86c1",  # Soft-Core
        2: "#f39c12",  # Shell
        3: "#e74c3c",  # Cloud
    }
    tier_rgba = np.array([plt.matplotlib.colors.to_rgba(tier_colors[t]) for t in tier_sorted])
    tier_grid = tier_rgba.reshape(1, n_ogs, 4)
    r_tier_edges = np.array([r_inner_tier, r_inner_tier + r_tier_width])
    ax.pcolormesh(theta_edges, r_tier_edges, np.zeros((1, n_ogs)),
                  color=tier_rgba, shading="flat", rasterized=True)

    # 2. Draw Concentric Genome Presence/Absence Rings
    # Build RGBA image of shape (n_genomes, n_ogs, 4)
    img_rgba = np.ones((n_genomes, n_ogs, 4), dtype=float)
    # Absent genes: very light neutral grey
    img_rgba[:, :, :3] = 0.94

    sa_present_rgb = plt.matplotlib.colors.to_rgb("#117864")    # Deep teal for SA strains
    intl_present_rgb = plt.matplotlib.colors.to_rgb("#ca6f1e")  # Warm amber-brown for International GCA

    for g_idx, s_name in enumerate(ordered_strains):
        present_mask = mat_sorted[:, g_idx] == 1
        rgb = intl_present_rgb if s_name.startswith("GCA_") else sa_present_rgb
        img_rgba[g_idx, present_mask, :3] = rgb
        img_rgba[g_idx, present_mask, 3] = 1.0

    # Flatten colors for pcolormesh
    flat_colors = img_rgba.reshape(-1, 4)
    ax.pcolormesh(theta_edges, r_edges, np.zeros((n_genomes, n_ogs)),
                  color=flat_colors, shading="flat", rasterized=True)

    # Draw subtle concentric divider circles between rings
    circle_theta = np.linspace(gap_rad / 2.0, 2 * np.pi - gap_rad / 2.0, 300)
    for r_val in r_edges:
        ax.plot(circle_theta, np.full_like(circle_theta, r_val), color="white", linewidth=0.35, alpha=0.8)

    # 3. Add Strain Labels inside the top gap (12 o'clock)
    label_fontsize = max(4.8, min(7.2, 135.0 / n_genomes))
    for g_idx, s_name in enumerate(ordered_strains):
        r_mid = 0.5 * (r_edges[g_idx] + r_edges[g_idx + 1])
        txt_color = "#a04000" if s_name.startswith("GCA_") else "#0e6251"
        ax.text(0.0, r_mid, s_name, ha="center", va="center",
                fontsize=label_fontsize, fontweight="bold", color=txt_color)

    # 4. Center Summary Annotation
    n_core = int(np.sum(tier_code == 0))
    n_soft = int(np.sum(tier_code == 1))
    n_shell = int(np.sum(tier_code == 2))
    n_cloud = int(np.sum(tier_code == 3))

    center_txt = (
        f"Total OGs\n{n_ogs:,}\n\n"
        f"Core: {n_core:,} ({100*n_core/n_ogs:.1f}%)\n"
        f"Soft: {n_soft:,} ({100*n_soft/n_ogs:.1f}%)\n"
        f"Shell: {n_shell:,} ({100*n_shell/n_ogs:.1f}%)\n"
        f"Cloud: {n_cloud:,} ({100*n_cloud/n_ogs:.1f}%)"
    )
    ax.text(0.0, 0.0, center_txt, ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#1c2833")

    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12, color="#1c2833")


# --- GENERATE INDIVIDUAL 300-DPI CIRCLE PLOTS & COMBINED 2x2 PANEL ---
fig_combined, axes_comb = plt.subplots(2, 2, figsize=(18, 18), dpi=300,
                                       subplot_kw={"projection": "polar"})
axes_flat = axes_comb.flatten()

for idx, (folder_name, label) in enumerate(DATASETS):
    gc_path = os.path.join(BASE_DIR, folder_name, "Orthogroups", "Orthogroups.GeneCount.tsv")
    if not os.path.exists(gc_path):
        print(f"WARNING: Missing {gc_path}, skipping...")
        continue

    df = pd.read_csv(gc_path, sep="\t")
    strain_cols = [c for c in df.columns if c not in ["Orthogroup", "Total"]]
    mat = (df[strain_cols].values > 0).astype(int)

    # 1. Draw on combined 2x2 panel
    draw_pangenome_circle(axes_flat[idx], mat, strain_cols, label)

    # 2. Save standalone high-resolution single figure
    fig_single, ax_single = plt.subplots(figsize=(10, 10), dpi=300,
                                         subplot_kw={"projection": "polar"})
    draw_pangenome_circle(ax_single, mat, strain_cols, label)

    legend_handles = [
        mpatches.Patch(color="#1b4f72", label="Strict Core (100%)"),
        mpatches.Patch(color="#2e86c1", label="Soft-Core (95–99%)"),
        mpatches.Patch(color="#f39c12", label="Shell (2 to <95%)"),
        mpatches.Patch(color="#e74c3c", label="Cloud (Singletons)"),
        mpatches.Patch(color="#117864", label="South African Isolate (Present)"),
        mpatches.Patch(color="#ca6f1e", label="International GCA (Present)"),
        mpatches.Patch(color="#f0f0f0", label="Absent"),
    ]
    fig_single.legend(handles=legend_handles, loc="lower center", ncol=4,
                      frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])

    single_out = os.path.join(OUT_DIR, f"Circle_{folder_name}.png")
    fig_single.savefig(single_out, dpi=300)
    plt.close(fig_single)
    print(f"Saved individual circle plot: {single_out}")

# Add shared legend to the combined 2x2 figure
legend_handles = [
    mpatches.Patch(color="#1b4f72", label="Strict Core (100%)"),
    mpatches.Patch(color="#2e86c1", label="Soft-Core (95–99%)"),
    mpatches.Patch(color="#f39c12", label="Shell (2 to <95%)"),
    mpatches.Patch(color="#e74c3c", label="Cloud (Singletons)"),
    mpatches.Patch(color="#117864", label="South African Isolate (Present)"),
    mpatches.Patch(color="#ca6f1e", label="International GCA (Present)"),
    mpatches.Patch(color="#f0f0f0", label="Absent"),
]
fig_combined.legend(handles=legend_handles, loc="lower center", ncol=4,
                    frameon=True, fontsize=10.5, bbox_to_anchor=(0.5, 0.01))
plt.tight_layout(rect=[0, 0.05, 1, 0.97])

comb_out = os.path.join(OUT_DIR, "Fig2_Pangenome_Circles_4Datasets.png")
fig_combined.savefig(comb_out, dpi=300)
plt.close(fig_combined)
print(f"\nSaved combined 4-panel circle plot: {comb_out}")
