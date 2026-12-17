import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from Bio import Phylo

BASE_DIR = "/mnt/c/Users/Siphiwengesihled/Downloads/Funannotate_Pangenomes"
OUT_DIR = os.path.join(BASE_DIR, "Pangenome_Plots_and_Tables")
META_FILE = "/home/kuhle/Fungal_Funannotate_Work/strain_metadata.tsv"
os.makedirs(OUT_DIR, exist_ok=True)

# Load strain -> species mapping
strain_species = {}
if os.path.exists(META_FILE):
    with open(META_FILE) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2 and not parts[0].startswith("#"):
                strain_species[parts[0]] = parts[1]

DATASETS = [
    ("1_SA_Afumigatus", "A. South African A. fumigatus (n = 14)"),
    ("2_All_Afumigatus", "B. All A. fumigatus: SA vs. International (n = 24)"),
    ("3_SA_Section_Nigri", "C. South African Section Nigri (n = 9)"),
    ("4_Combined_Section_Nigri", "D. Combined Section Nigri: SA vs. International (n = 22)")
]

def format_tip(raw_name):
    sp = strain_species.get(raw_name, "")
    if raw_name == "ATCC":
        return "ATCC 204305 (SA Ref)", "#117864", "o", True
    if not raw_name.startswith("GCA_"):
        return f"{raw_name} (SA)", "#117864", "o", True
    # International GCA isolates
    if "welwitschiae" in sp:
        return f"A. welwitschiae ({raw_name})", "#8e44ad", "s", False
    elif "niger" in sp:
        return f"A. niger ({raw_name})", "#d35400", "^", False
    else:
        return f"A. fumigatus ({raw_name})", "#2874a6", "s", False

def get_x_positions(tree):
    depths = tree.depths()
    if not max(depths.values()):
        depths = tree.depths(unit_branch_lengths=True)
    return depths

def get_y_positions(tree):
    maxheight = tree.count_terminals()
    heights = {tip: maxheight - i for i, tip in enumerate(tree.get_terminals())}

    def calc_row(clade):
        for subclade in clade:
            if subclade not in heights:
                calc_row(subclade)
        heights[clade] = 0.5 * (heights[clade.clades[0]] + heights[clade.clades[-1]])

    if tree.root.clades:
        calc_row(tree.root)
    return heights

def draw_phylogram(ax, tree_path, title):
    tree = Phylo.read(tree_path, "newick")
    tree.ladderize(reverse=True)

    x_pos = get_x_positions(tree)
    y_pos = get_y_positions(tree)
    max_x = max(x_pos.values())
    n_tips = tree.count_terminals()

    # Draw horizontal and vertical branches
    for clade in tree.find_clades(order="preorder"):
        xc = x_pos[clade]
        yc = y_pos[clade]
        if clade.clades:
            ys = [y_pos[child] for child in clade.clades]
            ax.plot([xc, xc], [min(ys), max(ys)], color="#2c3e50", linewidth=1.3, zorder=2)
            for child in clade.clades:
                ax.plot([xc, x_pos[child]], [y_pos[child], y_pos[child]],
                        color="#2c3e50", linewidth=1.3, zorder=2)

            # Plot internal node support value (STAG/STRIDE support)
            if clade != tree.root and clade.confidence is not None:
                supp = float(clade.confidence)
                if supp >= 0.50:
                    ax.text(xc - max_x * 0.012, yc + 0.18, f"{supp:.2f}",
                            ha="right", va="bottom", fontsize=6.8, color="#566573")

    # Draw terminal nodes and formatted labels
    tip_fontsize = max(7.2, min(9.5, 195.0 / n_tips))
    for tip in tree.get_terminals():
        xt = x_pos[tip]
        yt = y_pos[tip]
        label_txt, color, marker, is_sa = format_tip(tip.name)

        ax.scatter(xt, yt, color=color, marker=marker, s=36, zorder=4, edgecolors="white", linewidths=0.5)
        ax.text(xt + max_x * 0.018, yt, label_txt,
                ha="left", va="center",
                fontsize=tip_fontsize,
                fontweight="bold" if is_sa else "normal",
                color=color)

    # Add clean scale bar at bottom left
    raw_scale = max_x * 0.2
    magnitude = 10 ** np.floor(np.log10(raw_scale)) if raw_scale > 0 else 0.01
    scale_len = round(raw_scale / magnitude) * magnitude
    if scale_len == 0:
        scale_len = 0.01

    bar_y = 0.25
    ax.plot([0, scale_len], [bar_y, bar_y], color="#1c2833", linewidth=2.0)
    ax.text(scale_len / 2.0, bar_y + 0.18, f"{scale_len:g} subs/site",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1c2833")

    ax.set_xlim(-max_x * 0.04, max_x * 1.48)
    ax.set_ylim(-0.2, n_tips + 0.8)
    ax.axis("off")
    ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", pad=8, color="#1c2833")

# --- GENERATE INDIVIDUAL TREES & COMBINED 2x2 SUPPLEMENTARY FIGURE ---
fig_comb, axes_comb = plt.subplots(2, 2, figsize=(18, 15), dpi=300)
axes_flat = axes_comb.flatten()

for idx, (folder_name, title) in enumerate(DATASETS):
    tree_path = os.path.join(BASE_DIR, folder_name, "Species_Tree", "SpeciesTree_rooted.txt")
    if not os.path.exists(tree_path):
        print(f"WARNING: Missing {tree_path}, skipping...")
        continue

    # 1. Draw on combined 2x2 supplementary figure
    draw_phylogram(axes_flat[idx], tree_path, title)

    # 2. Save standalone figure (PNG + vector PDF)
    fig_s, ax_s = plt.subplots(figsize=(10, 8), dpi=300)
    draw_phylogram(ax_s, tree_path, title.split(". ", 1)[1])

    legend_handles = [
        mlines.Line2D([], [], color="#117864", marker="o", linestyle="None", markersize=7, label="South African Isolate (Study)"),
        mlines.Line2D([], [], color="#2874a6", marker="s", linestyle="None", markersize=7, label="International A. fumigatus (GCA)"),
        mlines.Line2D([], [], color="#d35400", marker="^", linestyle="None", markersize=7, label="International A. niger (GCA)"),
        mlines.Line2D([], [], color="#8e44ad", marker="s", linestyle="None", markersize=7, label="International A. welwitschiae (GCA)"),
    ]
    fig_s.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0, 0.08, 1, 0.96])

    png_out = os.path.join(OUT_DIR, f"Tree_{folder_name}.png")
    pdf_out = os.path.join(OUT_DIR, f"Tree_{folder_name}.pdf")
    fig_s.savefig(png_out, dpi=300)
    fig_s.savefig(pdf_out)
    plt.close(fig_s)
    print(f"Saved individual tree: {png_out} & .pdf")

# Shared legend on combined 2x2 supplementary figure
legend_handles = [
    mlines.Line2D([], [], color="#117864", marker="o", linestyle="None", markersize=8, label="South African Isolate (Study)"),
    mlines.Line2D([], [], color="#2874a6", marker="s", linestyle="None", markersize=8, label="International A. fumigatus (GCA)"),
    mlines.Line2D([], [], color="#d35400", marker="^", linestyle="None", markersize=8, label="International A. niger (GCA)"),
    mlines.Line2D([], [], color="#8e44ad", marker="s", linestyle="None", markersize=8, label="International A. welwitschiae (GCA)"),
]
fig_comb.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.01))
plt.tight_layout(rect=[0, 0.05, 1, 0.97])

comb_png = os.path.join(OUT_DIR, "FigS1_Species_Trees_4Datasets.png")
comb_pdf = os.path.join(OUT_DIR, "FigS1_Species_Trees_4Datasets.pdf")
fig_comb.savefig(comb_png, dpi=300)
fig_comb.savefig(comb_pdf)
plt.close(fig_comb)
print(f"\nSaved combined supplementary species tree figure: {comb_png} & .pdf")
