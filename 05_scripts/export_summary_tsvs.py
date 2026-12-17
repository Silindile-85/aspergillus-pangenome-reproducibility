#!/usr/bin/env python3
import os
import glob
import pandas as pd
import numpy as np

WORK_DIR = "/home/kuhle/Fungal_Funannotate_Work"
PRED_DIR = os.path.join(WORK_DIR, "funannotate_out")
PAN_DIR = os.path.join(WORK_DIR, "pangenome_runs")
OUT_DIR = os.path.join(WORK_DIR, "manuscript_tables")
os.makedirs(OUT_DIR, exist_ok=True)

EXCLUDED = {"S17", "GCA_023973435.1", "GCA_025769125.1"}

# ==============================================================================
# 1. FUNANNOTATE PREDICTIVE RESULTS SUMMARY TSV
# ==============================================================================
pred_rows = []
for strain_dir in sorted(glob.glob(os.path.join(PRED_DIR, "*"))):
    if not os.path.isdir(strain_dir):
        continue
    strain = os.path.basename(strain_dir)
    pred_res = os.path.join(strain_dir, "predict_results")

    prot_files = glob.glob(os.path.join(pred_res, "*.proteins.fa"))
    gff_files = glob.glob(os.path.join(pred_res, "*.gff3"))
    annot_files = glob.glob(os.path.join(strain_dir, "annotate_results", "*.annotations.txt"))

    if not prot_files:
        continue

    prot_file = prot_files[0]
    lengths = []
    curr_len = 0
    with open(prot_file) as f:
        for line in f:
            if line.startswith(">"):
                if curr_len > 0:
                    lengths.append(curr_len)
                curr_len = 0
            else:
                curr_len += len(line.strip())
        if curr_len > 0:
            lengths.append(curr_len)

    mrna_count, trna_count, exon_count = 0, 0, 0
    if gff_files:
        with open(gff_files[0]) as gf:
            for line in gf:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) > 2:
                    if parts[2] == "mRNA":
                        mrna_count += 1
                    elif parts[2] == "tRNA":
                        trna_count += 1
                    elif parts[2] == "exon":
                        exon_count += 1

    status = "Excluded (QC)" if any(strain.startswith(ex.split(".")[0]) for ex in EXCLUDED) else "Included"
    annot_done = "Yes" if annot_files else "No"

    pred_rows.append({
        "Strain_ID": strain,
        "QC_Status": status,
        "Functional_Annotation_Complete": annot_done,
        "Protein_Coding_Genes": len(lengths),
        "mRNA_Transcripts": mrna_count,
        "tRNA_Genes": trna_count,
        "Total_Exons": exon_count,
        "Mean_Exons_per_Gene": round(exon_count / len(lengths), 2) if lengths else 0,
        "Mean_Protein_Length_aa": round(np.mean(lengths), 1) if lengths else 0,
        "Median_Protein_Length_aa": int(np.median(lengths)) if lengths else 0,
        "Proteome_FASTA": os.path.basename(prot_file)
    })

df_pred = pd.DataFrame(pred_rows)
pred_out_tsv = os.path.join(OUT_DIR, "Funannotate_Prediction_Summary.tsv")
df_pred.to_csv(pred_out_tsv, sep="\t", index=False)
print(f"[OK] Saved {len(df_pred)} Funannotate prediction records -> {pred_out_tsv}")

# ==============================================================================
# 2. ORTHOFINDER PANGENOME & PER-STRAIN SUMMARY TSVs (ALL 4 DATASETS)
# ==============================================================================
dataset_specs = [
    ("Dataset_1_SA_A_fumigatus", "1_*"),
    ("Dataset_2_Global_A_fumigatus", "2_*"),
    ("Dataset_3_SA_Section_Nigri", "3_*"),
    ("Dataset_4_Combined_Section_Nigri", "4_*"),
]

pan_summary_rows = []
strain_og_rows = []

for label, prefix_glob in dataset_specs:
    # Find matching Orthogroups.GeneCount.tsv anywhere under pangenome_runs/<prefix_glob>/
    gc_matches = sorted(glob.glob(os.path.join(PAN_DIR, prefix_glob, "**", "Orthogroups.GeneCount.tsv"), recursive=True))
    if not gc_matches:
        # Also check directly in WORK_DIR if placed outside pangenome_runs
        gc_matches = sorted(glob.glob(os.path.join(WORK_DIR, prefix_glob, "**", "Orthogroups.GeneCount.tsv"), recursive=True))
    if not gc_matches:
        print(f"[WARN] No Orthogroups.GeneCount.tsv found for {label} ({prefix_glob})")
        continue

    gene_count_file = gc_matches[-1]
    og_dir = os.path.dirname(gene_count_file)
    unassigned_file = os.path.join(og_dir, "Orthogroups_UnassignedGenes.tsv")

    df_gc = pd.read_csv(gene_count_file, sep="\t")
    strain_cols = [c for c in df_gc.columns if c not in ("Orthogroup", "Total")]
    n_genomes = len(strain_cols)

    pa = (df_gc[strain_cols] > 0).astype(int)
    occupancy = pa.sum(axis=1)

    soft_cutoff = (n_genomes - 1) if n_genomes < 20 else int(np.ceil(0.95 * n_genomes))

    strict_core = int((occupancy == n_genomes).sum())
    soft_core = int(((occupancy >= soft_cutoff) & (occupancy < n_genomes)).sum())
    shell = int(((occupancy >= 2) & (occupancy < soft_cutoff)).sum())
    cloud_assigned = int((occupancy == 1).sum())

    unassigned_per_strain = {s: 0 for s in strain_cols}
    unassigned_total = 0
    if os.path.isfile(unassigned_file):
        df_un = pd.read_csv(unassigned_file, sep="\t")
        for s in strain_cols:
            if s in df_un.columns:
                cnt = int(df_un[s].dropna().shape[0])
                unassigned_per_strain[s] = cnt
                unassigned_total += cnt

    cloud_total = cloud_assigned + unassigned_total
    total_ogs = strict_core + soft_core + shell + cloud_total

    pan_summary_rows.append({
        "Dataset": label,
        "Genomes_N": n_genomes,
        "Total_Pangenome_Orthogroups": total_ogs,
        "Strict_Core_100pct": strict_core,
        "Strict_Core_Pct": round(100 * strict_core / total_ogs, 2),
        "Soft_Core": soft_core,
        "Soft_Core_Pct": round(100 * soft_core / total_ogs, 2),
        "Shell": shell,
        "Shell_Pct": round(100 * shell / total_ogs, 2),
        "Cloud_Singletons": cloud_total,
        "Cloud_Pct": round(100 * cloud_total / total_ogs, 2),
        "Unassigned_Singleton_Genes": unassigned_total
    })

    for s in strain_cols:
        s_present = pa[s] == 1
        s_strict = int((s_present & (occupancy == n_genomes)).sum())
        s_soft = int((s_present & (occupancy >= soft_cutoff) & (occupancy < n_genomes)).sum())
        s_shell = int((s_present & (occupancy >= 2) & (occupancy < soft_cutoff)).sum())
        s_cloud = int((s_present & (occupancy == 1)).sum()) + unassigned_per_strain[s]
        s_genes_in_ogs = int(df_gc[s].sum())

        strain_og_rows.append({
            "Dataset": label,
            "Strain_ID": s,
            "Total_Genes_Analyzed": s_genes_in_ogs + unassigned_per_strain[s],
            "Genes_in_Orthogroups": s_genes_in_ogs,
            "Strict_Core_Orthogroups": s_strict,
            "Soft_Core_Orthogroups": s_soft,
            "Shell_Orthogroups": s_shell,
            "Strain_Specific_Cloud_Genes": s_cloud
        })

df_pan = pd.DataFrame(pan_summary_rows)
pan_out_tsv = os.path.join(OUT_DIR, "OrthoFinder_Pangenome_Tiers_Summary.tsv")
df_pan.to_csv(pan_out_tsv, sep="\t", index=False)
print(f"[OK] Saved OrthoFinder pangenome tier table -> {pan_out_tsv}\n")
print(df_pan.to_string(index=False))

df_strain_og = pd.DataFrame(strain_og_rows)
strain_og_tsv = os.path.join(OUT_DIR, "OrthoFinder_PerStrain_Breakdown.tsv")
df_strain_og.to_csv(strain_og_tsv, sep="\t", index=False)
print(f"\n[OK] Saved OrthoFinder per-strain table -> {strain_og_tsv}")
