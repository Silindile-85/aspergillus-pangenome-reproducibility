#!/usr/bin/env python3
import os, glob, re
import pandas as pd

WORK_DIR = "/home/kuhle/Fungal_Funannotate_Work"
PRED_DIR = os.path.join(WORK_DIR, "funannotate_out")
OUT_DIR = os.path.join(WORK_DIR, "manuscript_tables")
os.makedirs(OUT_DIR, exist_ok=True)

# Key Aspergillus virulence, mycotoxin, and antifungal resistance markers
TARGET_PATTERNS = {
    "Cyp51A_Cyp51B_Azole_Target": r"\bcyp51[ab]?\b|erg11|lanosterol 14-alpha demethylase",
    "Fks1_Echinocandin_Target": r"\bfks1\b|1,3-beta-glucan synthase",
    "Hmg1_Ergosterol_Regulator": r"\bhmg1\b|3-hydroxy-3-methylglutaryl-coenzyme a reductase",
    "ABC_MFS_Efflux_Transporters": r"\bcdr1\b|\bmdr1\b|\batrF\b|abc multidrug transporter|major facilitator",
    "Gliotoxin_Cluster_Gli": r"\bgli[a-z]\b|gliotoxin",
    "Fumagillin_Pseurotin_Cluster": r"\bfma[a-z]\b|\bpso[a-z]\b|fumagillin|pseurotin",
    "Ochratoxin_Fumonisin_Cluster": r"\bota[a-z]\b|\bfum[0-9]+\b|ochratoxin|fumonisin",
    "Melanin_DHN_Biosynthesis": r"\bpksP\b|\balb1\b|\babr[12]\b|\bayg1\b|\barp[12]\b|conidial pigment",
    "Siderophore_Iron_Acquisition": r"\bsid[a-z]\b|\bhapX\b|\bsreA\b|siderophore",
    "Secreted_Proteases_Alp1_Mep": r"\balp1\b|\bmep\b|\bpep1\b|aspergillopepsin|elastinolytic metalloproteinase"
}

func_rows = []
vir_rows = []

for annot_file in sorted(glob.glob(os.path.join(PRED_DIR, "*", "annotate_results", "*.annotations.txt"))):
    strain = annot_file.split(os.sep)[-3]
    df = pd.read_csv(annot_file, sep="\t")
    n_genes = len(df)

    def count_nonempty(col):
        return int(df[col].notna().sum()) if col in df.columns else 0

    annot_cols = [c for c in ["PFAM", "InterPro", "GO Terms", "CAZyme", "MEROPS", "Name"] if c in df.columns]
    any_annot = int(df[annot_cols].notna().any(axis=1).sum()) if annot_cols else 0

    func_rows.append({
        "Strain_ID": strain,
        "Total_Proteins": n_genes,
        "Functionally_Annotated_Any": any_annot,
        "Functionally_Annotated_Pct": round(100 * any_annot / n_genes, 2) if n_genes else 0,
        "Named_Gene_Products": count_nonempty("Name"),
        "PFAM_Hits": count_nonempty("PFAM"),
        "InterPro_Hits": count_nonempty("InterPro"),
        "GO_Annotated": count_nonempty("GO Terms"),
        "CAZymes": count_nonempty("CAZyme"),
        "MEROPS_Proteases": count_nonempty("MEROPS"),
        "BUSCO_Matches": count_nonempty("BUSCO")
    })

    # Combine searchable text fields per gene
    text_cols = [c for c in ["Name", "Product", "PFAM", "InterPro", "GO Terms", "EggNog"] if c in df.columns]
    combined_text = df[text_cols].fillna("").agg(" | ".join, axis=1).str.lower()

    v_entry = {"Strain_ID": strain}
    for label, pat in TARGET_PATTERNS.items():
        v_entry[label] = int(combined_text.str.contains(pat, regex=True).sum())
    vir_rows.append(v_entry)

df_func = pd.DataFrame(func_rows)
func_tsv = os.path.join(OUT_DIR, "Funannotate_Functional_Annotation_Summary.tsv")
df_func.to_csv(func_tsv, sep="\t", index=False)

df_vir = pd.DataFrame(vir_rows)
vir_tsv = os.path.join(OUT_DIR, "Virulence_and_Antifungal_Target_Counts.tsv")
df_vir.to_csv(vir_tsv, sep="\t", index=False)

print("\n=== FUNCTIONAL ANNOTATION SUMMARY (FIRST 10 & SUMMARY STATS) ===")
print(df_func.head(10).to_string(index=False))
print(f"\nMean annotated genes across {len(df_func)} strains: {df_func['Functionally_Annotated_Pct'].mean():.2f}%")
print(f"[OK] Saved -> {func_tsv}")
print(f"[OK] Saved -> {vir_tsv}")
