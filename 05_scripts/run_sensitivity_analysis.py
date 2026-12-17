#!/usr/bin/env python3
import os
import glob
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy import stats

WORK_DIR = "/home/kuhle/Fungal_Funannotate_Work"
PAN_DIR = os.path.join(WORK_DIR, "pangenome_runs")
OUT_DIR = os.path.join(WORK_DIR, "manuscript_tables")
os.makedirs(OUT_DIR, exist_ok=True)

# Optional: add strain IDs here to also evaluate a "Strict_Assembly_QC" subset
# (e.g., strains with >200 contigs or <98.5% BUSCO completeness)
STRICT_QC_EXCLUDE = set()

def fit_heaps_law(pa_matrix, n_perm=200, seed=42):
    """
    Fit Heaps' law power-law decay: delta_N(n) = kappa * n^(-alpha)
    Returns parameter estimates, SE, 95% CIs, R^2, RMSE, and p-values.
    """
    rng = np.random.default_rng(seed)
    n_genomes = pa_matrix.shape[1]
    if n_genomes < 4:
        return {k: np.nan for k in [
            "Heaps_Kappa", "Heaps_Alpha", "Alpha_SE",
            "Alpha_95CI_Low", "Alpha_95CI_High",
            "Perm_Alpha_95CI_Low", "Perm_Alpha_95CI_High",
            "Model_R2", "Model_RMSE", "P_Value_Alpha_ne_0", "P_Value_Open_Alpha_lt_1"
        ]}

    mat = pa_matrix.to_numpy()
    xs = np.arange(2, n_genomes + 1, dtype=float)
    new_genes_perms = np.zeros((n_perm, len(xs)), dtype=float)
    perm_alphas = []

    power_fn = lambda n, kappa, alpha: kappa * (n ** (-alpha))

    for p in range(n_perm):
        order = rng.permutation(n_genomes)
        sub = mat[:, order]
        cum_present = np.cumsum(sub, axis=1) > 0
        sizes = cum_present.sum(axis=0)
        new_genes = np.diff(sizes).astype(float)
        new_genes_perms[p, :] = new_genes

        valid_p = new_genes > 0
        if valid_p.sum() >= 3:
            try:
                popt_p, _ = curve_fit(
                    power_fn, xs[valid_p], new_genes[valid_p],
                    p0=[max(new_genes[0], 10.0), 0.5],
                    bounds=([0.0, -2.0], [np.inf, 5.0]),
                    maxfev=5000
                )
                perm_alphas.append(popt_p[1])
            except Exception:
                pass

    mean_new = new_genes_perms.mean(axis=0)
    valid = mean_new > 0
    x_fit = xs[valid]
    y_fit = mean_new[valid]
    df_resid = len(x_fit) - 2

    popt, pcov = curve_fit(
        power_fn, x_fit, y_fit,
        p0=[max(y_fit[0], 10.0), 0.5],
        bounds=([0.0, -2.0], [np.inf, 5.0]),
        maxfev=10000
    )
    kappa_hat, alpha_hat = float(popt[0]), float(popt[1])
    se_alpha = float(np.sqrt(pcov[1, 1])) if np.isfinite(pcov[1, 1]) else np.nan

    # Model-fit goodness statistics (R^2 and RMSE)
    y_pred = power_fn(x_fit, kappa_hat, alpha_hat)
    residuals = y_fit - y_pred
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    rmse = float(np.sqrt(ss_res / len(x_fit)))

    # Parametric 95% CI & t-tests on alpha
    if df_resid > 0 and np.isfinite(se_alpha) and se_alpha > 0:
        t_crit = float(stats.t.ppf(0.975, df=df_resid))
        ci_low = alpha_hat - t_crit * se_alpha
        ci_high = alpha_hat + t_crit * se_alpha
        p_ne_0 = float(2.0 * stats.t.sf(abs(alpha_hat / se_alpha), df=df_resid))
        # One-sided test for H1: alpha < 1 (open pangenome)
        p_lt_1 = float(stats.t.cdf((alpha_hat - 1.0) / se_alpha, df=df_resid))
    else:
        ci_low = ci_high = p_ne_0 = p_lt_1 = np.nan

    # Non-parametric permutation 95% interval (2.5th - 97.5th percentile across permutations)
    if len(perm_alphas) >= 10:
        perm_low, perm_high = np.percentile(perm_alphas, [2.5, 97.5])
    else:
        perm_low = perm_high = np.nan

    return {
        "Heaps_Kappa": round(kappa_hat, 2),
        "Heaps_Alpha": round(alpha_hat, 4),
        "Alpha_SE": round(se_alpha, 4),
        "Alpha_95CI_Low": round(ci_low, 4),
        "Alpha_95CI_High": round(ci_high, 4),
        "Perm_Alpha_95CI_Low": round(float(perm_low), 4),
        "Perm_Alpha_95CI_High": round(float(perm_high), 4),
        "Model_R2": round(r2, 4),
        "Model_RMSE_Genes": round(rmse, 2),
        "P_Value_Alpha_ne_0": float(f"{p_ne_0:.3e}") if np.isfinite(p_ne_0) else np.nan,
        "P_Value_Open_Alpha_lt_1": float(f"{p_lt_1:.3e}") if np.isfinite(p_lt_1) else np.nan,
    }

def evaluate_cohort(df_gc, df_un, cols, dataset_label, analysis_type, excluded_strain):
    cols = [c for c in cols if c in df_gc.columns]
    n = len(cols)
    sub_gc = df_gc[cols]
    active = sub_gc.sum(axis=1) > 0
    pa = (sub_gc.loc[active] > 0).astype(int)
    occ = pa.sum(axis=1)

    soft_cutoff = (n - 1) if n < 20 else int(np.ceil(0.95 * n))
    strict_core = int((occ == n).sum())
    soft_core = int(((occ >= soft_cutoff) & (occ < n)).sum())
    shell = int(((occ >= 2) & (occ < soft_cutoff)).sum())
    cloud_og = int((occ == 1).sum())

    unassigned = 0
    if df_un is not None:
        for c in cols:
            if c in df_un.columns:
                unassigned += int(df_un[c].dropna().shape[0])

    cloud_total = cloud_og + unassigned
    total_ogs = strict_core + soft_core + shell + cloud_total

    fit_stats = fit_heaps_law(pa, n_perm=200, seed=42)
    alpha = fit_stats["Heaps_Alpha"]

    row = {
        "Dataset": dataset_label,
        "Analysis_Tier": analysis_type,
        "Excluded_Strain": excluded_strain,
        "Genomes_N": n,
        "Total_Orthogroups": total_ogs,
        "Strict_Core_Count": strict_core,
        "Strict_Core_Pct": round(100 * strict_core / total_ogs, 2),
        "Soft_Core_Count": soft_core,
        "Soft_Core_Pct": round(100 * soft_core / total_ogs, 2),
        "Shell_Count": shell,
        "Shell_Pct": round(100 * shell / total_ogs, 2),
        "Cloud_Count": cloud_total,
        "Cloud_Pct": round(100 * cloud_total / total_ogs, 2),
    }
    row.update(fit_stats)
    row["Pangenome_State"] = "Open (alpha < 1)" if (np.isfinite(alpha) and alpha < 1.0) else "Closed (alpha >= 1)"
    return row

datasets = [
    ("Dataset_1_SA_A_fumigatus", "1_*"),
    ("Dataset_2_Global_A_fumigatus", "2_*"),
    ("Dataset_3_SA_Section_Nigri", "3_*"),
    ("Dataset_4_Combined_Section_Nigri", "4_*"),
]

individual_rows = []
summary_rows = []

for label, pat in datasets:
    gc_files = sorted(glob.glob(os.path.join(PAN_DIR, pat, "**", "Orthogroups.GeneCount.tsv"), recursive=True))
    if not gc_files:
        continue
    df_gc = pd.read_csv(gc_files[-1], sep="\t")
    un_file = os.path.join(os.path.dirname(gc_files[-1]), "Orthogroups_UnassignedGenes.tsv")
    df_un = pd.read_csv(un_file, sep="\t") if os.path.isfile(un_file) else None

    all_cols = [c for c in df_gc.columns if c not in ("Orthogroup", "Total")]

    # 1. Primary QC-filtered baseline
    base_row = evaluate_cohort(df_gc, df_un, all_cols, label, "Primary_QC_Baseline", "None (Primary Cohort)")
    individual_rows.append(base_row)

    # 2. Optional Strict Assembly QC subset
    if STRICT_QC_EXCLUDE:
        strict_cols = [c for c in all_cols if c not in STRICT_QC_EXCLUDE]
        if len(strict_cols) >= 4 and len(strict_cols) < len(all_cols):
            dropped = ",".join(sorted(set(all_cols) - set(strict_cols)))
            individual_rows.append(
                evaluate_cohort(df_gc, df_un, strict_cols, label, "Strict_Assembly_QC", dropped)
            )

    # 3. Every individual Leave-One-Out (N-1) exclusion run
    loo_rows = []
    if len(all_cols) >= 5:
        for drop_s in all_cols:
            sub_cols = [c for c in all_cols if c != drop_s]
            r = evaluate_cohort(df_gc, df_un, sub_cols, label, "Leave_One_Out_Individual", drop_s)
            individual_rows.append(r)
            loo_rows.append(r)

        df_loo = pd.DataFrame(loo_rows)
        n_loo = len(df_loo)
        t_loo = stats.t.ppf(0.975, df=n_loo - 1)

        def mean_ci(series):
            m = series.mean()
            se = series.std(ddof=1) / np.sqrt(n_loo)
            return f"{m:.2f} ({m - t_loo * se:.2f}-{m + t_loo * se:.2f})"

        a_mean = df_loo["Heaps_Alpha"].mean()
        a_se = df_loo["Heaps_Alpha"].std(ddof=1) / np.sqrt(n_loo)

        summary_rows.append({
            "Dataset": label,
            "Baseline_N": len(all_cols),
            "Baseline_Strict_Core_Pct": base_row["Strict_Core_Pct"],
            "LOO_Strict_Core_Mean_95CI": mean_ci(df_loo["Strict_Core_Pct"]),
            "Baseline_Cloud_Pct": base_row["Cloud_Pct"],
            "LOO_Cloud_Mean_95CI": mean_ci(df_loo["Cloud_Pct"]),
            "Baseline_Alpha_95CI": f"{base_row['Heaps_Alpha']:.4f} ({base_row['Alpha_95CI_Low']:.4f}-{base_row['Alpha_95CI_High']:.4f})",
            "Baseline_R2": base_row["Model_R2"],
            "LOO_Alpha_Mean_95CI": f"{a_mean:.4f} ({a_mean - t_loo * a_se:.4f}-{a_mean + t_loo * a_se:.4f})",
            "LOO_R2_Min_Max": f"{df_loo['Model_R2'].min():.4f}-{df_loo['Model_R2'].max():.4f}",
            "All_LOO_Runs_Open": bool((df_loo["Heaps_Alpha"] < 1.0).all())
        })

df_indiv = pd.DataFrame(individual_rows)
indiv_tsv = os.path.join(OUT_DIR, "Sensitivity_Analysis_Individual_Runs.tsv")
df_indiv.to_csv(indiv_tsv, sep="\t", index=False)

df_sum = pd.DataFrame(summary_rows)
sum_tsv = os.path.join(OUT_DIR, "Sensitivity_Analysis_Summary_With_CIs.tsv")
df_sum.to_csv(sum_tsv, sep="\t", index=False)

print("=== SUMMARY WITH 95% CIs AND MODEL FIT ===")
print(df_sum.to_string(index=False))
print(f"\n[OK] Saved {len(df_indiv)} individual exclusion rows -> {indiv_tsv}")
print(f"[OK] Saved summary table -> {sum_tsv}")
