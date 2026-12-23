"""
Praktik Replikasi dan Audit Forensik MANOVA Dua Arah & Analisis Fungsi Diskriminan (DDA)
Artikel Utama: Nyhus Hagum, C., Tonnessen, E., & Shalfawi, S. A. I. (2022). PLOS ONE, 17(2), e0263575.
DOI: 10.1371/journal.pone.0263575
Kelompok Josjis - Program Studi S1 Matematika, FMIPA, Universitas Negeri Surabaya (UNESA)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import linalg, stats

# Konfigurasi tipografi grafik publikasi ilmiah
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

DVS = ["DEP", "VIG", "SYM", "SLE", "STR", "FAT"]
DV_LABELS = {
    "DEP": "Depression (Y1)",
    "VIG": "Vigour [Rev] (Y2)",
    "SYM": "Physical Symptoms (Y3)",
    "SLE": "Sleep Disturbances (Y4)",
    "STR": "Stress (Y5)",
    "FAT": "Fatigue (Y6)",
}


def design_matrix_type3(fA: np.ndarray, fB: np.ndarray) -> tuple[np.ndarray, dict[str, slice]]:
    """Bangun matriks desain penuh X dengan pengkodean sum-to-zero (efek Tipe III ortogonal)."""
    levA = np.sort(np.unique(fA))
    levB = np.sort(np.unique(fB))
    a, b = len(levA), len(levB)
    n = len(fA)

    cols = [np.ones((n, 1))]
    idx = 1

    # Efek utama A (a - 1 kolom): +1 untuk taraf i, -1 untuk taraf terakhir a
    colA = np.zeros((n, a - 1))
    for j_idx, lv in enumerate(levA[:-1]):
        colA[fA == lv, j_idx] = 1.0
        colA[fA == levA[-1], j_idx] = -1.0
    cols.append(colA)
    slA = slice(idx, idx + (a - 1))
    idx += a - 1

    # Efek utama B (b - 1 kolom)
    colB = np.zeros((n, b - 1))
    for k_idx, lv in enumerate(levB[:-1]):
        colB[fB == lv, k_idx] = 1.0
        colB[fB == levB[-1], k_idx] = -1.0
    cols.append(colB)
    slB = slice(idx, idx + (b - 1))
    idx += b - 1

    # Interaksi A x B ((a - 1)(b - 1) kolom)
    colAB = np.zeros((n, (a - 1) * (b - 1)))
    c = 0
    for j_idx in range(a - 1):
        for k_idx in range(b - 1):
            colAB[:, c] = colA[:, j_idx] * colB[:, k_idx]
            c += 1
    cols.append(colAB)
    slAB = slice(idx, idx + (a - 1) * (b - 1))

    X = np.hstack(cols)
    return X, {"A": slA, "B": slB, "AB": slAB}


def rao_f_wilks(lam: float, p: int, vh: int, ve: int) -> tuple[float, float, float, float]:
    """Aproksimasi F Rao (eksak bila min(p, vh) <= 2) untuk Wilks' Lambda (Rencher & Christensen, 2012)."""
    df1 = float(p * vh)
    denom_t = p**2 + vh**2 - 5
    if p * vh == 2 or denom_t <= 0:
        t = 1.0
    else:
        t = math.sqrt((p**2 * vh**2 - 4.0) / denom_t)
    w = ve + vh - 0.5 * (p + vh + 1.0)
    df2 = w * t - 0.5 * (p * vh - 2.0)
    lam_t = lam ** (1.0 / t)
    f_val = ((1.0 - lam_t) / lam_t) * (df2 / df1)
    p_val = float(1.0 - stats.f.cdf(f_val, df1, df2))
    return f_val, df1, df2, p_val


def pillai_f(V: float, p: int, vh: int, ve: int) -> tuple[float, float, float, float]:
    """Aproksimasi F Pillai untuk Pillai's Trace V^(s) (Rencher & Christensen, 2012)."""
    s = min(p, vh)
    m = 0.5 * (abs(p - vh) - 1.0)
    n_par = 0.5 * (ve - p - 1.0)
    df1 = float(s * (2.0 * m + s + 1.0))
    df2 = float(s * (2.0 * n_par + s + 1.0))
    f_val = (V / (s - V)) * (df2 / df1)
    p_val = float(1.0 - stats.f.cdf(f_val, df1, df2))
    return f_val, df1, df2, p_val


def hotelling_f(U: float, p: int, vh: int, ve: int) -> tuple[float, float, float, float]:
    """Aproksimasi F Pillai-Samson untuk Lawley-Hotelling Trace U^(s) (Rencher & Christensen, 2012, Pers. 6.32)."""
    s = min(p, vh)
    if s == 1:
        df1 = float(p * vh)
        df2 = float(ve - p + 1)
        f_val = U * (df2 / df1)
    else:
        m = 0.5 * (abs(p - vh) - 1.0)
        n_par = 0.5 * (ve - p - 1.0)
        df1 = float(s * (2.0 * m + s + 1.0))
        df2 = float(2.0 * (s * n_par + 1.0))
        f_val = (2.0 * (s * n_par + 1.0) * U) / ((s**2) * (2.0 * m + s + 1.0))
    p_val = float(1.0 - stats.f.cdf(f_val, df1, df2))
    return f_val, df1, df2, p_val


def roy_upper_f(theta: float, p: int, vh: int, ve: int) -> tuple[float, float, float, float]:
    """Batas atas F untuk Roy's Largest Root theta = lambda_1 (sesuai SPSS)."""
    r = max(p, vh)
    df1 = float(r)
    df2 = float(ve - r + vh)
    f_val = theta * (df2 / df1)
    p_val = float(1.0 - stats.f.cdf(f_val, df1, df2))
    return f_val, df1, df2, p_val


def run_type3_manova(Y: np.ndarray, fA: np.ndarray, fB: np.ndarray) -> dict:
    """Jalankan MANOVA Dua Arah Tipe III eksak: matriks H, E, nilai eigen, dan 4 statistik uji."""
    X, slices = design_matrix_type3(fA, fB)
    n, q = X.shape
    p = Y.shape[1]
    ve = n - q

    XtX_inv = linalg.inv(X.T @ X)
    B_hat = XtX_inv @ X.T @ Y
    resid = Y - X @ B_hat
    E = resid.T @ resid

    E_inv = linalg.inv(E)
    results: dict = {"n": n, "p": p, "ve": ve, "E": E, "resid": resid, "effects": {}}

    for eff_name, sl in slices.items():
        idx = list(range(sl.start, sl.stop))
        vh = len(idx)
        C = np.zeros((vh, q))
        for r_i, col_i in enumerate(idx):
            C[r_i, col_i] = 1.0
        CB = C @ B_hat
        middle = linalg.inv(C @ XtX_inv @ C.T)
        H = CB.T @ middle @ CB

        # Nilai eigen riil tak-negatif dari E^(-1) H (via matriks simetris E^(-1/2) H E^(-1/2))
        E_sqrt_inv = linalg.fractional_matrix_power(E, -0.5).real
        sym_mat = E_sqrt_inv @ H @ E_sqrt_inv
        eigvals_all = np.sort(np.maximum(linalg.eigvalsh(sym_mat), 0.0))[::-1]
        s = min(p, vh)
        eigs = eigvals_all[:s]

        wilks = float(np.prod(1.0 / (1.0 + eigs)))
        pillai = float(np.sum(eigs / (1.0 + eigs)))
        hotelling = float(np.sum(eigs))
        roy_lambda1 = float(eigs[0])  # SPSS melaporkan Roy's Largest Root = lambda_1

        fw, df1w, df2w, pw = rao_f_wilks(wilks, p, vh, ve)
        fp, df1p, df2p, pp = pillai_f(pillai, p, vh, ve)
        fh, df1h, df2h, ph = hotelling_f(hotelling, p, vh, ve)
        fr, df1r, df2r, pr = roy_upper_f(roy_lambda1, p, vh, ve)

        results["effects"][eff_name] = {
            "vh": vh,
            "s": s,
            "H": H,
            "eigenvalues": [float(x) for x in eigs],
            "wilks": {"value": wilks, "F": fw, "df1": df1w, "df2": df2w, "p": pw, "eta_p2": 1.0 - wilks ** (1.0 / s)},
            "pillai": {"value": pillai, "F": fp, "df1": df1p, "df2": df2p, "p": pp, "eta_p2": pillai / s},
            "hotelling": {"value": hotelling, "F": fh, "df1": df1h, "df2": df2h, "p": ph, "eta_p2": (hotelling / s) / (1.0 + hotelling / s)},
            "roy": {"value": roy_lambda1, "theta": roy_lambda1 / (1.0 + roy_lambda1), "F": fr, "df1": df1r, "df2": df2r, "p": pr},
        }
    return results


def box_m_test(Y: np.ndarray, cell_labels: np.ndarray) -> dict:
    """Uji Box's M dengan aproksimasi F Box (Rencher & Christensen, 2012, Persamaan 7.23-7.27)."""
    p = Y.shape[1]
    groups = np.unique(cell_labels)
    valid_groups = []
    nis = []
    covs = []
    logdets = {}
    excluded = []

    for g in groups:
        Yg = Y[cell_labels == g]
        ni = Yg.shape[0]
        if ni <= p:
            excluded.append((str(g), int(ni)))
            continue
        Sg = np.cov(Yg, rowvar=False, ddof=1)
        sign, ld = np.linalg.slogdet(Sg)
        if sign <= 0:
            excluded.append((str(g), int(ni)))
            continue
        valid_groups.append(str(g))
        nis.append(ni)
        covs.append(Sg)
        logdets[str(g)] = {"n": int(ni), "logdet": float(ld)}

    k = len(valid_groups)
    nu_list = [ni - 1 for ni in nis]
    nu_E = sum(nu_list)
    S_pool = sum(nu * S for nu, S in zip(nu_list, covs)) / nu_E
    _, ld_pool = np.linalg.slogdet(S_pool)

    M = nu_E * ld_pool - sum(nu * logdets[g]["logdet"] for nu, g in zip(nu_list, valid_groups))

    sum_inv = sum(1.0 / nu for nu in nu_list) - (1.0 / nu_E)
    sum_inv2 = sum(1.0 / (nu**2) for nu in nu_list) - (1.0 / (nu_E**2))

    c1 = ((2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))) * sum_inv
    c2 = ((p - 1) * (p + 2) / (6 * (k - 1))) * sum_inv2

    df1 = 0.5 * p * (p + 1) * (k - 1)
    if c2 > c1**2:
        df2 = (df1 + 2.0) / (c2 - c1**2)
        b_par = df1 / (1.0 - c1 - df1 / df2)
        F_val = M / b_par
    else:
        df2 = (df1 + 2.0) / (c1**2 - c2)
        a_par = df2 / (1.0 - c1 + 2.0 / df2)
        F_val = (df2 * M) / (df1 * (a_par - M))

    p_val = float(1.0 - stats.f.cdf(F_val, df1, df2))
    return {
        "M": float(M),
        "F": float(F_val),
        "df1": float(df1),
        "df2": float(df2),
        "p": p_val,
        "k_valid": k,
        "excluded_cells": excluded,
        "logdet_pooled": float(ld_pool),
        "cells": logdets,
    }


def mardia_and_mahalanobis(X_mat: np.ndarray) -> dict:
    """Uji kemencengan & keruncingan multivariat Mardia (1970) serta jarak kuadrat Mahalanobis."""
    n, p = X_mat.shape
    mean = X_mat.mean(axis=0)
    Xc = X_mat - mean
    # Mardia memakai matriks kovarians MLE (pembagi n) untuk b1p dan b2p, serta S (n-1) untuk D^2 klasik
    S_mle = (Xc.T @ Xc) / n
    S_unb = (Xc.T @ Xc) / (n - 1)

    G = Xc @ linalg.inv(S_mle) @ Xc.T  # matriks Gram Mahalanobis (n x n)
    b1p = float(np.sum(G**3) / (n**2))
    b2p = float(np.sum(np.diag(G) ** 2) / n)

    df_skew = int(p * (p + 1) * (p + 2) // 6)
    # Koreksi sampel kecil Mardia untuk skewness
    k_corr = ((p + 1) * (n + 1) * (n + 3)) / (n * ((n + 1) * (p + 1) - 6))
    chi2_skew = float(n * b1p * k_corr / 6.0)
    p_skew = float(1.0 - stats.chi2.cdf(chi2_skew, df_skew))

    expected_kurt = p * (p + 2)
    var_kurt = 8.0 * p * (p + 2) / n
    z_kurt = float((b2p - expected_kurt) / math.sqrt(var_kurt))
    p_kurt = float(2.0 * (1.0 - stats.norm.cdf(abs(z_kurt))))

    d2_unb = np.sum((Xc @ linalg.inv(S_unb)) * Xc, axis=1)
    crit_001 = float(stats.chi2.ppf(0.999, p))
    outliers_idx = np.where(d2_unb > crit_001)[0]

    return {
        "n": n,
        "p": p,
        "b1p_skewness": b1p,
        "chi2_skew": chi2_skew,
        "df_skew": df_skew,
        "p_skew": p_skew,
        "b2p_kurtosis": b2p,
        "expected_kurtosis": expected_kurt,
        "z_kurt": z_kurt,
        "p_kurt": p_kurt,
        "d2": d2_unb,
        "d2_min": float(d2_unb.min()),
        "d2_max": float(d2_unb.max()),
        "d2_mean": float(d2_unb.mean()),
        "d2_crit_001": crit_001,
        "outliers_count": int(len(outliers_idx)),
        "outlier_positions": [int(i) for i in outliers_idx],
    }


def descriptive_discriminant_gender(Y: np.ndarray, gender: np.ndarray) -> dict:
    """Replikasi eksak Descriptive Discriminant Analysis (DDA) Tabel 5 untuk faktor Gender."""
    g1 = Y[gender == 1]  # Male (n=308)
    g2 = Y[gender == 2]  # Female (n=298)
    n1, n2 = len(g1), len(g2)
    n, p = len(Y), Y.shape[1]

    m1, m2 = g1.mean(axis=0), g2.mean(axis=0)
    m_all = Y.mean(axis=0)

    E = (g1 - m1).T @ (g1 - m1) + (g2 - m2).T @ (g2 - m2)
    H = n1 * np.outer(m1 - m_all, m1 - m_all) + n2 * np.outer(m2 - m_all, m2 - m_all)
    S_within = E / (n - 2)

    # Vektor diskriminan mentah a proporsional terhadap S_within^(-1) (m2 - m1) (arah positif = Female > Male)
    a_raw = linalg.solve(S_within, m2 - m1)
    # Normalisasi agar varians dalam-kelompok skor diskriminan bernilai 1 (standar SPSS DISCRIMINANT)
    var_within_score = float(a_raw.T @ S_within @ a_raw)
    a_can = a_raw / math.sqrt(var_within_score)

    scores = (Y - m_all) @ a_can
    std_within_vars = np.sqrt(np.diag(S_within))
    std_coeffs = a_can * std_within_vars

    # Koefisien struktur r_s: korelasi dalam-kelompok antara tiap variabel Y_j dan skor fungsi diskriminan
    Xc_within = Y.copy()
    Xc_within[gender == 1] -= m1
    Xc_within[gender == 2] -= m2
    sc_within = Xc_within @ a_can
    rs = np.array([np.corrcoef(Xc_within[:, j], sc_within)[0, 1] for j in range(p)])

    lam = float(linalg.det(E) / linalg.det(E + H))
    # Transformasi Chi-square Bartlett untuk DDA (SPSS Wilks' Lambda test of functions): -(n - 1 - (p + k)/2) ln(Lambda)
    chi2_bart = -(n - 1.0 - 0.5 * (p + 2.0)) * math.log(lam)
    p_chi2 = float(1.0 - stats.chi2.cdf(chi2_bart, p))
    rc2 = 1.0 - lam

    z_male = scores[gender == 1]
    z_female = scores[gender == 2]
    f_score, p_score = stats.f_oneway(z_male, z_female)
    sd_pooled_total = math.sqrt(((n1 - 1) * z_male.var(ddof=1) + (n2 - 1) * z_female.var(ddof=1)) / (n1 + n2 - 2))
    cohen_d = float((z_female.mean() - z_male.mean()) / sd_pooled_total)

    return {
        "n": n,
        "n_male": n1,
        "n_female": n2,
        "wilks_lambda": lam,
        "chi2": float(chi2_bart),
        "df": p,
        "p": p_chi2,
        "Rc2": rc2,
        "raw_coeffs": [float(x) for x in a_can],
        "standardized_coeffs": [float(x) for x in std_coeffs],
        "structure_rs": [float(x) for x in rs],
        "structure_rs2": [float(x**2) for x in rs],
        "centroid_male": float(z_male.mean()),
        "sd_male": float(z_male.std(ddof=1)),
        "centroid_female": float(z_female.mean()),
        "sd_female": float(z_female.std(ddof=1)),
        "F_anova_scores": float(f_score),
        "df_anova": (1, n - 2),
        "cohen_d": cohen_d,
        "scores_male": z_male,
        "scores_female": z_female,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    xlsx_dst = out_dir / "S1_Dataset_Hagum_2022.xlsx"
    if not xlsx_dst.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {xlsx_dst}")

    df_raw = pd.read_excel(xlsx_dst)
    df = df_raw.replace(-999, np.nan).copy()
    df.to_csv(out_dir / "dataset_bersih_hagum2022.csv", index=False)

    # 1. Matriks korelasi bivariat Pearson per Gender (replikasi S1 Table)
    corr_male = df[df["Gender"] == 1][DVS].corr()
    corr_female = df[df["Gender"] == 2][DVS].corr()

    # 2. Keempat model Factorial MANOVA (replikasi Tabel 4)
    models_spec = [
        ("MANOVA_1_TV_x_Gender", "Training hour group", "Gender", {1: "5-10h", 2: "10-15h", 3: ">=15h"}, {1: "Male", 2: "Female"}),
        ("MANOVA_2_TV_x_SchoolYear", "Training hour group", "Level", {1: "5-10h", 2: "10-15h", 3: ">=15h"}, {1: "Year 1", 2: "Year 2", 3: "Year 3"}),
        ("MANOVA_3_TV_x_SportType", "Training hour group", "Sport type", {1: "5-10h", 2: "10-15h", 3: ">=15h"}, {1: "Soccer", 2: "Team/Ball", 3: "Endurance", 4: "Weight", 5: "Other"}),
        ("MANOVA_4_TV_x_Program", "Training hour group", "Program", {1: "5-10h", 2: "10-15h", 3: ">=15h"}, {1: "General (SGS)", 2: "Sports (SPE)"}),
    ]

    manova_summary = {}
    boxm_summary = {}

    for m_key, colA, colB, mapA, mapB in models_spec:
        sub = df[[colA, colB] + DVS].dropna().copy()
        Y = sub[DVS].to_numpy(dtype=float)
        fA = sub[colA].to_numpy(dtype=int)
        fB = sub[colB].to_numpy(dtype=int)
        cells = np.array([f"{mapA[a]} | {mapB[b]}" for a, b in zip(fA, fB)])

        res = run_type3_manova(Y, fA, fB)
        bm = box_m_test(Y, cells)
        boxm_summary[m_key] = bm

        # Simpan versi serializable JSON
        manova_summary[m_key] = {
            "n": res["n"],
            "ve": res["ve"],
            "E_matrix": np.round(res["E"], 4).tolist(),
            "box_m": bm,
            "effects": {
                k: {
                    "vh": v["vh"],
                    "s": v["s"],
                    "H_matrix": np.round(v["H"], 4).tolist(),
                    "eigenvalues": [round(x, 6) for x in v["eigenvalues"]],
                    "wilks": {kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in v["wilks"].items()},
                    "pillai": {kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in v["pillai"].items()},
                    "hotelling": {kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in v["hotelling"].items()},
                    "roy": {kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in v["roy"].items()},
                }
                for k, v in res["effects"].items()
            },
        }
        if m_key == "MANOVA_1_TV_x_Gender":
            resid_m1 = res["resid"]
            ids_m1 = df.loc[sub.index, "ID"].to_numpy()

    # 3. Audit Normalitas Multivariat Mardia & Jarak Mahalanobis pada residu dalam-sel MANOVA 1 DAN data penuh N=608
    mardia_resid_m1 = mardia_and_mahalanobis(resid_m1)
    mardia_full = mardia_and_mahalanobis(df[DVS].dropna().to_numpy(dtype=float))
    outlier_athlete_ids_m1 = [int(ids_m1[i]) for i in mardia_resid_m1["outlier_positions"]]

    # 4. Descriptive Discriminant Analysis (DDA) untuk Gender (replikasi Tabel 5, n = 606)
    sub_g = df[["Gender"] + DVS].dropna()
    dda_g = descriptive_discriminant_gender(
        sub_g[DVS].to_numpy(dtype=float),
        sub_g["Gender"].to_numpy(dtype=int),
    )

    # 5. Analisis Interaksi TV x School Year pada skor komposit interaksi asli penulis ('intcomp') + Uji Sensitivitas Pencilan
    sub_int = df[["ID", "Training hour group", "Level", "intcomp"] + DVS].dropna().copy()
    int_means = sub_int.groupby(["Training hour group", "Level"])["intcomp"].agg(["count", "mean", "std"]).reset_index()

    res_m2_full = run_type3_manova(
        sub_int[DVS].to_numpy(dtype=float),
        sub_int["Training hour group"].to_numpy(dtype=int),
        sub_int["Level"].to_numpy(dtype=int),
    )
    mardia_m2 = mardia_and_mahalanobis(res_m2_full["resid"])
    keep_mask_m2 = mardia_m2["d2"] <= mardia_m2["d2_crit_001"]
    res_m2_no_out = run_type3_manova(
        sub_int.loc[keep_mask_m2, DVS].to_numpy(dtype=float),
        sub_int.loc[keep_mask_m2, "Training hour group"].to_numpy(dtype=int),
        sub_int.loc[keep_mask_m2, "Level"].to_numpy(dtype=int),
    )
    print("Sensitivitas Interaksi MANOVA 2 tanpa pencilan Mahalanobis:",
          f"Outliers dihapus = {(~keep_mask_m2).sum()},",
          "Wilks =", round(res_m2_no_out["effects"]["AB"]["wilks"]["value"], 4),
          "F =", round(res_m2_no_out["effects"]["AB"]["wilks"]["F"], 4),
          "p =", round(res_m2_no_out["effects"]["AB"]["wilks"]["p"], 4))

    # ========================================================================
    # PEMBUATAN 5 GRAFIK OUTPUT RESOLUSI TINGGI UNTUK LAPORAN LATEX
    # ========================================================================

    # --- Gambar 1: Heatmap Korelasi Bivariat Terbelah (Male di atas diagonal, Female di bawah diagonal) ---
    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    comb_corr = np.eye(len(DVS))
    for i in range(len(DVS)):
        for j in range(len(DVS)):
            if i < j:
                comb_corr[i, j] = corr_male.iloc[i, j]
            elif i > j:
                comb_corr[i, j] = corr_female.iloc[i, j]
    im = ax.imshow(comb_corr, cmap="RdYlBu_r", vmin=-0.15, vmax=0.75)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Koefisien Korelasi Pearson (r)")

    short_labels = ["DEP (Y1)", "VIG (Y2)", "SYM (Y3)", "SLE (Y4)", "STR (Y5)", "FAT (Y6)"]
    ax.set_xticks(range(len(DVS)), labels=short_labels, rotation=25, ha="right")
    ax.set_yticks(range(len(DVS)), labels=short_labels)
    for i in range(len(DVS)):
        for j in range(len(DVS)):
            val = comb_corr[i, j]
            txt = "1.000" if i == j else f"{val:.3f}"
            color = "white" if val > 0.48 or i == j else "#1a1a1a"
            weight = "bold" if (i != j and abs(val) < 0.05) or val > 0.50 else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=9, fontweight=weight)
    ax.set_title("Matriks Korelasi MTDS-N: Pria di Atas Diagonal (n=308) | Wanita di Bawah Diagonal (n=298)")
    fig.savefig(out_dir / "fig1_matriks_korelasi.png")
    plt.close(fig)

    # --- Gambar 2: Q-Q Plot Chi-Square Residu & Deteksi Pencilan Multivariat Mahalanobis ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    d2_res = mardia_resid_m1["d2"]
    d2_sorted = np.sort(d2_res)
    n_m1 = len(d2_sorted)
    probs = (np.arange(1, n_m1 + 1) - 0.5) / n_m1
    theo_q = stats.chi2.ppf(probs, df=6)
    crit = mardia_resid_m1["d2_crit_001"]

    ax1.scatter(theo_q, d2_sorted, s=16, alpha=0.72, color="#1f5aa6", edgecolor="none", label="Residu Atlet (n=591)")
    max_lim = max(theo_q.max(), d2_sorted.max()) * 1.04
    ax1.plot([0, max_lim], [0, max_lim], color="#c0392b", linestyle="--", linewidth=1.4, label="Garis Referensi y = x")
    ax1.axhline(crit, color="#d35400", linestyle=":", linewidth=1.3, label=f"Batas Kritis Chi2(6; 0.001) = {crit:.2f}")
    ax1.set_xlabel("Kuantil Teoretis Chi-Square (df = 6)")
    ax1.set_ylabel("Jarak Kuadrat Mahalanobis Residu (D^2)")
    ax1.set_title(
        f"(a) Chi-Square Q-Q Plot Residu MANOVA 1\n"
        f"Mardia b1p={mardia_resid_m1['b1p_skewness']:.2f} (p<0.001), b2p={mardia_resid_m1['b2p_kurtosis']:.2f} (p<0.001)"
    )
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.25)

    is_out = d2_res > crit
    ax2.scatter(ids_m1[~is_out], d2_res[~is_out], s=14, alpha=0.65, color="#2c7bb6", label="Pengamatan Normal")
    ax2.scatter(ids_m1[is_out], d2_res[is_out], s=38, color="#d7191c", zorder=4, label=f"Pencilan Multivariat ({is_out.sum()} atlet)")
    for x_id, y_d2 in zip(ids_m1[is_out], d2_res[is_out]):
        ax2.annotate(f"ID {x_id}", (x_id, y_d2), textcoords="offset points", xytext=(4, 3), fontsize=7.5, color="#900c3f")
    ax2.axhline(crit, color="#d35400", linestyle="--", linewidth=1.3)
    ax2.axhline(6.0, color="#27ae60", linestyle="-.", linewidth=1.0, label="Harapan Teoretis E[D^2] = p = 6")
    ax2.set_xlabel("ID Atlet Pelajar")
    ax2.set_ylabel("Jarak Kuadrat Mahalanobis Residu (D^2)")
    ax2.set_title("(b) Deteksi Pencilan Multivariat Residu (D^2 > 22.46)")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_diagnostik_mahalanobis_mardia.png")
    plt.close(fig)

    # --- Gambar 3: Audit Box's M Lintas 4 Model & Log-Determinan Kovarians Sel ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    m_labels = ["MANOVA 1\n(TV x Gender)", "MANOVA 2\n(TV x Year)", "MANOVA 3\n(TV x Sport)", "MANOVA 4\n(TV x Program)"]
    m_keys = [m[0] for m in models_spec]
    neg_log10_p = [-math.log10(max(boxm_summary[k]["p"], 1e-12)) for k in m_keys]
    bar_colors = ["#2b8cbe" if boxm_summary[k]["p"] >= 0.001 else "#de2d26" for k in m_keys]

    bars = ax1.bar(m_labels, neg_log10_p, color=bar_colors, width=0.55, edgecolor="#222222", linewidth=0.7)
    ax1.axhline(-math.log10(0.001), color="#c0392b", linestyle="--", linewidth=1.4, label="Ambang Penulis p = 0.001 (-log10 p = 3.0)")
    ax1.axhline(-math.log10(0.05), color="#e67e22", linestyle=":", linewidth=1.2, label="Ambang Klasik p = 0.05 (-log10 p = 1.3)")
    for b_rect, k in zip(bars, m_keys):
        bm = boxm_summary[k]
        p_txt = f"M={bm['M']:.1f}\np={bm['p']:.4f}" if bm["p"] >= 0.0001 else f"M={bm['M']:.1f}\np<0.0001"
        ax1.text(b_rect.get_x() + b_rect.get_width() / 2, b_rect.get_height() + 0.12, p_txt, ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(0, max(neg_log10_p) + 1.4)
    ax1.set_ylabel("-log10(p-value) Uji Box's M")
    ax1.set_title("(a) Audit Uji Box's M pada Keempat Model Faktorial")
    ax1.legend(loc="upper left")
    ax1.grid(axis="y", alpha=0.25)

    cells_m2 = boxm_summary["MANOVA_2_TV_x_SchoolYear"]["cells"]
    ld_pool_m2 = boxm_summary["MANOVA_2_TV_x_SchoolYear"]["logdet_pooled"]
    ns_m2 = [v["n"] for v in cells_m2.values()]
    lds_m2 = [v["logdet"] for v in cells_m2.values()]
    names_m2 = list(cells_m2.keys())
    ax2.scatter(ns_m2, lds_m2, s=55, color="#1b7837", edgecolor="black", zorder=3)
    custom_offsets = {
        "10-15h | Year 2": (-46, 7),
        ">=15h | Year 1": (5, -10),
        "10-15h | Year 1": (5, 5),
        "5-10h | Year 2": (-52, -12),
        "5-10h | Year 1": (6, 4),
    }
    for nm, x_n, y_ld in zip(names_m2, ns_m2, lds_m2):
        ofs = custom_offsets.get(nm, (5, 4))
        ax2.annotate(nm, (x_n, y_ld), textcoords="offset points", xytext=ofs, fontsize=7.5)
    ax2.axhline(ld_pool_m2, color="#762a83", linestyle="--", linewidth=1.3, label=f"ln|S_pooled| = {ld_pool_m2:.2f}")
    ax2.set_xlim(33, 93)
    ax2.set_ylim(-5.45, -2.80)
    ax2.set_xlabel("Ukuran Sampel Sel (n_ij)")
    ax2.set_ylabel("Log-Determinan Kovarians Sel ln|S_ij|")
    ax2.set_title("(b) Dispersi ln|S_ij| terhadap Ukuran Sel (MANOVA 2)")
    ax2.legend(loc="upper left")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_boxm_log_determinan.png")
    plt.close(fig)

    # --- Gambar 4: Analisis Fungsi Diskriminan Deskriptif (DDA) Faktor Gender ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    y_pos = np.arange(len(DVS))
    height = 0.36
    std_c = dda_g["standardized_coeffs"]
    str_r = dda_g["structure_rs"]

    ax1.barh(y_pos - height / 2, std_c, height=height, color="#2b5c8f", label="Koefisien Terstandar (b*)")
    ax1.barh(y_pos + height / 2, str_r, height=height, color="#e08214", label="Koefisien Struktur (r_s)")
    ax1.axvline(0, color="black", linewidth=0.8)
    ax1.set_yticks(y_pos, labels=[DV_LABELS[d] for d in DVS])
    ax1.invert_yaxis()
    ax1.set_xlabel("Nilai Koefisien Diskriminan")
    ax1.set_title("(a) Bobot Diskriminan & Koefisien Struktur")
    ax1.legend(loc="lower right")
    ax1.grid(axis="x", alpha=0.25)

    bins = np.linspace(-2.8, 3.4, 28)
    ax2.hist(dda_g["scores_male"], bins=bins, density=True, alpha=0.55, color="#2166ac", label=f"Pria (M={dda_g['centroid_male']:.2f}, SD={dda_g['sd_male']:.2f})")
    ax2.hist(dda_g["scores_female"], bins=bins, density=True, alpha=0.55, color="#b2182b", label=f"Wanita (M={dda_g['centroid_female']:.2f}, SD={dda_g['sd_female']:.2f})")
    xg = np.linspace(-2.8, 3.4, 250)
    ax2.plot(xg, stats.norm.pdf(xg, dda_g["centroid_male"], dda_g["sd_male"]), color="#053061", linewidth=1.8)
    ax2.plot(xg, stats.norm.pdf(xg, dda_g["centroid_female"], dda_g["sd_female"]), color="#67001f", linewidth=1.8)
    ax2.axvline(dda_g["centroid_male"], color="#053061", linestyle="--", linewidth=1.3)
    ax2.axvline(dda_g["centroid_female"], color="#67001f", linestyle="--", linewidth=1.3)
    ax2.set_xlabel("Skor Komposit Fungsi Diskriminan (z)")
    ax2.set_ylabel("Kerapatan (Density)")
    ax2.set_title(f"(b) Distribusi Skor DDA (Lambda={dda_g['wilks_lambda']:.3f}, d={dda_g['cohen_d']:.2f})")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.25)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "fig4_dda_gender.png")
    plt.close(fig)

    # --- Gambar 5: Plot Profil Interaksi Volume Latihan x Tingkat Kelas (MANOVA 2) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    tv_styles = [
        (1, "5-10 jam/minggu", "#1b9e77", "o"),
        (2, "10-15 jam/minggu", "#d95f02", "s"),
        (3, ">= 15 jam/minggu", "#7570b3", "^"),
    ]
    x_years = [1, 2, 3]
    for tv_code, tv_lbl, col, mk in tv_styles:
        rows_tv = int_means[int_means["Training hour group"] == tv_code].sort_values("Level")
        means = rows_tv["mean"].to_numpy()
        sems = rows_tv["std"].to_numpy() / np.sqrt(rows_tv["count"].to_numpy())
        ci95 = 1.96 * sems
        ax1.errorbar(x_years, means, yerr=ci95, label=tv_lbl, color=col, marker=mk, linewidth=1.8, capsize=4)
    ax1.axhline(0, color="gray", linestyle=":", linewidth=1.0)
    ax1.set_xticks(x_years, labels=["Tahun 1\n(Kelas 10)", "Tahun 2\n(Kelas 11)", "Tahun 3\n(Kelas 12)"])
    ax1.set_ylabel("Rata-rata Skor Komposit Interaksi (95% CI)")
    ax1.set_title("(a) Interaksi Volume Latihan x Tahun Studi (Komposit DDA)")
    ax1.legend(loc="best")
    ax1.grid(alpha=0.25)

    # Panel (b): Subskala utama pendorong interaksi (Physical Symptoms SYM)
    sym_means = sub_int.groupby(["Training hour group", "Level"])["SYM"].agg(["count", "mean", "std"]).reset_index()
    for tv_code, tv_lbl, col, mk in tv_styles:
        rows_tv = sym_means[sym_means["Training hour group"] == tv_code].sort_values("Level")
        means = rows_tv["mean"].to_numpy()
        sems = rows_tv["std"].to_numpy() / np.sqrt(rows_tv["count"].to_numpy())
        ax2.errorbar(x_years, means, yerr=1.96 * sems, label=tv_lbl, color=col, marker=mk, linewidth=1.8, capsize=4)
    ax2.set_xticks(x_years, labels=["Tahun 1\n(Kelas 10)", "Tahun 2\n(Kelas 11)", "Tahun 3\n(Kelas 12)"])
    ax2.set_ylabel("Rata-rata Skor Physical Symptoms SYM (95% CI)")
    ax2.set_title("(b) Profil Interaksi pada Subskala Physical Symptoms (Y3)")
    ax2.legend(loc="best")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_interaksi_tv_schoolyear.png")
    plt.close(fig)

    # Simpan ringkasan lengkap ke JSON untuk audit angka presisi
    dda_serializable = {k: v for k, v in dda_g.items() if k not in ("scores_male", "scores_female")}
    mardia_res_serial = {k: v for k, v in mardia_resid_m1.items() if k != "d2"}
    mardia_res_serial["outlier_athlete_ids"] = outlier_athlete_ids_m1
    mardia_full_serial = {k: v for k, v in mardia_full.items() if k != "d2"}

    full_output = {
        "dataset_rows": int(len(df)),
        "correlations_male_n308": corr_male.round(4).to_dict(),
        "correlations_female_n298": corr_female.round(4).to_dict(),
        "mardia_residuals_manova1": mardia_res_serial,
        "mardia_raw_full_n608": mardia_full_serial,
        "manova_models": manova_summary,
        "dda_gender_n606": dda_serializable,
        "interaction_composite_cells": int_means.round(4).to_dict(orient="records"),
    }
    (out_dir / "hasil_replikasi_python.json").write_text(
        json.dumps(full_output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("BERHASIL! Seluruh perhitungan dan 5 grafik tersimpan di:", out_dir)


if __name__ == "__main__":
    main()
