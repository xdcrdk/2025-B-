import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter, windows
from scipy.optimize import least_squares
from scipy.fft import fft, fftfreq
from scipy.interpolate import interp1d
import warnings
import pandas as pd
import datetime
import math
from pathlib import Path

np.random.seed(42)

output_dirs = ['out', 'out/tables']
for directory in output_dirs:
    os.makedirs(directory, exist_ok=True)
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

def ld():

    data1 = pd.read_excel('附件1.xlsx')
    data2 = pd.read_excel('附件2.xlsx')
        
    data1.columns = ['波数', '反射率']
    data2.columns = ['波数', '反射率']

    return {'data1': data1, 'data2': data2}

def ed(data_dict):
    
    data1 = data_dict['data1']
    data2 = data_dict['data2']

    print(f"\n附件1缺失值数量: {data1.isna().sum().sum()}")
    print(f"附件2缺失值数量: {data2.isna().sum().sum()}")
    
    stats1 = data1.describe()
    stats2 = data2.describe()
    stats1.to_csv(f'out/tables/附件1统计表格_{timestamp}.csv')
    stats2.to_csv(f'out/tables/附件2统计表格_{timestamp}.csv')
    
    return data_dict

def fip(data, prominence=5, distance=10, plot=True):

    data = data.sort_values('波数').reset_index(drop=True)

    peak_indices, _ = find_peaks(data['反射率'].values, prominence=prominence, distance=distance)
    peaks_wavenumber = data['波数'].values[peak_indices]

    return peak_indices, peaks_wavenumber

def ftte(
    data, theta_deg,
    d_min_um=20.0, d_max_um=80.0,     
    n_estimate=2.6, guess_ratio=0.30,
    widen_guess_ratio=0.60
):

    data = data.sort_values('波数').reset_index(drop=True)
    k_raw = data['波数'].values.astype(float)
    r_raw = data['反射率'].values.astype(float)

    from scipy.signal import savgol_filter, find_peaks
    N = len(r_raw)
    win = max(51, (N//50)*2+1)
    if win >= N: win = N - (1 - N % 2)
    baseline = savgol_filter(r_raw, window_length=max(5, win), polyorder=2)
    y = r_raw - baseline
    y = y - np.mean(y)

    pks, _ = find_peaks(y, prominence=np.std(y)*0.5, distance=10)
    opd_guess = None
    if len(pks) >= 3:
        ds = np.diff(k_raw[pks]); ds = ds[ds > 0]
        if len(ds) >= 2:
            delta_sigma = float(np.median(ds))
            if delta_sigma > 0: opd_guess = 1.0 / delta_sigma

    from numpy.fft import rfft, rfftfreq
    n_points = 2**14
    k_min, k_max = float(k_raw.min()), float(k_raw.max())
    k_u = np.linspace(k_min, k_max, n_points)
    r_u = np.interp(k_u, k_raw, y)
    r_u = r_u - np.mean(r_u)
    r_u *= np.hamming(len(r_u))

    Y = rfft(r_u)
    mag = np.abs(Y)
    dk = (k_max - k_min) / (n_points - 1)
    freq = rfftfreq(n_points, d=dk)
    mask_pos = freq > 0
    freq, mag = freq[mask_pos], mag[mask_pos]

    th = np.deg2rad(theta_deg)
    ncos = np.sqrt(n_estimate**2 - np.sin(th)**2)
    d_min_cm, d_max_cm = d_min_um*1e-4, d_max_um*1e-4
    opd_min, opd_max = 2.0*d_min_cm*ncos, 2.0*d_max_cm*ncos

    def bi(lo, hi):
        m = (freq >= lo) & (freq <= hi)
        if m.sum() < 3: return None, None
        f_seg, a_seg = freq[m], mag[m]
        idx = int(np.argmax(a_seg))
        return float(f_seg[idx]), float(a_seg[idx])

    f_phys, a_phys = bi(opd_min, opd_max)

    f_guess, a_guess = None, None
    used_ratio = guess_ratio
    if (opd_guess is not None) and (opd_guess > 0):
        g_lo, g_hi = (1.0 - guess_ratio)*opd_guess, (1.0 + guess_ratio)*opd_guess
        g_lo, g_hi = max(g_lo, opd_min), min(g_hi, opd_max)
        f_guess, a_guess = bi(g_lo, g_hi)

        if f_guess is not None and (abs(f_guess - g_lo) <= 0.05*opd_guess or abs(f_guess - g_hi) <= 0.05*opd_guess):
            used_ratio = widen_guess_ratio
            g_lo2, g_hi2 = (1.0 - used_ratio)*opd_guess, (1.0 + used_ratio)*opd_guess
            g_lo2, g_hi2 = max(g_lo2, opd_min), min(g_hi2, opd_max)
            f_guess2, a_guess2 = bi(g_lo2, g_hi2)
            if (f_guess2 is not None) and (a_guess2 is not None) and (a_guess2 >= (a_guess or 0)):
                f_guess, a_guess = f_guess2, a_guess2

    if f_phys is None and f_guess is None:
        idx = int(np.argmax(mag[1:])) + 1
        pick_f = float(freq[idx])
    elif f_phys is None:
        pick_f = f_guess
    elif f_guess is None:
        pick_f = f_phys
    else:
        pick_f = f_phys if a_phys >= 1.10*(a_guess) else f_guess

    OPD = float(pick_f)
    d_um = OPD / (2.0*ncos) * 1e4

    return d_um, OPD, OPD

def brf(k_peaks1, k_peaks2, theta1_deg, theta2_deg):
    theta1_rad = np.deg2rad(theta1_deg)
    theta2_rad = np.deg2rad(theta2_deg)
    sin_theta1_sq = np.sin(theta1_rad)**2
    sin_theta2_sq = np.sin(theta2_rad)**2

    def rf(params):
        d, A, B, m0_1, m0_2 = params

        m0_1 = np.round(m0_1)
        m0_2 = np.round(m0_2)

        n1 = A + B * k_peaks1**2
        n2 = A + B * k_peaks2**2

        n1_eff_sq = np.maximum(n1**2 - sin_theta1_sq, 1e-12)
        n2_eff_sq = np.maximum(n2**2 - sin_theta2_sq, 1e-12)

        n_eff1 = np.sqrt(n1_eff_sq)
        n_eff2 = np.sqrt(n2_eff_sq)

        m_calc1 = 2 * d * k_peaks1 * n_eff1
        m_calc2 = 2 * d * k_peaks2 * n_eff2

        m_obs1 = m0_1 + np.arange(len(k_peaks1))
        m_obs2 = m0_2 + np.arange(len(k_peaks2))

        w1 = 1.0 / max(len(k_peaks1), 1)
        w2 = 1.0 / max(len(k_peaks2), 1)

        return np.concatenate([w1*(m_obs1 - m_calc1), w2*(m_obs2 - m_calc2)])
    return rf

def otad(k_peaks1, k_peaks2, theta1_deg, theta2_deg, d_init):
    A_init = 2.6
    B_init = 1e-8

    n_eff1 = np.sqrt(max(A_init**2 - np.sin(np.deg2rad(theta1_deg))**2, 1e-12))
    n_eff2 = np.sqrt(max(A_init**2 - np.sin(np.deg2rad(theta2_deg))**2, 1e-12))
    m0_1_init = int(max(0, np.round(2 * d_init * k_peaks1[0] * n_eff1)))
    m0_2_init = int(max(0, np.round(2 * d_init * k_peaks2[0] * n_eff2)))

    d_min_cm, d_max_cm = 5e-4, 1e-2
    A_min, A_max = 2.55, 2.7
    B_min, B_max = 0.0, 5e-8
    m0_min, m0_max = 0.0, 200.0

    d_init = float(np.clip(d_init, d_min_cm, d_max_cm))
    A_init = float(np.clip(A_init, A_min, A_max))
    B_init = float(np.clip(B_init, B_min, B_max))
    m0_1_init = float(np.clip(m0_1_init, m0_min, m0_max))
    m0_2_init = float(np.clip(m0_2_init, m0_min, m0_max))

    x0 = [d_init, A_init, B_init, m0_1_init, m0_2_init]
    lb = [d_min_cm, A_min, B_min, m0_min, m0_min]
    ub = [d_max_cm, A_max, B_max, m0_max, m0_max]

    residual_func = brf(k_peaks1, k_peaks2, theta1_deg, theta2_deg)

    result = least_squares(
        residual_func,
        x0,
        bounds=(lb, ub),
        method='trf',
        loss='soft_l1',
        f_scale=0.5,
        verbose=0
    )
    return result

def cgof(result, k_peaks1, k_peaks2, theta1_deg, theta2_deg):

    d_opt, A_opt, B_opt, m0_1_opt, m0_2_opt = result.x

    residual_func = brf(k_peaks1, k_peaks2, theta1_deg, theta2_deg)
    residuals = residual_func(result.x)

    theta1_rad = np.deg2rad(theta1_deg)
    theta2_rad = np.deg2rad(theta2_deg)

    n1 = A_opt + B_opt * k_peaks1**2
    n2 = A_opt + B_opt * k_peaks2**2

    n_eff1 = np.sqrt(n1**2 - np.sin(theta1_rad)**2)
    n_eff2 = np.sqrt(n2**2 - np.sin(theta2_rad)**2)

    m_calc1 = 2 * d_opt * k_peaks1 * n_eff1
    m_calc2 = 2 * d_opt * k_peaks2 * n_eff2

    m_obs1 = m0_1_opt + np.arange(len(k_peaks1))
    m_obs2 = m0_2_opt + np.arange(len(k_peaks2))

    m_obs = np.concatenate([m_obs1, m_obs2])
    m_calc = np.concatenate([m_calc1, m_calc2])

    ss_tot = np.sum((m_obs - np.mean(m_obs))**2)
    ss_res = np.sum(residuals**2)
    r_squared = 1 - (ss_res / ss_tot)

    rmse = np.sqrt(np.mean(residuals**2))

    return r_squared, rmse

def pfr(result, k_peaks1, k_peaks2, theta1_deg, theta2_deg):

    d_opt, A_opt, B_opt, m0_1_opt, m0_2_opt = result.x

    theta1_rad = np.deg2rad(theta1_deg)
    theta2_rad = np.deg2rad(theta2_deg)

    n1 = A_opt + B_opt * k_peaks1**2
    n2 = A_opt + B_opt * k_peaks2**2

    n_eff1 = np.sqrt(n1**2 - np.sin(theta1_rad)**2)
    n_eff2 = np.sqrt(n2**2 - np.sin(theta2_rad)**2)

    m_calc1 = 2 * d_opt * k_peaks1 * n_eff1
    m_calc2 = 2 * d_opt * k_peaks2 * n_eff2

    m_obs1 = m0_1_opt + np.arange(len(k_peaks1))
    m_obs2 = m0_2_opt + np.arange(len(k_peaks2))

def baem(data_dict):
    data1 = data_dict['data1']
    data2 = data_dict['data2']

    _, peaks_wavenumber1 = fip(data1, prominence=3, distance=10, plot=True)
    _, peaks_wavenumber2 = fip(data2, prominence=3, distance=10, plot=True)

    peaks_wavenumber1 = np.sort(peaks_wavenumber1)
    peaks_wavenumber2 = np.sort(peaks_wavenumber2)

    print(f"在入射角10°下找到{len(peaks_wavenumber1)}个干涉极大值点")
    print(f"在入射角15°下找到{len(peaks_wavenumber2)}个干涉极大值点")

    d_estimate1, peak_freq1, OPD1 = ftte(data1, 10)
    d_estimate2, peak_freq2, OPD2 = ftte(data2, 15)

    print(f"傅里叶变换法估计厚度 (入射角10°): {d_estimate1:.2f} μm")
    print(f"傅里叶变换法估计厚度 (入射角15°): {d_estimate2:.2f} μm")
    print(f"两个入射角估计厚度的平均值: {(d_estimate1 + d_estimate2)/2:.2f} μm")

    d_init_cm = (d_estimate1 + d_estimate2) / 2 / 1e4

    result = otad(
        peaks_wavenumber1, peaks_wavenumber2, 10, 15, d_init_cm
    )

    d_opt, A_opt, B_opt, m0_1_opt, m0_2_opt = result.x
    d_opt_um = d_opt * 1e4

    print("\n非线性最小二乘拟合结果:")
    print(f"外延层厚度: {d_opt_um:.4f} μm")
    print(f"折射率常数项A: {A_opt:.6f}")
    print(f"色散系数B: {B_opt:.6e}")
    print(f"入射角10°的起始干涉级次: {m0_1_opt:.2f}")
    print(f"入射角15°的起始干涉级次: {m0_2_opt:.2f}")

    r_squared, rmse = cgof(
        result, peaks_wavenumber1, peaks_wavenumber2, 10, 15
    )
    print(f"拟合决定系数R²: {r_squared:.6f}")
    print(f"拟合均方根误差RMSE: {rmse:.6f}")

    pfr(result, peaks_wavenumber1, peaks_wavenumber2, 10, 15)

    results = {
        "thickness_um": float(d_opt_um),
        "refractive_index_A": float(A_opt),
        "dispersion_B": float(B_opt),
        "initial_order_10deg": float(m0_1_opt),
        "initial_order_15deg": float(m0_2_opt),
        "r_squared": float(r_squared),
        "rmse": float(rmse),
        "ft_estimate_10deg": float(d_estimate1),
        "ft_estimate_15deg": float(d_estimate2),
        "peak_freq_10deg": float(peak_freq1),
        "peak_freq_15deg": float(peak_freq2),
        "OPD_10deg": float(OPD1),
        "OPD_15deg": float(OPD2)
    }

    return results

def rc(data_dict, results):

    data1 = data_dict['data1']
    data2 = data_dict['data2']
    robustness_results = {}

    _, peaks_wavenumber1 = fip(data1, prominence=3, distance=10, plot=False)

    d_estimate1, _, _ = ftte(data1, 10, plot=False)
    d_init_cm1 = d_estimate1 / 10000

    def rfs(params, k_peaks, theta_deg):
        d, A, B, m0 = params
        theta_rad = np.deg2rad(theta_deg)
        n = A + B * k_peaks**2
        n_eff = np.sqrt(n**2 - np.sin(theta_rad)**2)
        m_calc = 2 * d * k_peaks * n_eff
        m_obs = m0 + np.arange(len(k_peaks))
        return m_obs - m_calc

    x0_1 = [d_init_cm1, 2.6, 1e-8, int(2 * d_init_cm1 * peaks_wavenumber1[0] * np.sqrt(2.6**2 - np.sin(np.deg2rad(10))**2))]
    result1 = least_squares(
        lambda params: rfs(params, peaks_wavenumber1, 10),
        x0_1,
        bounds=([0, 1, 0, 0], [np.inf, np.inf, np.inf, np.inf])
    )

    d_opt1, A_opt1, B_opt1, m0_1_opt1 = result1.x
    d_opt1_um = d_opt1 * 10000

    _, peaks_wavenumber2 = fip(data2, prominence=3, distance=10, plot=False)

    d_estimate2, _, _ = ftte(data2, 15, plot=False)
    d_init_cm2 = d_estimate2 / 10000

    x0_2 = [d_init_cm2, 2.6, 1e-8, int(2 * d_init_cm2 * peaks_wavenumber2[0] * np.sqrt(2.6**2 - np.sin(np.deg2rad(15))**2))]
    result2 = least_squares(
        lambda params: rfs(params, peaks_wavenumber2, 15),
        x0_2,
        bounds=([0, 1, 0, 0], [np.inf, np.inf, np.inf, np.inf])
    )

    d_opt2, A_opt2, B_opt2, m0_2_opt2 = result2.x
    d_opt2_um = d_opt2 * 10000

    def rfnd(params):
        d, A, m0_1, m0_2 = params
        theta1_rad = np.deg2rad(10)
        theta2_rad = np.deg2rad(15)

        n_eff1 = np.sqrt(A**2 - np.sin(theta1_rad)**2)
        n_eff2 = np.sqrt(A**2 - np.sin(theta2_rad)**2)

        m_calc1 = 2 * d * peaks_wavenumber1 * n_eff1
        m_calc2 = 2 * d * peaks_wavenumber2 * n_eff2

        m_obs1 = m0_1 + np.arange(len(peaks_wavenumber1))
        m_obs2 = m0_2 + np.arange(len(peaks_wavenumber2))

        return np.concatenate([m_obs1 - m_calc1, m_obs2 - m_calc2])

    d_init_cm = (d_estimate1 + d_estimate2) / 2 / 10000
    x0_3 = [
        d_init_cm, 
        2.6, 
        int(2 * d_init_cm * peaks_wavenumber1[0] * np.sqrt(2.6**2 - np.sin(np.deg2rad(10))**2)),
        int(2 * d_init_cm * peaks_wavenumber2[0] * np.sqrt(2.6**2 - np.sin(np.deg2rad(15))**2))
    ]

    result3 = least_squares(
        rfnd,
        x0_3,
        bounds=([0, 1, 0, 0], [np.inf, np.inf, np.inf, np.inf])
    )

    d_opt3, A_opt3, m0_1_opt3, m0_2_opt3 = result3.x
    d_opt3_um = d_opt3 * 10000

    combined_thickness = results["thickness_um"]

    rel_diff_10deg = abs(d_opt1_um - combined_thickness) / combined_thickness * 100
    rel_diff_15deg = abs(d_opt2_um - combined_thickness) / combined_thickness * 100
    rel_diff_no_disp = abs(d_opt3_um - combined_thickness) / combined_thickness * 100

    robustness_results = {
        "t_10deg_o": float(d_opt1_um),
        "r_i_A_10deg": float(A_opt1),
        "d_B_10deg": float(B_opt1),

        "t_15deg_o": float(d_opt2_um),
        "r_i_A_15deg": float(A_opt2),
        "d_B_15deg": float(B_opt2),

        "t_no_d": float(d_opt3_um),
        "r_i_A_no_d": float(A_opt3),

        "r_d_10deg_p": float(rel_diff_10deg),
        "r_d_15deg_p": float(rel_diff_15deg),
        "r_d_no_d_p": float(rel_diff_no_disp)
    }

    return robustness_results

def er(results, robustness_results):

    all_results = {**results, "robustness": robustness_results}

    metrics_path = f'out/主要结果_{timestamp}.json'
    with open(metrics_path, 'w') as f:
        json.dump(all_results, f, indent=4)

    results_table = pd.DataFrame({
        "方法": ["联合拟合（主要结果）", "仅10°数据", "仅15°数据", "忽略色散"],
        "外延层厚度 (μm)": [
            results["thickness_um"],
            robustness_results["t_10deg_o"],
            robustness_results["t_15deg_o"],
            robustness_results["t_no_d"]
        ],
        "折射率常数项 A": [
            results["refractive_index_A"],
            robustness_results["r_i_A_10deg"],
            robustness_results["r_i_A_15deg"],
            robustness_results["r_i_A_no_d"]
        ],
        "色散系数 B": [
            results["dispersion_B"],
            robustness_results["d_B_10deg"],
            robustness_results["d_B_15deg"],
            0
        ],
        "拟合优度 R²": [
            results["r_squared"],
            "N/A",
            "N/A",
            "N/A"
        ]
    })

    table_path = f'out/tables/厚度结果_{timestamp}.csv'
    results_table.to_csv(table_path, index=False)

    return metrics_path, table_path

def main():

    data_dict = ld()

    data_dict = ed(data_dict)

    results = baem(data_dict)

    robustness_results = rc(data_dict, results)

    metrics_path, table_path = er(results, robustness_results)

if __name__ == "__main__":
    main()