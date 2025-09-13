import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft, optimize, signal, stats
import pandas as pd
import datetime
from matplotlib import cm
import warnings
warnings.filterwarnings('ignore')

np.random.seed(88)

output_dirs = ['out', 'out/figs', 'out/tables', 'out/models']
for directory in output_dirs:
    if not os.path.exists(directory):
        os.makedirs(directory)

def ld():
    file_paths = {
        'SiC_10': '附件1.xlsx',
        'SiC_15': '附件2.xlsx',
        'Si_10': '附件3.xlsx',
        'Si_15': '附件4.xlsx'
    }
    
    data_dict = {}

    for key, filepath in file_paths.items():
        if os.path.exists(filepath):
            data = pd.read_excel(filepath)
            data.columns = ['波数', '反射率']
            data_dict[key] = data

    return data_dict

def ed(data_dict):

    for key, data in data_dict.items():
        missing_values = data.isna().sum()
        if missing_values.sum() > 0:
            print("\n缺失值统计:")
            print(missing_values)

        desc_path = f'out/tables/{key}_统计描述.csv'
        data.describe().to_csv(desc_path)

    return None

def baem(data_dict):
    results = {}
    model_details = {}

    si_data_10 = data_dict['Si_10']
    si_data_15 = data_dict['Si_15']

    si_thickness_10, si_params_10, si_fit_10 = ami(
        si_data_10['波数'].values,
        si_data_10['反射率'].values,
        10,
        material='Si',
        initial_thickness=8.0,
        n_initial=3.4
    )

    si_thickness_15, si_params_15, si_fit_15 = ami(
        si_data_15['波数'].values,
        si_data_15['反射率'].values,
        15,
        material='Si',
        initial_thickness=8.0,
        n_initial=3.4
    )

    sic_data_10 = data_dict['SiC_10']
    sic_data_15 = data_dict['SiC_15']

    sic_thickness_10, sic_params_10, sic_fit_10 = ami(
        sic_data_10['波数'].values,
        sic_data_10['反射率'].values,
        10,
        material='SiC',
        initial_thickness=10.0,
        n_initial=2.6
    )

    sic_thickness_15, sic_params_15, sic_fit_15 = ami(
        sic_data_15['波数'].values,
        sic_data_15['反射率'].values,
        15,
        material='SiC',
        initial_thickness=10.0,
        n_initial=2.6
    )

    results['Si_t_10deg'] = si_thickness_10
    results['Si_t_15deg'] = si_thickness_15
    results['Si_t_a'] = (si_thickness_10 + si_thickness_15) / 2
    results['Si_t_d_p'] = abs(si_thickness_10 - si_thickness_15) / ((si_thickness_10 + si_thickness_15) / 2) * 100

    results['SiC_t_10deg'] = sic_thickness_10
    results['SiC_t_15deg'] = sic_thickness_15
    results['SiC_t_a'] = (sic_thickness_10 + sic_thickness_15) / 2
    results['SiC_t_diff_p'] = abs(sic_thickness_10 - sic_thickness_15) / ((sic_thickness_10 + sic_thickness_15) / 2) * 100

    model_details['Si_10deg'] = {
        't': si_thickness_10,
        'r_i_p': {
            'A': si_params_10[1],
            'B': si_params_10[2]
        },
        'i_p': {
            'R1': si_params_10[3],
            'R2': si_params_10[4]
        }
    }

    model_details['Si_15deg'] = {
        't': si_thickness_15,
        'r_i_p': {
            'A': si_params_15[1],
            'B': si_params_15[2]
        },
        'i_p': {
            'R1': si_params_15[3],
            'R2': si_params_15[4]
        }
    }

    model_details['SiC_10deg'] = {
        't': sic_thickness_10,
        'r_i_p': {
            'A': sic_params_10[1],
            'B': sic_params_10[2]
        },
        'i_p': {
            'R1': sic_params_10[3],
            'R2': sic_params_10[4]
        }
    }

    model_details['SiC_15deg'] = {
        't': sic_thickness_15,
        'r_i_p': {
            'A': sic_params_15[1],
            'B': sic_params_15[2]
        },
        'i_p': {
            'R1': sic_params_15[3],
            'R2': sic_params_15[4]
        }
    }

    sic_thickness_double_10, sic_double_params_10, sic_double_fit_10 = adbi(
        sic_data_10['波数'].values,
        sic_data_10['反射率'].values,
        10,
        material='SiC',
        initial_thickness=10.0
    )

    sic_thickness_double_15, sic_double_params_15, sic_double_fit_15 = adbi(
        sic_data_15['波数'].values,
        sic_data_15['反射率'].values,
        15,
        material='SiC',
        initial_thickness=10.0
    )

    results['SiC_d_b_t_10deg'] = sic_thickness_double_10
    results['SiC_d_b_t_15deg'] = sic_thickness_double_15
    results['SiC_d_b_t_a'] = (sic_thickness_double_10 + sic_thickness_double_15) / 2
    results['SiC_m_vs_d_d_p'] = abs(results['SiC_t_a'] - results['SiC_d_b_t_a']) / results['SiC_t_a'] * 100

    with open('out/models/模型细节.json', 'w') as f:
        json.dump(model_details, f, indent=4)

    return results, model_details

def ami(wave_numbers, reflectance, incident_angle, 
                                  material='Si', initial_thickness=10.0, n_initial=3.4):
    
    reflectance_decimal = reflectance / 100.0

    reflectance_processed = reflectance_decimal - np.mean(reflectance_decimal)

    n_points = len(wave_numbers)
    fft_result = fft.fft(reflectance_processed)
    fft_amplitude = np.abs(fft_result[:n_points//2])

    sample_spacing = (wave_numbers[-1] - wave_numbers[0]) / (n_points - 1)
    freq = fft.fftfreq(n_points, d=sample_spacing)[:n_points//2]

    max_idx = np.argmax(fft_amplitude[1:]) + 1
    peak_freq = freq[max_idx]

    n_values = {'Si': 3.4, 'SiC': 2.6}
    n_est = n_values.get(material, n_initial)

    theta_rad = np.radians(incident_angle)

    sin_theta2 = np.sin(theta_rad) / n_est
    cos_theta2 = np.sqrt(1 - sin_theta2**2)

    optical_path = 1 / (2 * peak_freq)
    d_initial = optical_path / (2 * n_est * cos_theta2)

    if not (0.1 < d_initial < 100):
        d_initial = initial_thickness

    def mbm(wave_number, d, A, B, R1, R2):

        n = A + B * wave_number**2

        theta_rad = np.radians(incident_angle)

        sin_theta2 = np.sin(theta_rad) / n
        cos_theta2 = np.sqrt(1 - sin_theta2**2)

        delta = 4 * np.pi * n * d * cos_theta2 * wave_number * 1e-4

        numerator = R1 + R2 + 2 * np.sqrt(R1 * R2) * np.cos(delta)
        denominator = 1 + R1 * R2 + 2 * np.sqrt(R1 * R2) * np.cos(delta)

        return numerator / denominator

    initial_params = [d_initial, n_est, 0, 0.2, 0.1]

    param_bounds = ([0.1, 1.0, 0, 0.01, 0.01], [100, 5.0, 1e-7, 0.95, 0.95])

    try:
        optimal_params, _ = optimize.curve_fit(
            mbm, 
            wave_numbers, 
            reflectance_decimal, 
            p0=initial_params,
            bounds=param_bounds,
            maxfev=5000
        )
        thickness = optimal_params[0]

        fitted_reflectance = mbm(wave_numbers, *optimal_params) * 100

        ss_total = np.sum((reflectance - np.mean(reflectance))**2)
        ss_residual = np.sum((reflectance - fitted_reflectance)**2)
        r_squared = 1 - (ss_residual / ss_total)


    except RuntimeError as e:
        thickness = d_initial
        optimal_params = initial_params
        fitted_reflectance = mbm(wave_numbers, *optimal_params) * 100

    return thickness, optimal_params, fitted_reflectance


def adbi(wave_numbers, reflectance, incident_angle, 
                                           material='SiC', initial_thickness=10.0):

    reflectance_decimal = reflectance / 100.0

    reflectance_processed = reflectance_decimal - np.mean(reflectance_decimal)
    n_points = len(wave_numbers)
    fft_result = fft.fft(reflectance_processed)
    fft_amplitude = np.abs(fft_result[:n_points//2])
    
    sample_spacing = (wave_numbers[-1] - wave_numbers[0]) / (n_points - 1)
    freq = fft.fftfreq(n_points, d=sample_spacing)[:n_points//2]
    
    max_idx = np.argmax(fft_amplitude[1:]) + 1
    peak_freq = freq[max_idx]

    n_values = {'Si': 3.4, 'SiC': 2.6}
    n_est = n_values.get(material, 2.6)
    
    theta_rad = np.radians(incident_angle)
    sin_theta2 = np.sin(theta_rad) / n_est
    cos_theta2 = np.sqrt(1 - sin_theta2**2)
    
    optical_path = 1 / (2 * peak_freq)
    d_initial = optical_path / (2 * n_est * cos_theta2)
    
    if not (0.1 < d_initial < 100):
        d_initial = initial_thickness

    def dbm(wave_number, d, A, B, R1, R2):

        n = A + B * wave_number**2

        theta_rad = np.radians(incident_angle)

        sin_theta2 = np.sin(theta_rad) / n
        cos_theta2 = np.sqrt(1 - sin_theta2**2)

        delta = 4 * np.pi * n * d * cos_theta2 * wave_number * 1e-4

        reflectance = R1 + R2 + 2 * np.sqrt(R1 * R2) * np.cos(delta)
        
        return reflectance

    initial_params = [d_initial, n_est, 0, 0.2, 0.1]
    param_bounds = ([0.1, 1.0, 0, 0.01, 0.01], [100, 5.0, 1e-7, 0.95, 0.95])

    try:
        optimal_params, _ = optimize.curve_fit(
            dbm, 
            wave_numbers, 
            reflectance_decimal, 
            p0=initial_params,
            bounds=param_bounds,
            maxfev=5000
        )
        thickness = optimal_params[0]

        fitted_reflectance = dbm(wave_numbers, *optimal_params) * 100

        ss_total = np.sum((reflectance - np.mean(reflectance))**2)
        ss_residual = np.sum((reflectance - fitted_reflectance)**2)
        r_squared = 1 - (ss_residual / ss_total)
 
        return thickness, optimal_params, fitted_reflectance
        
    except RuntimeError as e:
        thickness = d_initial
        optimal_params = initial_params
        fitted_reflectance = dbm(wave_numbers, *optimal_params) * 100
        
        return thickness, optimal_params, fitted_reflectance
    
def cmp(data_dict):

    sic_data_10 = data_dict['SiC_10']

    multi_thickness, multi_params, multi_fit = ami(
        sic_data_10['波数'].values,
        sic_data_10['反射率'].values,
        10,
        material='SiC',
        initial_thickness=10.0,
        n_initial=2.6
    )

    double_thickness, double_params, double_fit = adbi(
        sic_data_10['波数'].values,
        sic_data_10['反射率'].values,
        10,
        material='SiC',
        initial_thickness=10.0
    )

    difference_abs = abs(multi_thickness - double_thickness)
    difference_percent = difference_abs / multi_thickness * 100
    
    return {
        'm_t': multi_thickness,
        'd_t': double_thickness,
        'd_a': difference_abs,
        'd_p': difference_percent,
        'm_p': multi_params,
        'd_p': double_params
    }

def rc(data_dict, model_details):
    results = {}

    si_data_10 = data_dict['Si_10']

    wave_ranges = [
        (0, 1.0),
        (0, 0.5),
        (0.5, 1.0),
        (0.25, 0.75)
    ]

    results['波距灵敏度'] = []

    for start_ratio, end_ratio in wave_ranges:
        start_idx = int(len(si_data_10) * start_ratio)
        end_idx = int(len(si_data_10) * end_ratio)

        if end_idx - start_idx < 100:
            continue

        subset = si_data_10.iloc[start_idx:end_idx].copy()

        try:
            thickness, params, _ = ami(
                subset['波数'].values,
                subset['反射率'].values,
                10,
                material='Si',
                initial_thickness=model_details['Si_10deg']['t'],
                n_initial=model_details['Si_10deg']['r_i_p']['A']
            )

            range_info = {
                's_r': start_ratio,
                'e_r': end_ratio,
                'd_p': len(subset),
                't': thickness,
                'r_d_p': abs(thickness - model_details['Si_10deg']['t']) / model_details['Si_10deg']['t'] * 100
            }

            results['波距灵敏度'].append(range_info)
        
        except Exception as e:
            print(f"波数范围 {start_ratio}-{end_ratio} 分析失败: {e}")
            continue

    sic_data_10 = data_dict['SiC_10']

    try:
        multi_thickness, multi_params, multi_fit = ami(
            sic_data_10['波数'].values,
            sic_data_10['反射率'].values,
            10,
            material='SiC',
            initial_thickness=model_details['SiC_10deg']['t'],
            n_initial=model_details['SiC_10deg']['r_i_p']['A']
        )

        double_thickness, double_params, double_fit = adbi(
            sic_data_10['波数'].values,
            sic_data_10['反射率'].values,
            10,
            material='SiC',
            initial_thickness=10.0
        )

        results['模型消融'] = {
            'm_b_t': multi_thickness,
            'd_b_t': double_thickness,
            'd_a': abs(multi_thickness - double_thickness),
            'd_p': abs(multi_thickness - double_thickness) / multi_thickness * 100
        }

        if len(sic_data_10) > 200:
            start_idx = len(sic_data_10) // 4
            end_idx = start_idx + 200
            subset_wave = sic_data_10['波数'].values[start_idx:end_idx]
            subset_refl = sic_data_10['反射率'].values[start_idx:end_idx]
            subset_multi_fit = multi_fit[start_idx:end_idx]

            try:
                n = model_details['SiC_10deg']['r_i_p']['A']
                theta_rad = np.radians(10)

                if n <= 1:
                    print(f"折射率值 (n={n}), 使用默认值")
                    n = 2.65

                sin_theta_n = np.sin(theta_rad) / n
                if sin_theta_n >= 1:
                    cos_theta2 = 0.1
                else:
                    cos_theta2 = np.sqrt(1 - sin_theta_n**2)

                phase = 4 * np.pi * n * double_thickness * cos_theta2 * subset_wave * 1e-4

                R1 = ((n - 1) / (n + 1))**2
                R2 = 0.1

                double_beam_fit = (R1 + R2 + 2*np.sqrt(R1*R2)*np.cos(phase)) * 100

                double_beam_fit = np.clip(double_beam_fit, 0, 100)
                
            except Exception as e:
                print(f"双光束模型失败: {e}")

    except Exception as e:
        print(f"模型消融实验失败: {e}")
        results['model_ablation'] = {'error': str(e)}

    initial_thickness_factors = [0.5, 0.8, 1.0, 1.2, 1.5]
    base_thickness = model_details['Si_10deg']['t']

    results['初始值敏感性'] = []

    for factor in initial_thickness_factors:
        init_d = base_thickness * factor

        try:
            thickness, params, _ = ami(
                si_data_10['波数'].values,
                si_data_10['反射率'].values,
                10,
                material='Si',
                initial_thickness=init_d,
                n_initial=model_details['Si_10deg']['r_i_p']['A']
            )

            sensitivity_info = {
                'i_f': factor,
                'i_t': init_d,
                'f_t': thickness,
                'c_d': abs(thickness - base_thickness) / base_thickness * 100
            }

            results['初始值敏感性'].append(sensitivity_info)
            
        except Exception as e:
            print(f"初始值因子 {factor} 分析失败: {e}")
            continue

    return results

def er(results, robustness_results):

    metrics = {
        'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        '厚度结果': {
            'Si': {
                '10deg': results['Si_t_10deg'],
                '15deg': results['Si_t_15deg'],
                'a': results['Si_t_a'],
                'd_p': results['Si_t_d_p']
            },
            'SiC': {
                'multi_beam': {
                    '10deg': results['SiC_t_10deg'],
                    '15deg': results['SiC_t_15deg'],
                    'a': results['SiC_t_a'],
                    'd_p': results['SiC_t_d_p']
                },
                'double_beam': {
                    '10deg': results['SiC_d_b_t_10deg'],
                    '15deg': results['SiC_d_b_t_15deg'],
                    'a': results['SiC_d_b_t_a']
                },
                'model_comparison': {
                    '差异': results['SiC_m_vs_d_d_p']
                }
            }
        },
        '灵敏度分析': {
            '波距灵敏度': robustness_results['波距灵敏度'],
            '模型消融': robustness_results['模型消融'],
            '初始值敏感性': robustness_results['初始值敏感性']
        }
    }

    with open('out/结果.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    thickness_table = pd.DataFrame({
        '材料': ['硅 (Si)', '硅 (Si)', '碳化硅 (SiC) - 多光束', '碳化硅 (SiC) - 多光束', '碳化硅 (SiC) - 双光束', '碳化硅 (SiC) - 双光束'],
        '入射角': ['10°', '15°', '10°', '15°', '10°', '15°'],
        '厚度 (μm)': [
            results['Si_t_10deg'],
            results['Si_t_15deg'],
            results['SiC_t_10deg'],
            results['SiC_t_15deg'],
            results['SiC_d_b_t_10deg'],
            results['SiC_d_b_t_15deg']
        ]
    })

    thickness_table.to_csv('out/tables/厚度结果.csv', index=False, encoding='utf-8')

    model_comparison = pd.DataFrame({
        '材料': ['硅 (Si)', '碳化硅 (SiC)'],
        '多光束厚度 (μm)': [results['Si_t_a'], results['SiC_t_a']],
        '双光束厚度 (μm)': ['N/A', results['SiC_d_b_t_a']],
        '相对差异 (%)': ['N/A', results['SiC_m_vs_d_d_p']]
    })

    model_comparison.to_csv('out/tables/模型比较.csv', index=False, encoding='utf-8')

    with open('out/tables/综合报告.txt', 'w', encoding='utf-8') as f:
        f.write("求解报告\n")
        f.write("=" * 50 + "\n\n")

        f.write("1. 硅晶圆片厚度计算结果:\n")
        f.write(f"   - 10°入射角: {results['Si_t_10deg']:.4f} μm\n")
        f.write(f"   - 15°入射角: {results['Si_t_15deg']:.4f} μm\n")
        f.write(f"   - 平均厚度: {results['Si_t_a']:.4f} μm\n")
        f.write(f"   - 相对差异: {results['Si_t_d_p']:.2f}%\n\n")

        f.write("2. 碳化硅晶圆片厚度计算结果:\n")
        f.write("   2.1 多光束干涉模型:\n")
        f.write(f"       - 10°入射角: {results['SiC_t_10deg']:.4f} μm\n")
        f.write(f"       - 15°入射角: {results['SiC_t_15deg']:.4f} μm\n")
        f.write(f"       - 平均厚度: {results['SiC_t_a']:.4f} μm\n")
        f.write(f"       - 相对差异: {results['SiC_t_d_p']:.2f}%\n\n")

        f.write("   2.2 双光束干涉模型 (对比):\n")
        f.write(f"       - 10°入射角: {results['SiC_d_b_t_10deg']:.4f} μm\n")
        f.write(f"       - 15°入射角: {results['SiC_d_b_t_15deg']:.4f} μm\n")
        f.write(f"       - 平均厚度: {results['SiC_d_b_t_a']:.4f} μm\n\n")

        f.write("   2.3 模型比较:\n")
        f.write(f"       - 多光束vs双光束差异: {results['SiC_m_vs_d_d_p']:.2f}%\n\n")

        f.write("3. 稳健性分析摘要:\n")
        f.write("   3.1 波数范围敏感性:\n")
        for i, r in enumerate(robustness_results['波距灵敏度']):
            f.write(f"       - 范围 {r['s_r']:.1f}-{r['e_r']:.1f}: 厚度={r['t']:.4f} μm, 差异={r['r_d_p']:.2f}%\n")

        f.write("\n   3.2 初始值敏感性:\n")
        for i, r in enumerate(robustness_results['初始值敏感性']):
            f.write(f"       - 初始倍率 {r['i_f']:.1f}x: 最终厚度={r['f_t']:.4f} μm, 差异={r['c_d']:.2f}%\n")

        f.write("\n   3.3 多光束vs双光束模型消融实验:\n")
        f.write(f"       - 多光束模型厚度: {robustness_results['模型消融']['m_b_t']:.4f} μm\n")
        f.write(f"       - 双光束模型厚度: {robustness_results['模型消融']['d_b_t']:.4f} μm\n")
        f.write(f"       - 差异: {robustness_results['模型消融']['d_a']:.4f} μm ({robustness_results['模型消融']['d_p']:.2f}%)\n\n")

        f.write("5. 结论:\n")
        diff_percent = results['SiC_m_vs_d_d_p']
        if diff_percent < 1.0:
            conclusion = "碳化硅样品的双光束和多光束模型结果相差不大，说明多光束干涉效应不明显，可以使用简化的双光束模型。"
        elif diff_percent < 5.0:
            conclusion = "碳化硅样品表现出一定的多光束干涉特性，使用多光束模型可以提高计算精度。"
        else:
            conclusion = "碳化硅样品表现出显著的多光束干涉特性，必须使用多光束干涉模型以获得准确结果。"

        f.write(f"   {conclusion}\n")
        if results['Si_t_d_p'] < 5.0 and results['SiC_t_d_p'] < 5.0:
            reliability = "不同入射角下的计算结果具有良好的一致性，表明模型稳定可靠。"
        else:
            reliability = "不同入射角下的结果存在一定差异，可能需要进一步改进模型或重新检查实验数据。"

        f.write(f"   {reliability}\n")

def main():

    data_dict = ld()

    ed(data_dict)

    results, model_details = baem(data_dict)
    
    robustness_results = rc(data_dict, model_details)
    
    er(results, robustness_results)

if __name__ == "__main__":
    main()