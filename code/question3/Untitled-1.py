# %%
import os
import json
import numpy as np
import matplotlib.pyplot as plt
# === 放在 import matplotlib.pyplot as plt 之后 ===
from matplotlib import font_manager
import matplotlib as mpl

# 1) 负号正常显示
mpl.rcParams['axes.unicode_minus'] = False

# 2) 自动选择可用的中文字体 + 与 DejaVu Sans 组合做回退（保证 μ、°、⁻¹ 等符号也正常）
candidates = [
    "Microsoft YaHei",    # Windows 常见
    "SimHei",             # 黑体（Windows 常见）
    "PingFang SC",        # macOS 常见
    "Songti SC",          # macOS 常见
    "Heiti SC",           # macOS 常见
    "Noto Sans CJK SC",   # Linux/跨平台常见
    "Source Han Sans CN", # 思源黑体
    "WenQuanYi Zen Hei"   # Linux 常见
]
available = {f.name for f in font_manager.fontManager.ttflist}
chosen = next((name for name in candidates if name in available), None)

mpl.rcParams['font.family'] = 'sans-serif'
if chosen:
    mpl.rcParams['font.sans-serif'] = [chosen, "DejaVu Sans"]
    print(f"[Matplotlib] 使用中文字体：{chosen}")
else:
    # 3) 若系统没有中文字体，可把字体文件放到 ./fonts 下（例如 NotoSansSC-Regular.ttf）
    import os
    font_path = os.path.join("fonts", "NotoSansSC-Regular.ttf")
    if os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)
        font_name = font_manager.FontProperties(fname=font_path).get_name()
        mpl.rcParams['font.sans-serif'] = [font_name, "DejaVu Sans"]
        print(f"[Matplotlib] 已加载项目内中文字体：{font_name}")
    else:
        # 仍然先用 DejaVu Sans，提示你放字体
        mpl.rcParams['font.sans-serif'] = ["DejaVu Sans"]
        print("[Matplotlib] 未找到中文字体。请安装系统中文字体，或将 NotoSansSC-Regular.ttf 放到 ./fonts/ 目录。")

from scipy import fft, optimize, signal, stats
import pandas as pd
import datetime
from matplotlib import cm
import warnings
warnings.filterwarnings('ignore')

# %%
np.random.seed(42)

# %%
output_dirs = ['out', 'out/data', 'out/figs', 'out/tables', 'out/models']
for directory in output_dirs:
    if not os.path.exists(directory):
        os.makedirs(directory)

# %%
try:
    from scipy import fft, optimize, signal
except ImportError:
    print("警告：scipy库不可用，无法执行傅里叶变换和优化算法")

# %%
def load_or_simulate_data():
    """加载实际数据或模拟数据"""
    # 检查是否有附件数据
    file_paths = {
        'SiC_10': '附件1.xlsx',
        'SiC_15': '附件2.xlsx',
        'Si_10': '附件3.xlsx',
        'Si_15': '附件4.xlsx'
    }
    
    data_dict = {}  # 修正：这行的缩进应该在函数内部
    use_real_data = True

    for key, filepath in file_paths.items():
        if os.path.exists(filepath):
            try:
                data = pd.read_excel(filepath)
                data.columns = ['wave_number', 'reflectance']
                data_dict[key] = data
                print(f"成功加载文件: {filepath}")
            except Exception as e:
                print(f"无法加载文件 {filepath}: {e}")
                use_real_data = False
                break
        else:
            print(f"未找到文件: {filepath}")
            use_real_data = False
            break

    if not use_real_data:
        print("使用模拟数据代替")
        # 模拟碳化硅数据
        wave_numbers = np.linspace(400, 2500, 2100)

        # SiC 参数 - 10度入射角
        d_SiC = 10.5e-6  # 修正：厚度单位应为米，10.5μm
        n_SiC = 2.6   # 碳化硅折射率近似值
        theta_10 = 10 * np.pi / 180  # 10度转弧度
        theta_15 = 15 * np.pi / 180  # 15度转弧度

        # 修正：波数单位转换，通常波数是cm^-1，需要转换为波长(米)
        wavelengths = 1e-2 / wave_numbers  # 将cm^-1转换为米

        # 计算反射率 - SiC 10度入射角
        # 修正：使用正确的光程差公式
        phase_10 = 4 * np.pi * d_SiC * np.sqrt(n_SiC**2 - np.sin(theta_10)**2) / wavelengths
        reflectance_10 = 50 + 30 * np.cos(phase_10)  # 修正：去掉除以100

        # 添加随机噪声
        reflectance_10 += np.random.normal(0, 2, size=len(wave_numbers))

        # SiC 15度入射角
        phase_15 = 4 * np.pi * d_SiC * np.sqrt(n_SiC**2 - np.sin(theta_15)**2) / wavelengths
        reflectance_15 = 50 + 30 * np.cos(phase_15)  # 修正：去掉除以100
        reflectance_15 += np.random.normal(0, 2, size=len(wave_numbers))

        # Si 参数 - 折射率更高，干涉更明显
        d_Si = 8.3e-6  # 修正：厚度单位应为米，8.3μm
        n_Si = 3.4   # 硅折射率近似值

        # 模拟硅的多光束干涉 (使用艾里函数形式)
        R1 = ((n_Si - 1) / (n_Si + 1))**2
        R2 = 0.2  # 假设的衬底反射率

        # Si 10度入射角
        phase_Si_10 = 4 * np.pi * d_Si * np.sqrt(n_Si**2 - np.sin(theta_10)**2) / wavelengths
        reflectance_Si_10 = (R1 + R2 + 2 * np.sqrt(R1*R2) * np.cos(phase_Si_10)) / (1 + R1*R2 + 2 * np.sqrt(R1*R2) * np.cos(phase_Si_10)) * 100
        reflectance_Si_10 += np.random.normal(0, 1, size=len(wave_numbers))

        # Si 15度入射角
        phase_Si_15 = 4 * np.pi * d_Si * np.sqrt(n_Si**2 - np.sin(theta_15)**2) / wavelengths
        reflectance_Si_15 = (R1 + R2 + 2 * np.sqrt(R1*R2) * np.cos(phase_Si_15)) / (1 + R1*R2 + 2 * np.sqrt(R1*R2) * np.cos(phase_Si_15)) * 100
        reflectance_Si_15 += np.random.normal(0, 1, size=len(wave_numbers))

        # 创建数据帧
        data_dict['SiC_10'] = pd.DataFrame({'wave_number': wave_numbers, 'reflectance': reflectance_10})
        data_dict['SiC_15'] = pd.DataFrame({'wave_number': wave_numbers, 'reflectance': reflectance_15})
        data_dict['Si_10'] = pd.DataFrame({'wave_number': wave_numbers, 'reflectance': reflectance_Si_10})
        data_dict['Si_15'] = pd.DataFrame({'wave_number': wave_numbers, 'reflectance': reflectance_Si_15})

        # 保存模拟数据
        for key, data in data_dict.items():
            output_path = f'out/data/{key}_simulated.csv'
            data.to_csv(output_path, index=False)
            print(f"模拟数据已保存至: {output_path}")

    return data_dict

# %%
def explore_data(data_dict):
    """探索性数据分析"""

    # 打印各数据集的基本信息
    for key, data in data_dict.items():
        print(f"\n数据集: {key}")
        print(f"样本数量: {len(data)}")
        print(f"特征维度: {data.shape[1]}")
        print("\n样例数据:")
        print(data.head())
        print("\n基本统计量:")
        print(data.describe())
        
        # 修正：缩进问题，这些代码应该在for循环内部
        # 检查是否有缺失值
        missing_values = data.isna().sum()
        if missing_values.sum() > 0:
            print("\n缺失值统计:")
            print(missing_values)
        
        # 保存数据描述统计
        desc_path = f'out/tables/{key}_description.csv'
        data.describe().to_csv(desc_path)
        print(f"统计描述已保存至: {desc_path}")

    # 绘制原始数据图 - 检查干涉条纹特性
    for key, data in data_dict.items():
        plt.figure(figsize=(12, 6))
        plt.plot(data['wave_number'], data['reflectance'])
        plt.title(f'反射率光谱 - {key}')
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('反射率 (%)')
        plt.grid(True, alpha=0.3)
        
        # 判断数据类型
        material = 'SiC' if 'SiC' in key else 'Si'
        angle = '10°' if '10' in key else '15°'
        plt.savefig(f'out/figs/{key}_反射率光谱.png', dpi=300, bbox_inches='tight')
        plt.close()

    # 比较不同材料和入射角的数据特征
    # 硅的反射谱特性分析
    si_data_10 = data_dict['Si_10']
    si_data_15 = data_dict['Si_15']
    plt.figure(figsize=(12, 6))
    plt.plot(si_data_10['wave_number'], si_data_10['reflectance'], label='Si 10°')
    plt.plot(si_data_15['wave_number'], si_data_15['reflectance'], label='Si 15°')
    plt.title('硅样品在不同入射角下的反射率光谱')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('反射率 (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('out/figs/硅样品在不同入射角下的反射率光谱.png', dpi=300, bbox_inches='tight')  # 修正：去掉f-string中的错误
    plt.close()

    # 碳化硅的反射谱特性分析
    sic_data_10 = data_dict['SiC_10']
    sic_data_15 = data_dict['SiC_15']
    plt.figure(figsize=(12, 6))
    plt.plot(sic_data_10['wave_number'], sic_data_10['reflectance'], label='SiC 10°')
    plt.plot(sic_data_15['wave_number'], sic_data_15['reflectance'], label='SiC 15°')
    plt.title('碳化硅样品在不同入射角下的反射率光谱')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('反射率 (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('out/figs/碳化硅样品在不同入射角下的反射率光谱.png', dpi=300, bbox_inches='tight')  # 修正：去掉f-string中的错误
    plt.close()

    # 分析干涉条纹的特性 - 局部放大以观察条纹形状
    for key, data in data_dict.items():
        # 截取一小段波数范围以观察干涉条纹形状
        if len(data) > 200:
            start_idx = len(data) // 4
            end_idx = start_idx + 200
            subset = data.iloc[start_idx:end_idx]
            plt.figure(figsize=(12, 6))
            plt.plot(subset['wave_number'], subset['reflectance'])
            plt.title(f'干涉条纹局部放大 - {key}')
            plt.xlabel('波数 (cm⁻¹)')
            plt.ylabel('反射率 (%)')
            plt.grid(True, alpha=0.3)
            plt.savefig(f'out/figs/{key}_干涉条纹局部放大.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    # 修正：添加适当的返回值
    print("\n数据探索分析完成！")
    return None

# %% [markdown]
# 模型建立

# %%
def build_and_evaluate_model(data_dict):
    """建立多光束干涉模型并求解外延层厚度"""
    results = {}
    model_details = {}

    # 1. 首先判断硅晶片是否满足多光束干涉条件
    si_data_10 = data_dict['Si_10']
    si_data_15 = data_dict['Si_15']

    # 2. 计算硅样品的厚度 (使用FFT+LM混合算法)
    si_thickness_10, si_params_10, si_fit_10 = analyze_multilayer_interference(
        si_data_10['wave_number'].values,
        si_data_10['reflectance'].values,
        10,
        material='Si',
        initial_thickness=8.0,
        n_initial=3.4
    )

    si_thickness_15, si_params_15, si_fit_15 = analyze_multilayer_interference(
        si_data_15['wave_number'].values,
        si_data_15['reflectance'].values,
        15,
        material='Si',
        initial_thickness=8.0,
        n_initial=3.4
    )

    # 3. 计算碳化硅样品的厚度 (使用相同的混合算法，但模型适应不同材料)
    sic_data_10 = data_dict['SiC_10']
    sic_data_15 = data_dict['SiC_15']

    sic_thickness_10, sic_params_10, sic_fit_10 = analyze_multilayer_interference(
        sic_data_10['wave_number'].values,
        sic_data_10['reflectance'].values,
        10,
        material='SiC',
        initial_thickness=10.0,
        n_initial=2.6
    )

    sic_thickness_15, sic_params_15, sic_fit_15 = analyze_multilayer_interference(
        sic_data_15['wave_number'].values,
        sic_data_15['reflectance'].values,
        15,
        material='SiC',
        initial_thickness=10.0,
        n_initial=2.6
    )

    # 4. 保存厚度计算结果
    results['Si_thickness_10deg'] = si_thickness_10
    results['Si_thickness_15deg'] = si_thickness_15
    results['Si_thickness_average'] = (si_thickness_10 + si_thickness_15) / 2
    results['Si_thickness_diff_percent'] = abs(si_thickness_10 - si_thickness_15) / ((si_thickness_10 + si_thickness_15) / 2) * 100

    results['SiC_thickness_10deg'] = sic_thickness_10
    results['SiC_thickness_15deg'] = sic_thickness_15
    results['SiC_thickness_average'] = (sic_thickness_10 + sic_thickness_15) / 2
    results['SiC_thickness_diff_percent'] = abs(sic_thickness_10 - sic_thickness_15) / ((sic_thickness_10 + sic_thickness_15) / 2) * 100

    # 5. 保存模型参数
    model_details['Si_10deg'] = {
        'thickness': si_thickness_10,
        'refractive_index_params': {
            'A': si_params_10[1],
            'B': si_params_10[2]
        },
        'interface_params': {
            'R1': si_params_10[3],
            'R2': si_params_10[4]
        }
    }

    model_details['Si_15deg'] = {
        'thickness': si_thickness_15,
        'refractive_index_params': {
            'A': si_params_15[1],
            'B': si_params_15[2]
        },
        'interface_params': {
            'R1': si_params_15[3],
            'R2': si_params_15[4]
        }
    }

    model_details['SiC_10deg'] = {
        'thickness': sic_thickness_10,
        'refractive_index_params': {
            'A': sic_params_10[1],
            'B': sic_params_10[2]
        },
        'interface_params': {
            'R1': sic_params_10[3],
            'R2': sic_params_10[4]
        }
    }

    model_details['SiC_15deg'] = {
        'thickness': sic_thickness_15,
        'refractive_index_params': {
            'A': sic_params_15[1],
            'B': sic_params_15[2]
        },
        'interface_params': {
            'R1': sic_params_15[3],
            'R2': sic_params_15[4]
        }
    }

    # 6. 可视化拟合结果
    visualize_fits(si_data_10, si_fit_10, 'Si_10', si_thickness_10, si_params_10)
    visualize_fits(si_data_15, si_fit_15, 'Si_15', si_thickness_15, si_params_15)
    visualize_fits(sic_data_10, sic_fit_10, 'SiC_10', sic_thickness_10, sic_params_10)
    visualize_fits(sic_data_15, sic_fit_15, 'SiC_15', sic_thickness_15, sic_params_15)

    # 7. 比较双光束干涉和多光束干涉模型的结果
    # 使用简化的双光束干涉模型计算厚度
    sic_thickness_double_10, sic_double_params_10, sic_double_fit_10 = analyze_double_beam_interference_corrected(
        sic_data_10['wave_number'].values,
        sic_data_10['reflectance'].values,
        10,
        material='SiC',
        initial_thickness=10.0
    )

    sic_thickness_double_15, sic_double_params_15, sic_double_fit_15 = analyze_double_beam_interference_corrected(
        sic_data_15['wave_number'].values,
        sic_data_15['reflectance'].values,
        15,
        material='SiC',
        initial_thickness=10.0
    )

    results['SiC_double_beam_thickness_10deg'] = sic_thickness_double_10
    results['SiC_double_beam_thickness_15deg'] = sic_thickness_double_15
    results['SiC_double_beam_thickness_average'] = (sic_thickness_double_10 + sic_thickness_double_15) / 2
    results['SiC_multi_vs_double_diff_percent'] = abs(results['SiC_thickness_average'] - results['SiC_double_beam_thickness_average']) / results['SiC_thickness_average'] * 100

    # 保存详细结果到JSON
    with open('out/models/interference_model_details.json', 'w') as f:
        json.dump(model_details, f, indent=4)

    return results, model_details


def analyze_multilayer_interference(wave_numbers, reflectance, incident_angle, 
                                  material='Si', initial_thickness=10.0, n_initial=3.4):
    """
    基于多光束干涉模型分析反射谱，计算外延层厚度
    
    参数:
    wave_numbers: 波数数据 (cm^-1)
    reflectance: 反射率数据 (%)
    incident_angle: 入射角 (度)
    material: 材料类型，'Si'或'SiC'
    initial_thickness: 厚度初始估计值 (微米)
    n_initial: 折射率初始估计值

    返回:
    thickness: 计算得到的厚度 (微米)
    optimal_params: 最优拟合参数
    fitted_reflectance: 拟合得到的理论反射率
    """
    # 1. 数据预处理：将反射率从百分比转换为小数
    reflectance_decimal = reflectance / 100.0

    # 2. 使用FFT方法获得初始厚度估计
    # 先对反射率数据进行预处理，减去平均值以突出振荡成分
    reflectance_processed = reflectance_decimal - np.mean(reflectance_decimal)

    # 执行傅里叶变换
    n_points = len(wave_numbers)
    fft_result = fft.fft(reflectance_processed)
    fft_amplitude = np.abs(fft_result[:n_points//2])

    # 计算对应的"伪长度"坐标轴（对应于光程差）
    sample_spacing = (wave_numbers[-1] - wave_numbers[0]) / (n_points - 1)
    freq = fft.fftfreq(n_points, d=sample_spacing)[:n_points//2]

    # 找到最大峰值（除去零频率）
    max_idx = np.argmax(fft_amplitude[1:]) + 1
    peak_freq = freq[max_idx]

    # 估算光程差和初始厚度
    # 折射率取初始值，如硅约为3.4，碳化硅约为2.6
    n_values = {'Si': 3.4, 'SiC': 2.6}
    n_est = n_values.get(material, n_initial)

    # 将入射角转换为弧度
    theta_rad = np.radians(incident_angle)

    # 估算折射角（使用斯涅尔定律）
    sin_theta2 = np.sin(theta_rad) / n_est
    cos_theta2 = np.sqrt(1 - sin_theta2**2)

    # 估算初始厚度（从FFT峰位计算）
    # 光程差 = 2 * n * d * cos(theta2)
    # 峰频率与光程差的关系取决于FFT的实现细节
    # 这里采用一个简化的关系: peak_freq ≈ 1 / (2 * optical_path)
    optical_path = 1 / (2 * peak_freq)
    d_initial = optical_path / (2 * n_est * cos_theta2)

    # 如果初始厚度估计不合理，则使用给定的初始值
    if not (0.1 < d_initial < 100):  # 检查估计值是否在合理范围内
        d_initial = initial_thickness

    print(f"\nFFT估计的初始厚度: {d_initial:.4f} 微米 ({material}, {incident_angle}°)")

    # 3. 定义多光束干涉模型函数
    def multi_beam_model(wave_number, d, A, B, R1, R2):
        """
        多光束干涉模型（艾里公式）

        参数:
        wave_number: 波数 (cm^-1)
        d: 外延层厚度 (微米)
        A, B: 折射率模型参数 n(k) = A + B*k^2
        R1, R2: 上下界面的反射率
        """
        # 计算当前波数下的折射率
        n = A + B * wave_number**2

        # 入射角（弧度）
        theta_rad = np.radians(incident_angle)

        # 计算折射角（斯涅尔定律）
        sin_theta2 = np.sin(theta_rad) / n
        cos_theta2 = np.sqrt(1 - sin_theta2**2)

        # 计算相位差 δ = 4πnd·cos(θ₂)/λ = 4πnd·cos(θ₂)·ν
        # 其中 ν 是波数 (cm^-1)
        delta = 4 * np.pi * n * d * cos_theta2 * wave_number * 1e-4  # 转换单位: μm * cm^-1 = 1e-4

        # 艾里公式计算总反射率
        numerator = R1 + R2 + 2 * np.sqrt(R1 * R2) * np.cos(delta)
        denominator = 1 + R1 * R2 + 2 * np.sqrt(R1 * R2) * np.cos(delta)

        return numerator / denominator

    # 4. 设定初始参数和参数边界
    # 初始参数: [d, A, B, R1, R2]
    initial_params = [d_initial, n_est, 0, 0.2, 0.1]

    # 参数边界
    param_bounds = ([0.1, 1.0, 0, 0.01, 0.01], [100, 5.0, 1e-7, 0.95, 0.95])

    # 5. 执行非线性最小二乘拟合
    try:
        optimal_params, _ = optimize.curve_fit(
            multi_beam_model, 
            wave_numbers, 
            reflectance_decimal, 
            p0=initial_params,
            bounds=param_bounds,
            maxfev=5000
        )
        thickness = optimal_params[0]

        # 计算拟合后的理论反射率
        fitted_reflectance = multi_beam_model(wave_numbers, *optimal_params) * 100  # 转回百分比

        print(f"拟合成功: {material} 样品 {incident_angle}°")
        print(f"厚度: {thickness:.4f} 微米")
        print(f"折射率模型参数: A = {optimal_params[1]:.4f}, B = {optimal_params[2]:.8f}")
        print(f"界面反射率: R1 = {optimal_params[3]:.4f}, R2 = {optimal_params[4]:.4f}")

        # 计算确定系数 R²
        ss_total = np.sum((reflectance - np.mean(reflectance))**2)
        ss_residual = np.sum((reflectance - fitted_reflectance)**2)
        r_squared = 1 - (ss_residual / ss_total)

        print(f"拟合优度 R²: {r_squared:.4f}")

    except RuntimeError as e:
        print(f"拟合失败: {e}")
        # 如果拟合失败，回退到FFT估计的厚度
        thickness = d_initial
        optimal_params = initial_params
        # 使用初始参数计算理论反射率
        fitted_reflectance = multi_beam_model(wave_numbers, *optimal_params) * 100

    return thickness, optimal_params, fitted_reflectance


def analyze_double_beam_interference_corrected(wave_numbers, reflectance, incident_angle, 
                                           material='SiC', initial_thickness=10.0):
    """
    修正后的双光束干涉模型分析函数
    现在也使用拟合优化，确保与多光束模型方法一致
    """
    # 1. 数据预处理
    reflectance_decimal = reflectance / 100.0
    
    # 2. 使用FFT方法获得初始厚度估计（与多光束模型相同的方法）
    reflectance_processed = reflectance_decimal - np.mean(reflectance_decimal)
    n_points = len(wave_numbers)
    fft_result = fft.fft(reflectance_processed)
    fft_amplitude = np.abs(fft_result[:n_points//2])
    
    sample_spacing = (wave_numbers[-1] - wave_numbers[0]) / (n_points - 1)
    freq = fft.fftfreq(n_points, d=sample_spacing)[:n_points//2]
    
    max_idx = np.argmax(fft_amplitude[1:]) + 1
    peak_freq = freq[max_idx]
    
    # 估算初始厚度
    n_values = {'Si': 3.4, 'SiC': 2.6}
    n_est = n_values.get(material, 2.6)
    
    theta_rad = np.radians(incident_angle)
    sin_theta2 = np.sin(theta_rad) / n_est
    cos_theta2 = np.sqrt(1 - sin_theta2**2)
    
    optical_path = 1 / (2 * peak_freq)
    d_initial = optical_path / (2 * n_est * cos_theta2)
    
    if not (0.1 < d_initial < 100):
        d_initial = initial_thickness
    
    print(f"\n双光束模型FFT估计的初始厚度: {d_initial:.4f} 微米 ({material}, {incident_angle}°)")
    
    # 3. 定义双光束干涉模型函数
    def double_beam_model(wave_number, d, A, B, R1, R2):
        """
        双光束干涉模型（正确的公式）
        """
        # 计算当前波数下的折射率
        n = A + B * wave_number**2
        
        # 入射角（弧度）
        theta_rad = np.radians(incident_angle)
        
        # 计算折射角
        sin_theta2 = np.sin(theta_rad) / n
        cos_theta2 = np.sqrt(1 - sin_theta2**2)
        
        # 计算相位差 δ = 4πnd·cos(θ₂)/λ = 4πnd·cos(θ₂)·ν
        delta = 4 * np.pi * n * d * cos_theta2 * wave_number * 1e-4
        
        # 双光束干涉公式（正确版本）
        reflectance = R1 + R2 + 2 * np.sqrt(R1 * R2) * np.cos(delta)
        
        return reflectance
    
    # 4. 设定初始参数和参数边界（与多光束模型保持一致）
    initial_params = [d_initial, n_est, 0, 0.2, 0.1]
    param_bounds = ([0.1, 1.0, 0, 0.01, 0.01], [100, 5.0, 1e-7, 0.95, 0.95])
    
    # 5. 执行非线性最小二乘拟合
    try:
        optimal_params, _ = optimize.curve_fit(
            double_beam_model, 
            wave_numbers, 
            reflectance_decimal, 
            p0=initial_params,
            bounds=param_bounds,
            maxfev=5000
        )
        thickness = optimal_params[0]
        
        # 计算拟合后的理论反射率
        fitted_reflectance = double_beam_model(wave_numbers, *optimal_params) * 100
        
        print(f"双光束拟合成功: {material} 样品 {incident_angle}°")
        print(f"厚度: {thickness:.4f} 微米")
        print(f"折射率模型参数: A = {optimal_params[1]:.4f}, B = {optimal_params[2]:.8f}")
        print(f"界面反射率: R1 = {optimal_params[3]:.4f}, R2 = {optimal_params[4]:.4f}")
        
        # 计算确定系数 R²
        ss_total = np.sum((reflectance - np.mean(reflectance))**2)
        ss_residual = np.sum((reflectance - fitted_reflectance)**2)
        r_squared = 1 - (ss_residual / ss_total)
        
        print(f"拟合优度 R²: {r_squared:.4f}")
        
        return thickness, optimal_params, fitted_reflectance
        
    except RuntimeError as e:
        print(f"双光束拟合失败: {e}")
        # 如果拟合失败，回退到FFT估计的厚度
        thickness = d_initial
        optimal_params = initial_params
        fitted_reflectance = double_beam_model(wave_numbers, *optimal_params) * 100
        
        return thickness, optimal_params, fitted_reflectance


def compare_models_properly(data_dict):
    """
    正确比较多光束和双光束干涉模型
    """
    sic_data_10 = data_dict['SiC_10']
    
    # 使用相同的方法分析
    print("=== 多光束干涉模型分析 ===")
    multi_thickness, multi_params, multi_fit = analyze_multilayer_interference(
        sic_data_10['wave_number'].values,
        sic_data_10['reflectance'].values,
        10,
        material='SiC',
        initial_thickness=10.0,
        n_initial=2.6
    )
    
    print("\n=== 双光束干涉模型分析 ===")
    double_thickness, double_params, double_fit = analyze_double_beam_interference_corrected(
        sic_data_10['wave_number'].values,
        sic_data_10['reflectance'].values,
        10,
        material='SiC',
        initial_thickness=10.0
    )
    
    # 比较结果
    difference_abs = abs(multi_thickness - double_thickness)
    difference_percent = difference_abs / multi_thickness * 100
    
    print(f"\n=== 模型比较结果 ===")
    print(f"多光束模型厚度: {multi_thickness:.4f} 微米")
    print(f"双光束模型厚度: {double_thickness:.4f} 微米")
    print(f"绝对差异: {difference_abs:.4f} 微米")
    print(f"相对差异: {difference_percent:.2f}%")
    
    # 可视化比较
    plt.figure(figsize=(15, 10))
    
    # 子图1: 完整光谱拟合比较
    plt.subplot(2, 2, 1)
    wave_numbers = sic_data_10['wave_number'].values
    reflectance = sic_data_10['reflectance'].values
    
    plt.plot(wave_numbers, reflectance, 'k-', alpha=0.7, linewidth=1, label='实验数据')
    plt.plot(wave_numbers, multi_fit, 'r-', linewidth=2, alpha=0.8, 
             label=f'多光束模型 (d={multi_thickness:.4f} μm)')
    plt.plot(wave_numbers, double_fit, 'b--', linewidth=2, alpha=0.8, 
             label=f'双光束模型 (d={double_thickness:.4f} μm)')
    
    plt.title('碳化硅样品: 多光束vs双光束干涉模型比较')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('反射率 (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: 局部放大
    plt.subplot(2, 2, 2)
    if len(wave_numbers) > 200:
        start_idx = len(wave_numbers) // 4
        end_idx = start_idx + 200
        
        plt.plot(wave_numbers[start_idx:end_idx], reflectance[start_idx:end_idx], 'k-', alpha=0.7, label='实验数据')
        plt.plot(wave_numbers[start_idx:end_idx], multi_fit[start_idx:end_idx], 'r-', linewidth=2, alpha=0.8, label='多光束模型')
        plt.plot(wave_numbers[start_idx:end_idx], double_fit[start_idx:end_idx], 'b--', linewidth=2, alpha=0.8, label='双光束模型')
        
        plt.title('局部细节比较')
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('反射率 (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # 子图3: 残差比较
    plt.subplot(2, 2, 3)
    multi_residuals = reflectance - multi_fit
    double_residuals = reflectance - double_fit
    
    plt.plot(wave_numbers, multi_residuals, 'r-', alpha=0.7, label='多光束模型残差')
    plt.plot(wave_numbers, double_residuals, 'b-', alpha=0.7, label='双光束模型残差')
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    plt.title('拟合残差比较')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('残差 (实验 - 理论)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图4: 参数比较
    plt.subplot(2, 2, 4)
    categories = ['厚度 (μm)', '折射率 A', '折射率 B\n(×10⁸)', 'R1', 'R2']
    multi_values = [multi_params[0], multi_params[1], multi_params[2]*1e8, multi_params[3], multi_params[4]]
    double_values = [double_params[0], double_params[1], double_params[2]*1e8, double_params[3], double_params[4]]
    
    x = np.arange(len(categories))
    width = 0.35
    
    plt.bar(x - width/2, multi_values, width, label='多光束模型', alpha=0.8)
    plt.bar(x + width/2, double_values, width, label='双光束模型', alpha=0.8)
    
    plt.title('拟合参数比较')
    plt.xlabel('参数')
    plt.ylabel('参数值')
    plt.xticks(x, categories)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('out/figs/拟合参数比较.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'multi_thickness': multi_thickness,
        'double_thickness': double_thickness,
        'difference_abs': difference_abs,
        'difference_percent': difference_percent,
        'multi_params': multi_params,
        'double_params': double_params
    }


def visualize_fits(data, fitted_reflectance, key, thickness, params):
    """可视化拟合结果"""
    wave_numbers = data['wave_number'].values
    reflectance = data['reflectance'].values
    
    # 1. 全范围拟合结果
    plt.figure(figsize=(14, 8))
    plt.plot(wave_numbers, reflectance, 'b-', alpha=0.7, label='实验数据')
    plt.plot(wave_numbers, fitted_reflectance, 'r-', alpha=0.7, label='拟合模型')

    # 添加标题和标签
    material = 'SiC' if 'SiC' in key else 'Si'
    angle = '10°' if '10' in key else '15°'
    plt.title(f'{material} 样品 ({angle} 入射角) 反射谱拟合 - 厚度: {thickness:.4f} μm')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('反射率 (%)')

    # 添加拟合参数信息
    A, B = params[1], params[2]
    R1, R2 = params[3], params[4]
    param_text = f'厚度 d = {thickness:.4f} μm\n'
    param_text += f'折射率: n = {A:.4f} + {B:.8f}·k²\n'
    param_text += f'界面反射率: R₁ = {R1:.4f}, R₂ = {R2:.4f}'

    plt.annotate(param_text, xy=(0.02, 0.96), xycoords='axes fraction',
                bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.8),
                va='top', fontsize=10)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'out/figs/{key}_全范围样品拟合.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. 局部放大以查看拟合细节
    if len(wave_numbers) > 200:
        # 选取中间一段
        start_idx = len(wave_numbers) // 4
        end_idx = start_idx + 200

        plt.figure(figsize=(14, 8))
        plt.plot(wave_numbers[start_idx:end_idx], reflectance[start_idx:end_idx], 'b-', label='实验数据')
        plt.plot(wave_numbers[start_idx:end_idx], fitted_reflectance[start_idx:end_idx], 'r-', label='拟合模型')

        plt.title(f'{material} 样品 ({angle} 入射角) 反射谱拟合 - 局部细节')
        plt.xlabel('波数 (cm⁻¹)')
        plt.ylabel('反射率 (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'out/figs/{key}_局部样品拟合.png', dpi=300, bbox_inches='tight')
        plt.close()

    # 3. 残差分析
    residuals = reflectance - fitted_reflectance

    plt.figure(figsize=(14, 6))
    plt.plot(wave_numbers, residuals, 'g-')
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.7)
    plt.title(f'{material} 样品 ({angle} 入射角) 拟合残差')
    plt.xlabel('波数 (cm⁻¹)')
    plt.ylabel('残差 (实验 - 理论)')

    # 计算残差统计量
    mean_residual = np.mean(residuals)
    std_residual = np.std(residuals)
    stats_text = f'平均残差: {mean_residual:.4f}\n标准差: {std_residual:.4f}'

    plt.annotate(stats_text, xy=(0.02, 0.96), xycoords='axes fraction',
                bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.8),
                va='top', fontsize=10)

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'out/figs/{key}_拟合残差.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 4. 绘制残差的直方图和QQ图检验残差是否符合正态分布
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.hist(residuals, bins=30, density=True, alpha=0.7, color='skyblue')

    # 拟合正态分布
    mu, sigma = stats.norm.fit(residuals)
    x = np.linspace(min(residuals), max(residuals), 100)
    p = stats.norm.pdf(x, mu, sigma)
    plt.plot(x, p, 'k--', linewidth=1.5, 
             label=f'正态分布\nμ={mu:.4f}, σ={sigma:.4f}')

    plt.title(f'{material} 样品 ({angle}) 残差分布')
    plt.xlabel('残差')
    plt.ylabel('概率密度')
    plt.legend()

    # QQ图
    plt.subplot(1, 2, 2)
    stats.probplot(residuals, plot=plt)
    plt.title(f'{material} 样品 ({angle}) 残差QQ图')

    plt.tight_layout()
    plt.savefig(f'out/figs/{key}_残差分布.png', dpi=300, bbox_inches='tight')
    plt.close()

# %% [markdown]
# 稳健性与消融

# %%
def robustness_checks(data_dict, model_details):
    """执行稳健性分析和消融实验"""
    results = {}

    # 1. 波数范围变化的敏感性分析
    si_data_10 = data_dict['Si_10']

    # 使用不同的波数范围子集
    wave_ranges = [
        (0, 1.0),        # 全范围
        (0, 0.5),        # 前半部分
        (0.5, 1.0),      # 后半部分
        (0.25, 0.75)     # 中间部分
    ]

    results['wave_range_sensitivity'] = []

    for start_ratio, end_ratio in wave_ranges:
        start_idx = int(len(si_data_10) * start_ratio)
        end_idx = int(len(si_data_10) * end_ratio)

        # 保证至少有100个数据点
        if end_idx - start_idx < 100:
            continue

        subset = si_data_10.iloc[start_idx:end_idx].copy()

        try:
            thickness, params, _ = analyze_multilayer_interference(
                subset['wave_number'].values,
                subset['reflectance'].values,
                10,
                material='Si',
                initial_thickness=model_details['Si_10deg']['thickness'],
                n_initial=model_details['Si_10deg']['refractive_index_params']['A']
            )

            range_info = {
                'start_ratio': start_ratio,
                'end_ratio': end_ratio,
                'data_points': len(subset),
                'thickness': thickness,
                'relative_diff_percent': abs(thickness - model_details['Si_10deg']['thickness']) / model_details['Si_10deg']['thickness'] * 100
            }

            results['wave_range_sensitivity'].append(range_info)
        
        except Exception as e:
            print(f"警告: 波数范围 {start_ratio}-{end_ratio} 分析失败: {e}")
            continue

    # 绘制波数范围敏感性结果
    if results['wave_range_sensitivity']:  # 检查是否有有效结果
        plt.figure(figsize=(10, 6))
        range_labels = [f"{r['start_ratio']:.1f}-{r['end_ratio']:.1f}" for r in results['wave_range_sensitivity']]
        thickness_values = [r['thickness'] for r in results['wave_range_sensitivity']]
        rel_diff = [r['relative_diff_percent'] for r in results['wave_range_sensitivity']]

        bar_positions = np.arange(len(range_labels))
        bar_width = 0.35

        # 双Y轴图: 厚度和相对差异
        fig, ax1 = plt.subplots(figsize=(12, 6))
        bars1 = ax1.bar(bar_positions - bar_width/2, thickness_values, bar_width, label='厚度', color='skyblue')
        ax1.set_xlabel('波数范围比例')
        ax1.set_ylabel('厚度 (μm)', color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')
        ax1.set_xticks(bar_positions)
        ax1.set_xticklabels(range_labels)

        # 右侧Y轴: 相对差异
        ax2 = ax1.twinx()
        bars2 = ax2.bar(bar_positions + bar_width/2, rel_diff, bar_width, label='相对差异 (%)', color='coral')
        ax2.set_ylabel('相对差异 (%)', color='red')
        ax2.tick_params(axis='y', labelcolor='red')

        # 添加图例
        fig.tight_layout()
        fig.legend([bars1, bars2], ['厚度', '相对差异 (%)'], loc='upper right', bbox_to_anchor=(1, 1))
        plt.title('不同波数范围对硅厚度计算的敏感性分析')
        plt.grid(True, alpha=0.3)

        plt.savefig('out/figs/不同波数范围对硅厚度计算的敏感性分析.png', dpi=300, bbox_inches='tight')
        plt.close()

    # 2. 多光束vs双光束干涉模型对比 (模型消融实验)
    # 使用SiC数据
    sic_data_10 = data_dict['SiC_10']

    try:
        # 多光束干涉计算结果
        multi_thickness, multi_params, multi_fit = analyze_multilayer_interference(
            sic_data_10['wave_number'].values,
            sic_data_10['reflectance'].values,
            10,
            material='SiC',
            initial_thickness=model_details['SiC_10deg']['thickness'],
            n_initial=model_details['SiC_10deg']['refractive_index_params']['A']
        )

        double_thickness, double_params, double_fit = analyze_double_beam_interference_corrected(
            sic_data_10['wave_number'].values,
            sic_data_10['reflectance'].values,
            10,
            material='SiC',
            initial_thickness=10.0
        )

        # 保存结果
        results['model_ablation'] = {
            'multi_beam_thickness': multi_thickness,
            'double_beam_thickness': double_thickness,
            'difference_absolute': abs(multi_thickness - double_thickness),
            'difference_percent': abs(multi_thickness - double_thickness) / multi_thickness * 100
        }

        # 可视化双光束vs多光束模型对比
        # 选取一小段数据进行直观比较
        if len(sic_data_10) > 200:
            start_idx = len(sic_data_10) // 4
            end_idx = start_idx + 200
            subset_wave = sic_data_10['wave_number'].values[start_idx:end_idx]
            subset_refl = sic_data_10['reflectance'].values[start_idx:end_idx]
            subset_multi_fit = multi_fit[start_idx:end_idx]

            # 计算双光束模型拟合曲线 - 修正版本
            try:
                n = model_details['SiC_10deg']['refractive_index_params']['A']
                theta_rad = np.radians(10)
                
                # 修正：检查折射率是否合理
                if n <= 1:
                    print(f"警告: 折射率值异常 (n={n}), 使用默认值")
                    n = 2.65  # SiC的典型折射率
                
                # 修正：避免除零错误和数值问题
                sin_theta_n = np.sin(theta_rad) / n
                if sin_theta_n >= 1:
                    cos_theta2 = 0.1  # 避免数值问题
                else:
                    cos_theta2 = np.sqrt(1 - sin_theta_n**2)

                # 计算相位 - 修正单位转换
                phase = 4 * np.pi * n * double_thickness * cos_theta2 * subset_wave * 1e-4  # 修正: 1e-6用于μm到m的转换
                
                # 双光束干涉模拟 - 改进版本
                R1 = ((n - 1) / (n + 1))**2
                R2 = 0.1  # 假设的衬底反射率
                
                # 修正干涉公式
                double_beam_fit = (R1 + R2 + 2*np.sqrt(R1*R2)*np.cos(phase)) * 100
                
                # 确保反射率在合理范围内
                double_beam_fit = np.clip(double_beam_fit, 0, 100)

                plt.figure(figsize=(14, 8))
                plt.plot(subset_wave, subset_refl, 'k-', alpha=0.7, label='实验数据')
                plt.plot(subset_wave, subset_multi_fit, 'r-', linewidth=2, alpha=0.7, 
                        label=f'多光束模型 (d={multi_thickness:.4f} μm)')
                plt.plot(subset_wave, double_beam_fit, 'b--', linewidth=2, alpha=0.7, 
                        label=f'双光束模型 (d={double_thickness:.4f} μm)')

                plt.title('碳化硅样品: 多光束vs双光束干涉模型对比')
                plt.xlabel('波数 (cm⁻¹)')
                plt.ylabel('反射率 (%)')
                plt.legend()
                plt.grid(True, alpha=0.3)

                # 添加差异信息
                diff_text = (f'厚度差异: {results["model_ablation"]["difference_absolute"]:.4f} μm '
                           f'({results["model_ablation"]["difference_percent"]:.2f}%)')
                plt.annotate(diff_text, xy=(0.02, 0.96), xycoords='axes fraction',
                            bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.8),
                            va='top', fontsize=10)

                plt.savefig('out/figs/碳化硅样品: 多光束vs双光束干涉模型对比.png', dpi=300, bbox_inches='tight')
                plt.close()
                
            except Exception as e:
                print(f"警告: 双光束模型可视化失败: {e}")

    except Exception as e:
        print(f"警告: 模型消融实验失败: {e}")
        results['model_ablation'] = {'error': str(e)}

    # 3. 初始值敏感性分析
    initial_thickness_factors = [0.5, 0.8, 1.0, 1.2, 1.5]
    base_thickness = model_details['Si_10deg']['thickness']

    results['initial_value_sensitivity'] = []

    for factor in initial_thickness_factors:
        init_d = base_thickness * factor

        try:
            thickness, params, _ = analyze_multilayer_interference(
                si_data_10['wave_number'].values,
                si_data_10['reflectance'].values,
                10,
                material='Si',
                initial_thickness=init_d,
                n_initial=model_details['Si_10deg']['refractive_index_params']['A']
            )

            sensitivity_info = {
                'initial_factor': factor,
                'initial_thickness': init_d,
                'final_thickness': thickness,
                'convergence_diff': abs(thickness - base_thickness) / base_thickness * 100
            }

            results['initial_value_sensitivity'].append(sensitivity_info)
            
        except Exception as e:
            print(f"警告: 初始值因子 {factor} 分析失败: {e}")
            continue

    # 绘制初始值敏感性结果
    if results['initial_value_sensitivity']:  # 检查是否有有效结果
        init_factors = [r['initial_factor'] for r in results['initial_value_sensitivity']]
        final_thickness = [r['final_thickness'] for r in results['initial_value_sensitivity']]
        conv_diff = [r['convergence_diff'] for r in results['initial_value_sensitivity']]

        # 双Y轴图
        fig, ax1 = plt.subplots(figsize=(12, 6))
        ax1.plot(init_factors, final_thickness, 'bo-', linewidth=2, markersize=8, label='最终厚度')
        ax1.set_xlabel('初始厚度倍率')
        ax1.set_ylabel('最终厚度 (μm)', color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')
        ax1.axhline(y=base_thickness, color='b', linestyle='--', alpha=0.5, label='基准厚度')

        # 右侧Y轴: 相对差异
        ax2 = ax1.twinx()
        ax2.plot(init_factors, conv_diff, 'ro-', linewidth=2, markersize=8, label='相对差异')
        ax2.set_ylabel('相对差异 (%)', color='red')
        ax2.tick_params(axis='y', labelcolor='red')

        plt.title('初始厚度估计对最终结果的敏感性分析')
        plt.grid(True, alpha=0.3)

        # 修正图例处理
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')

        plt.tight_layout()
        plt.savefig('out/figs/初始厚度估计对最终结果的敏感性分析.png', dpi=300, bbox_inches='tight')
        plt.close()

    return results

# %%
def export_results(results, robustness_results):
    """导出计算结果和分析"""

    # 组织厚度计算结果
    metrics = {
        'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'thickness_results': {
            'silicon': {
                '10deg': results['Si_thickness_10deg'],
                '15deg': results['Si_thickness_15deg'],
                'average': results['Si_thickness_average'],
                'difference_percent': results['Si_thickness_diff_percent']
            },
            'silicon_carbide': {
                'multi_beam': {
                    '10deg': results['SiC_thickness_10deg'],
                    '15deg': results['SiC_thickness_15deg'],
                    'average': results['SiC_thickness_average'],
                    'difference_percent': results['SiC_thickness_diff_percent']
                },
                'double_beam': {
                    '10deg': results['SiC_double_beam_thickness_10deg'],
                    '15deg': results['SiC_double_beam_thickness_15deg'],
                    'average': results['SiC_double_beam_thickness_average']
                },
                'model_comparison': {
                    'multi_vs_double_diff_percent': results['SiC_multi_vs_double_diff_percent']
                }
            }
        },
        'robustness': {
            'wave_range_sensitivity': robustness_results['wave_range_sensitivity'],
            'model_ablation': robustness_results['model_ablation'],
            'initial_value_sensitivity': robustness_results['initial_value_sensitivity']
        }
    }
    
    # 保存到JSON文件
    with open('out/metrics.json', 'w', encoding='utf-8') as f:  # 修改：添加encoding参数
        json.dump(metrics, f, indent=4, ensure_ascii=False)  # 修改：添加ensure_ascii=False以支持中文

    # 创建结果表格
    thickness_table = pd.DataFrame({
        '材料': ['硅 (Si)', '硅 (Si)', '碳化硅 (SiC) - 多光束', '碳化硅 (SiC) - 多光束', '碳化硅 (SiC) - 双光束', '碳化硅 (SiC) - 双光束'],
        '入射角': ['10°', '15°', '10°', '15°', '10°', '15°'],
        '厚度 (μm)': [
            results['Si_thickness_10deg'],
            results['Si_thickness_15deg'],
            results['SiC_thickness_10deg'],
            results['SiC_thickness_15deg'],
            results['SiC_double_beam_thickness_10deg'],
            results['SiC_double_beam_thickness_15deg']
        ]
    })

    # 保存表格
    thickness_table.to_csv('out/tables/thickness_results.csv', index=False, encoding='utf-8')  # 修改：添加encoding参数

    # 创建模型比较表
    model_comparison = pd.DataFrame({
        '材料': ['硅 (Si)', '碳化硅 (SiC)'],
        '多光束厚度 (μm)': [results['Si_thickness_average'], results['SiC_thickness_average']],
        '双光束厚度 (μm)': ['N/A', results['SiC_double_beam_thickness_average']],
        '相对差异 (%)': ['N/A', results['SiC_multi_vs_double_diff_percent']]
    })

    model_comparison.to_csv('out/tables/model_comparison.csv', index=False, encoding='utf-8')  # 修改：添加encoding参数

    # 创建综合报告
    with open('out/tables/summary_report.txt', 'w', encoding='utf-8') as f:  # 修改：添加encoding参数
        f.write("碳化硅外延层厚度的确定 - 问题三求解报告\n")
        f.write("=" * 50 + "\n\n")

        f.write("1. 多光束干涉的必要条件:\n")
        f.write("   - 上下界面的反射率乘积 R₁·R₂ 不可忽略\n")
        f.write("   - 干涉条纹呈现尖锐峰和宽平谷的特征\n\n")

        f.write("2. 硅晶圆片厚度计算结果:\n")
        f.write(f"   - 10°入射角: {results['Si_thickness_10deg']:.4f} μm\n")
        f.write(f"   - 15°入射角: {results['Si_thickness_15deg']:.4f} μm\n")
        f.write(f"   - 平均厚度: {results['Si_thickness_average']:.4f} μm\n")
        f.write(f"   - 相对差异: {results['Si_thickness_diff_percent']:.2f}%\n\n")

        f.write("3. 碳化硅晶圆片厚度计算结果:\n")
        f.write("   3.1 多光束干涉模型:\n")
        f.write(f"       - 10°入射角: {results['SiC_thickness_10deg']:.4f} μm\n")
        f.write(f"       - 15°入射角: {results['SiC_thickness_15deg']:.4f} μm\n")
        f.write(f"       - 平均厚度: {results['SiC_thickness_average']:.4f} μm\n")
        f.write(f"       - 相对差异: {results['SiC_thickness_diff_percent']:.2f}%\n\n")

        f.write("   3.2 双光束干涉模型 (对比):\n")
        f.write(f"       - 10°入射角: {results['SiC_double_beam_thickness_10deg']:.4f} μm\n")
        f.write(f"       - 15°入射角: {results['SiC_double_beam_thickness_15deg']:.4f} μm\n")
        f.write(f"       - 平均厚度: {results['SiC_double_beam_thickness_average']:.4f} μm\n\n")

        f.write("   3.3 模型比较:\n")
        f.write(f"       - 多光束vs双光束差异: {results['SiC_multi_vs_double_diff_percent']:.2f}%\n\n")

        f.write("4. 稳健性分析摘要:\n")
        f.write("   4.1 波数范围敏感性:\n")
        for i, r in enumerate(robustness_results['wave_range_sensitivity']):
            f.write(f"       - 范围 {r['start_ratio']:.1f}-{r['end_ratio']:.1f}: 厚度={r['thickness']:.4f} μm, 差异={r['relative_diff_percent']:.2f}%\n")

        f.write("\n   4.2 初始值敏感性:\n")
        for i, r in enumerate(robustness_results['initial_value_sensitivity']):
            f.write(f"       - 初始倍率 {r['initial_factor']:.1f}x: 最终厚度={r['final_thickness']:.4f} μm, 差异={r['convergence_diff']:.2f}%\n")

        f.write("\n   4.3 多光束vs双光束模型消融实验:\n")
        f.write(f"       - 多光束模型厚度: {robustness_results['model_ablation']['multi_beam_thickness']:.4f} μm\n")
        f.write(f"       - 双光束模型厚度: {robustness_results['model_ablation']['double_beam_thickness']:.4f} μm\n")
        f.write(f"       - 差异: {robustness_results['model_ablation']['difference_absolute']:.4f} μm ({robustness_results['model_ablation']['difference_percent']:.2f}%)\n\n")

        f.write("5. 结论:\n")
        # 比较多光束和双光束结果，判断碳化硅是否需要多光束模型
        diff_percent = results['SiC_multi_vs_double_diff_percent']
        if diff_percent < 1.0:
            conclusion = "碳化硅样品的双光束和多光束模型结果相差不大，说明多光束干涉效应不明显，可以使用简化的双光束模型。"
        elif diff_percent < 5.0:
            conclusion = "碳化硅样品表现出一定的多光束干涉特性，使用多光束模型可以提高计算精度。"
        else:
            conclusion = "碳化硅样品表现出显著的多光束干涉特性，必须使用多光束干涉模型以获得准确结果。"

        f.write(f"   {conclusion}\n")
        # 比较不同入射角的一致性，判断结果可靠性
        if results['Si_thickness_diff_percent'] < 5.0 and results['SiC_thickness_diff_percent'] < 5.0:
            reliability = "不同入射角下的计算结果具有良好的一致性，表明模型稳定可靠。"
        else:
            reliability = "不同入射角下的结果存在一定差异，可能需要进一步改进模型或重新检查实验数据。"

        f.write(f"   {reliability}\n")

    print(f"\n结果已导出至: {os.path.abspath('out/metrics.json')}")
    print(f"详细报告: {os.path.abspath('out/tables/summary_report.txt')}")
    # 删除：移除多余的return语句

# %%
def main():
    """主函数，执行整个处理流程"""
    print("开始执行碳化硅外延层厚度确定 - 问题三")
    
    # 新增：创建必要的目录
    os.makedirs('out', exist_ok=True)
    os.makedirs('out/tables', exist_ok=True) 
    os.makedirs('out/models', exist_ok=True)  # 新增：为模型详细参数创建目录
    
    # 1. 读取或生成数据
    data_dict = load_or_simulate_data()
    
    # 2. 数据探索
    explore_data(data_dict)
    
    # 3. 建立模型并求解
    results, model_details = build_and_evaluate_model(data_dict)
    
    # 4. 稳健性分析
    robustness_results = robustness_checks(data_dict, model_details)
    
    # 5. 导出结果
    export_results(results, robustness_results)
    
    print("\n计算完成。结果摘要:")
    print(f"硅外延层厚度: {results['Si_thickness_average']:.4f} μm")
    print(f"碳化硅外延层厚度 (多光束模型): {results['SiC_thickness_average']:.4f} μm")
    print(f"碳化硅外延层厚度 (双光束模型): {results['SiC_double_beam_thickness_average']:.4f} μm")
    print(f"多光束干涉对碳化硅厚度计算的影响: {results['SiC_multi_vs_double_diff_percent']:.2f}%")
    
    print("\n关键文件路径:")
    print(f"计算结果指标: {os.path.abspath('out/metrics.json')}")
    print(f"结果汇总报告: {os.path.abspath('out/tables/summary_report.txt')}")
    print(f"厚度计算表格: {os.path.abspath('out/tables/thickness_results.csv')}") 
    print(f"模型详细参数: {os.path.abspath('out/models/interference_model_details.json')}")

if __name__ == "__main__":  # 修正：__name__ 和 __main__ 的下划线格式
    main()


