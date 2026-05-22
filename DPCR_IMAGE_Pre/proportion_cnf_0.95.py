import numpy as np
from statsmodels.stats.proportion import proportion_confint


def calculate_ddpcr_concentration_with_diameter(pos_droplets, total_droplets, diameter_um=115, confidence=0.95):
    """
    考虑液滴直径的 ddPCR 绝对浓度及置信区间计算 (单位: copies/µL)
    :param pos_droplets: 阳性液滴数
    :param total_droplets: 总有效液滴数
    :param diameter_um: 液滴直径，单位微米 (µm)
    :param confidence: 置信水平，默认 0.95 (95% CI)
    """
    # 1. 计算单液滴体积 (单位: µL)
    # 1 µm³ = 1e-9 µL
    v_droplet_ul = (1 / 6) * np.pi * (diameter_um ** 3) * 1e-9

    # 2. 计算阳性比例 f 及其 Wilson 置信区间
    f = pos_droplets / total_droplets
    f_low, f_high = proportion_confint(
        count=pos_droplets,
        nobs=total_droplets,
        alpha=1 - confidence,
        method='wilson'
    )

    # 3. 计算每液滴平均拷贝数 lambda
    lambda_val = -np.log(1 - f) if f < 1.0 else np.inf
    lambda_low = -np.log(1 - f_low)
    lambda_high = -np.log(1 - f_high) if f_high < 1.0 else np.inf

    # 4. 结合液滴体积，换算为绝对浓度 (copies/µL)
    concentration = lambda_val / v_droplet_ul
    conc_low = lambda_low / v_droplet_ul
    conc_high = lambda_high / v_droplet_ul

    return {
        "droplet_volume_uL": v_droplet_ul,
        "concentration_estimate": concentration,
        "ci_lower_uL": conc_low,
        "ci_upper_uL": conc_high,
        "error_minus": concentration - conc_low,  # 下误差棒长度
        "error_plus": conc_high - concentration  # 上误差棒长度
    }


# --- 测试运行 ---
if __name__ == "__main__":

    postive_num = 79
    negtive_num = 17321

    # 示例：总液滴 15000 个，阳性 50 个，液滴直径 115 微米
    res = calculate_ddpcr_concentration_with_diameter(postive_num, postive_num+negtive_num, diameter_um=100)

    print(f"绝对浓度估算值: {res['concentration_estimate']:.2f} copies/µL")
    print(f"95% 置信区间: [{res['ci_lower_uL']:.2f}, {res['ci_upper_uL']:.2f}] copies/µL")
    print(f"作图用下误差棒长度: {res['error_minus']:.2f}")
    print(f"作图用上误差棒长度: {res['error_plus']:.2f}")