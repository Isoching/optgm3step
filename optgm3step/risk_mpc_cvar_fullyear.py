# -*- coding: utf-8 -*-
"""
风险规避的滚动决策（随机情景 + CVaR 正则）快速版本
模拟约 90 天（2160 小时），确保运行速度可控。

核心功能：
1) 生成小时级的 风电/光伏/电价/需求/CO2 供给与纯度 时间序列
2) 每个小时做一次“单步滚动优化”
   - 只在一个很小的离散动作集合里选择（电解功率比例 + H2/CO 设定点）
   - 用多个随机情景评估动作的风险
   - 目标函数 = 平均损失 + CVaR(尾部风险) 加权
3) 用更严格的“可行性投影”处理 H2/CO 比例偏离（通过 feas_factor 降低有效合成气）
4) 输出 CSV 与多张时间序列图

注意：这是一个可运行的教学级 demo，不是严格的机理模型或完整工厂模型。
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import random

# ------------------------------
# 0) 工具函数：CVaR 计算
# ------------------------------
def cvar_alpha(loss_samples, alpha=0.9):
    """
    给定一组损失样本 loss_samples（越大越差）
    计算置信水平 alpha 下的 CVaR（也叫 Expected Shortfall）
    含义：最坏 (1-alpha) 尾部损失的平均值
    """
    ls = np.sort(loss_samples)                      # 按损失从小到大排序
    k = int(np.ceil(alpha * len(ls))) - 1           # VaR 的索引位置
    k = max(0, min(k, len(ls) - 1))                 # 防止越界
    tail = ls[k:]                                   # VaR 及更差的尾部样本
    return np.mean(tail) if len(tail) > 0 else ls[k]

# ------------------------------
# 1) 全局配置参数
# ------------------------------

HOURS = 24 * 90                      # 总时长：90 天，每小时一个时间步
DT_H = 1.0                           # 时间步长：1 小时

# 装置与过程参数（简化代理参数）
P_ELE_MAX = 20000.0                  # 电解系统最大功率（kW）
P_ELE_MIN = 0.0                      # 最小功率（kW）
A_ELE = 4000.0                       # 等效电极面积（m^2），用于把功率转成电流密度 proxy
AUX_POWER = 1500.0                   # 辅机耗电（kW），比如泵、压缩机等
RHO_MIN, RHO_MAX = 1.8, 2.6          # H2/CO 合成气比例的可行范围
S_MEOH_MIN, S_MEOH_MAX = 0.0, 2.0e5  # 甲醇库存上下限（kmol）
START_S = 0.5 * S_MEOH_MAX           # 初始库存（kmol）

# eCO2R 与电解产物的简化关系（完全是代理形式，不是严格电化学机理）
ETA_F0 = 0.85                        # 初始法拉第效率 proxy
ALPHA_ETA = 0.25                     # 催化剂退化对 FE 的影响强度
SYN_GAIN = 0.90                      # 合成单元整体增益，代表合成效率 proxy

K_H2 = 0.018                         # H2 产量系数（kmol/kWh）
K_CO = 0.012                         # CO 产量系数（kmol/kWh），再乘以 etaF

# 催化剂“等效健康消耗” EHC 成本模型（惩罚高负荷与快速波动）
CAT_COST_PER_EHC = 80.0
BETA_EHC_J2 = 1e-6                   # 与电流密度平方相关
BETA_EHC_DJ = 5e-3                   # 与电流密度变化幅度相关（惩罚波动）

# 经济参数
P_MEOH = 260.0                       # 甲醇售价（USD per kmol）
LAMBDA_RATIO = 2e4                   # H2/CO 比例偏离惩罚系数（越大越严格）
LAMBDA_INV = 5.0                     # 库存越界惩罚系数（较温和）

# CO2 供给与需求的随机过程参数
FCO2_MU, FCO2_SIG = 8000.0, 800.0    # CO2 流量均值与标准差（kmol/h）
DEMAND_MU, DEMAND_SIG = 420.0, 60.0  # 需求均值与标准差（kmol/h）

# 可再生能源装机（kW）
WIND_CAP = 12000.0
SOLAR_CAP = 10000.0

# 电价 AR(1) 随机过程参数（并让 RES 多时电价略降）
PRICE_BASE = 0.08                    # USD/kWh
PRICE_SIG = 0.02
PRICE_PHI = 0.94

# 固定随机种子，保证可复现
np.random.seed(2025)
random.seed(2025)

# 输出目录
OUTDIR = os.path.join(os.getcwd(), "results")
os.makedirs(OUTDIR, exist_ok=True)

# ------------------------------
# 2) 生成 90 天外生时间序列（风、光、价、需、CO2）
# ------------------------------
t = np.arange(HOURS)
daily = 2 * np.pi * (t % 24) / 24.0
season = 2 * np.pi * (t / HOURS)     # 90 天内的“季节性”缓慢变化

# 2.1 风电容量因子
wind_cf = (
    0.45
    + 0.12 * np.sin(season + 0.3)
    + 0.08 * np.sin(3 * season)
    + 0.10 * np.random.randn(HOURS)
)
wind_cf = np.clip(wind_cf, 0.0, 1.0)
P_wind = WIND_CAP * wind_cf

# 2.2 光伏容量因子（白天有输出）
solar_day = np.maximum(0.0, np.sin(daily))         # 夜间为 0，白天为正
solar_env = 0.75 + 0.15 * np.sin(season - 0.8)     # 季节性光照强弱
solar_cf = np.clip(solar_env * solar_day + 0.03 * np.random.randn(HOURS), 0.0, 1.0)
P_solar = SOLAR_CAP * solar_cf

# 2.3 总可再生出力
P_RES = P_wind + P_solar

# 2.4 电价 AR(1)，并让 RES 高时价格略低
price = np.zeros(HOURS)
price[0] = PRICE_BASE
for i in range(1, HOURS):
    res_factor = 0.015 * (P_RES[i] / (WIND_CAP + SOLAR_CAP) - 0.5)  # RES 高则 res_factor 正，价格会被减一点
    noise = np.random.randn() * PRICE_SIG
    price[i] = max(0.0, PRICE_BASE + PRICE_PHI * (price[i - 1] - PRICE_BASE) + noise - res_factor)

# 2.5 需求：带周周期 + 随机扰动
weekly = 2 * np.pi * (t % (24 * 7)) / (24.0 * 7.0)
demand = np.clip(DEMAND_MU + 30.0 * np.sin(weekly + 0.2) + np.random.randn(HOURS) * DEMAND_SIG, 0.0, None)

# 2.6 CO2 纯度：两状态马尔可夫链（高纯与低纯在时间上成团出现）
z_states = (0.96, 0.86)
P_trans = np.array([[0.985, 0.015], [0.08, 0.92]])
z_idx = np.zeros(HOURS, dtype=int)
for i in range(1, HOURS):
    z_idx[i] = 0 if random.random() < P_trans[z_idx[i - 1], 0] else 1
z_co2 = np.array([z_states[k] for k in z_idx])

# 2.7 CO2 流量：正态扰动并裁剪到合理范围
F_co2 = np.clip(np.random.normal(FCO2_MU, FCO2_SIG, HOURS), 0.3 * FCO2_MU, 1.7 * FCO2_MU)

# ------------------------------
# 3) 风险规避的单步滚动优化（每小时做一次动作选择）
# ------------------------------

# 3.1 动作集合：离散化以保证速度
P_FACTORS = np.array([0.2, 0.5, 0.8])     # 电解功率取最大值的比例
RHO_SETPOINTS = np.array([2.0, 2.4])      # 合成气 H2/CO 设定点（注意：当前代码主要用作记录，物理影响较弱）

# 3.2 风险参数
N_SCEN = 12         # 每小时随机生成的情景数（越大越稳健但越慢）
ALPHA = 0.9         # CVaR 置信水平
LAMBDA_CVAR = 0.9   # CVaR 权重，越大越保守

# 3.3 用于存储结果的数组
P_ele = np.zeros(HOURS)
rho = np.zeros(HOURS)
ship = np.zeros(HOURS)
n_meoh = np.zeros(HOURS)
S_meoh = np.zeros(HOURS)
x_cat = np.zeros(HOURS)
revenue = np.zeros(HOURS)
elec_cost = np.zeros(HOURS)
cat_cost = np.zeros(HOURS)
ratio_violation = np.zeros(HOURS)
profit = np.zeros(HOURS)

# 3.4 状态变量初始化
S = START_S     # 甲醇库存
x = 0.0         # 催化剂退化状态（0 好，往上变差）
prev_j = 0.0    # 上一时刻的电流密度 proxy，用于惩罚快速变化

def simulate_one_step(i, P_set, rho_set, S_curr, x_curr, prev_j_curr, scen):
    """
    单步仿真：给定当前时刻 i，动作（P_set, rho_set），当前状态（S_curr, x_curr, prev_j_curr）
    以及一个随机情景 scen，返回本小时的损失与状态更新。

    重要：这是简化代理模型，用于演示“滚动 + 风险”思想。
    """
    # 读取情景变量
    price_s = scen["price"]      # 电价
    P_RES_s = scen["P_RES"]      # 可再生出力
    z_s = scen["z"]              # CO2 纯度
    F_s = scen["F"]              # CO2 流量

    # 动作投影到允许范围
    P_act = float(np.clip(P_set, P_ELE_MIN, P_ELE_MAX))
    rho_act = float(np.clip(rho_set, RHO_MIN, RHO_MAX))  # 当前版本主要用于记录

    # 催化剂退化导致 FE 下降
    etaF = max(0.0, ETA_F0 - ALPHA_ETA * x_curr)

    # 电解产物生成（kmol/h），与功率线性关系
    n_H2 = K_H2 * P_act * DT_H
    n_CO = K_CO * etaF * P_act * DT_H

    # 实际 H2/CO 比值
    actual_ratio = (n_H2 / n_CO) if n_CO > 1e-9 else RHO_MAX + 10.0

    # 比值偏离量 rv（用于惩罚与可行性折减）
    if actual_ratio < RHO_MIN:
        rv = RHO_MIN - actual_ratio
    elif actual_ratio > RHO_MAX:
        rv = actual_ratio - RHO_MAX
    else:
        rv = 0.0

    # 更严格可行性投影：偏离越大，有效合成气越少
    feas_factor = 1.0 / (1.0 + 5.0 * rv)
    syngas_kmol = feas_factor * (n_H2 + n_CO)

    # CO2 纯度影响：把 z 映射到 0 到 1 的可用因子
    purity_factor = max(0.0, (z_s - 0.75) / 0.25)

    # CO2 流量影响：按均值加 3σ 归一化并裁剪到 0 到 1
    co2_factor = np.clip(F_s / (FCO2_MU + 3 * FCO2_SIG), 0.0, 1.0)

    # 甲醇产量（kmol/h），由合成气、纯度、CO2 供给共同决定
    n_meoh_h = SYN_GAIN * syngas_kmol * purity_factor * co2_factor

    # 发货量：不能超过库存+产量，也不能超过本小时需求
    ship_h = min(S_curr + n_meoh_h, demand[i] * DT_H)

    # 库存更新，并处理上下限
    S_next = S_curr + n_meoh_h - ship_h
    if S_next < S_MEOH_MIN:
        inv_violation = S_MEOH_MIN - S_next
        S_next = S_MEOH_MIN
    elif S_next > S_MEOH_MAX:
        inv_violation = S_next - S_MEOH_MAX
        S_next = S_MEOH_MAX
    else:
        inv_violation = 0.0

    # 电网购电：电解功率 + 辅机 - 可再生
    P_grid = max(0.0, P_act + AUX_POWER - P_RES_s)
    elec_cost_h = price_s * P_grid * DT_H

    # 收入：发货量乘以甲醇售价
    revenue_h = P_MEOH * ship_h

    # 催化剂成本：EHC 与电流密度平方及变化相关
    j = P_act / max(A_ELE, 1.0)
    ehc = BETA_EHC_J2 * (j ** 2) * DT_H + BETA_EHC_DJ * abs(j - prev_j_curr)
    cat_cost_h = CAT_COST_PER_EHC * ehc

    # 总损失（越小越好）
    # 组成：电费 + 催化剂费 + 比例偏离罚 + 库存越界罚 - 收入
    loss_h = (
        elec_cost_h
        + cat_cost_h
        + LAMBDA_RATIO * rv
        + LAMBDA_INV * inv_violation
        - revenue_h
    )

    # 催化剂状态更新：负荷越高、纯度越差，退化越快，再加少量噪声
    x_next = np.clip(
        x_curr
        + 1.5e-5 * (j ** 1.2) * (1.0 + 0.2 * (1.0 - purity_factor))
        + np.random.normal(0.0, 5e-5),
        0.0,
        1.5
    )

    return {
        "loss": loss_h,
        "revenue": revenue_h,
        "elec_cost": elec_cost_h,
        "cat_cost": cat_cost_h,
        "rv": rv,
        "n_meoh": n_meoh_h,
        "ship": ship_h,
        "S_next": S_next,
        "x_next": x_next,
        "j": j,
        "rho_act": rho_act
    }

# 3.5 滚动主循环：每小时做一次风险规避动作选择
for i in range(HOURS):

    # 为当前小时生成 N_SCEN 个随机情景
    scen_list = []
    for _ in range(N_SCEN):
        scen = {
            "price": max(0.0, np.random.normal(price[i], PRICE_SIG)),
            "P_RES": max(0.0, np.random.normal(P_RES[i], 0.05 * (WIND_CAP + SOLAR_CAP))),
            "z": np.clip(np.random.normal(z_co2[i], 0.01), 0.80, 0.99),
            "F": np.clip(np.random.normal(F_co2[i], 200.0), 0.3 * FCO2_MU, 1.7 * FCO2_MU)
        }
        scen_list.append(scen)

    # 穷举离散动作集合，选取风险目标最小的动作
    best_obj = np.inf
    best_a = (0.0, RHO_MIN)

    for pf in P_FACTORS:
        for rho_cand in RHO_SETPOINTS:
            P_cand = pf * P_ELE_MAX

            # 在所有情景下计算损失样本
            losses = []
            for scen in scen_list:
                out = simulate_one_step(i, P_cand, rho_cand, S, x, prev_j, scen)
                losses.append(out["loss"])
            losses = np.array(losses)

            # 风险目标：均值 + CVaR 加权
            obj = np.mean(losses) + LAMBDA_CVAR * cvar_alpha(losses, alpha=ALPHA)

            if obj < best_obj:
                best_obj = obj
                best_a = (P_cand, rho_cand)

    # 将最优动作应用到“真实世界”（用当前小时的真实外生量，不再随机）
    P_act, rho_act = best_a
    real_scen = {"price": price[i], "P_RES": P_RES[i], "z": z_co2[i], "F": F_co2[i]}
    out_real = simulate_one_step(i, P_act, rho_act, S, x, prev_j, real_scen)

    # 记录并更新状态
    P_ele[i] = P_act
    rho[i] = rho_act

    revenue[i] = out_real["revenue"]
    elec_cost[i] = out_real["elec_cost"]
    cat_cost[i] = out_real["cat_cost"]
    ratio_violation[i] = out_real["rv"]

    n_meoh[i] = out_real["n_meoh"]
    ship[i] = out_real["ship"]

    # 利润：收入 - 电费 - 催化剂费 - 比例罚（库存越界罚已体现在 loss 中但此处未显式扣除）
    profit[i] = revenue[i] - elec_cost[i] - cat_cost[i] - LAMBDA_RATIO * ratio_violation[i]

    # 状态更新
    S = out_real["S_next"]
    x = out_real["x_next"]
    prev_j = out_real["j"]

    S_meoh[i] = S
    x_cat[i] = x

# ------------------------------
# 4) 关键指标与输出文件
# ------------------------------
service_rate = np.sum(ship) / (np.sum(demand) + 1e-9)  # 需求满足率
total_profit = np.sum(profit)

# 输出 CSV，方便后处理
df = pd.DataFrame({
    "t": t,
    "price": price,
    "P_wind": P_wind,
    "P_solar": P_solar,
    "P_RES": P_RES,
    "P_ele": P_ele,
    "rho": rho,
    "demand": demand,
    "ship": ship,
    "n_meoh": n_meoh,
    "S_meoh": S_meoh,
    "x_cat": x_cat,
    "z_co2": z_co2,
    "F_co2": F_co2,
    "revenue": revenue,
    "elec_cost": elec_cost,
    "cat_cost": cat_cost,
    "ratio_violation": ratio_violation,
    "profit": profit
})
csv_path = os.path.join(OUTDIR, "risk_sim_90d.csv")
df.to_csv(csv_path, index=False)

# ------------------------------
# 5) 画图（每张图一个指标）
# ------------------------------

plt.figure()
plt.plot(df["t"], df["price"])
plt.xlabel("Hour")
plt.ylabel("Electricity price (USD/kWh)")
plt.title("Electricity Price, 90 Days")
plt.savefig(os.path.join(OUTDIR, "price_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["P_RES"])
plt.xlabel("Hour")
plt.ylabel("RES power (kW)")
plt.title("Total RES Power, 90 Days")
plt.savefig(os.path.join(OUTDIR, "res_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["P_ele"])
plt.xlabel("Hour")
plt.ylabel("Electrolyser power (kW)")
plt.title("Electrolyser Power (Risk-aware), 90 Days")
plt.savefig(os.path.join(OUTDIR, "pele_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["rho"])
plt.xlabel("Hour")
plt.ylabel("H2/CO setpoint")
plt.title("H2/CO Ratio Setpoint, 90 Days")
plt.savefig(os.path.join(OUTDIR, "rho_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["S_meoh"])
plt.xlabel("Hour")
plt.ylabel("Inventory S_meoh (kmol)")
plt.title("MeOH Inventory, 90 Days")
plt.savefig(os.path.join(OUTDIR, "inventory_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["x_cat"])
plt.xlabel("Hour")
plt.ylabel("Catalyst state x_cat (-)")
plt.title("Catalyst Degradation, 90 Days")
plt.savefig(os.path.join(OUTDIR, "xcat_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["n_meoh"])
plt.xlabel("Hour")
plt.ylabel("MeOH production (kmol/h)")
plt.title("MeOH Production, 90 Days")
plt.savefig(os.path.join(OUTDIR, "production_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["ship"])
plt.xlabel("Hour")
plt.ylabel("Shipments (kmol/h)")
plt.title("Shipments, 90 Days")
plt.savefig(os.path.join(OUTDIR, "ship_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["elec_cost"])
plt.xlabel("Hour")
plt.ylabel("Electricity cost (USD/h)")
plt.title("Electricity Cost, 90 Days")
plt.savefig(os.path.join(OUTDIR, "elec_cost_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["cat_cost"])
plt.xlabel("Hour")
plt.ylabel("Catalyst cost (USD/h)")
plt.title("Catalyst Cost, 90 Days")
plt.savefig(os.path.join(OUTDIR, "cat_cost_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["profit"])
plt.xlabel("Hour")
plt.ylabel("Profit (USD/h)")
plt.title("Profit (Risk-aware, with ratio penalty), 90 Days")
plt.savefig(os.path.join(OUTDIR, "profit_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["ratio_violation"])
plt.xlabel("Hour")
plt.ylabel("Abs ratio violation")
plt.title("H2/CO Ratio Violation, 90 Days")
plt.savefig(os.path.join(OUTDIR, "ratio_90d.png"), dpi=200, bbox_inches="tight")
plt.show()

# ------------------------------
# 6) 写出摘要文本
# ------------------------------
summary_path = os.path.join(OUTDIR, "summary.txt")
with open(summary_path, "w") as f:
    f.write("FAST risk-aware rolling optimiser\n")
    f.write(f"N_SCEN={N_SCEN}, ALPHA={ALPHA}, LAMBDA_CVAR={LAMBDA_CVAR}\n")
    f.write(f"Total profit (USD): {np.sum(profit):.2f}\n")
    f.write(f"Total revenue (USD): {np.sum(revenue):.2f}\n")
    f.write(f"Total electricity cost (USD): {np.sum(elec_cost):.2f}\n")
    f.write(f"Total catalyst cost (USD): {np.sum(cat_cost):.2f}\n")
    f.write(f"Service rate (-): {service_rate:.4f}\n")
    f.write(f"Inventory final (kmol): {S_meoh[-1]:.2f}\n")
    f.write(f"Catalyst x_cat final: {x_cat[-1]:.4f}\n")

print({
    "CSV": csv_path,
    "Summary": summary_path,
    "Figures_dir": OUTDIR
})

import numpy as np                     # Import NumPy for numerical operations
import pandas as pd                   # Import Pandas for tabular data handling
import matplotlib.pyplot as plt        # Import Matplotlib for plotting
import os                              # Import OS for directory operations
import random                          # Import random for stochastic processes

# ---------------------------------------------------------------------------
# 0) Helper function for CVaR calculation
# ---------------------------------------------------------------------------
def cvar_alpha(loss_samples, alpha=0.9):
    """Compute the empirical Conditional Value at Risk (CVaR).

    Given an array of loss values, sort them ascending and take the average
    over the worst (1 - alpha) portion of the distribution. A higher loss
    represents worse performance (lower profit).  

    Parameters
    ----------
    loss_samples : array_like
        A list or NumPy array of sampled losses for a candidate action.  
    alpha : float, optional
        The CVaR confidence level (default 0.90). Must be between 0 and 1.  

    Returns
    -------
    float
        The average loss of the worst (1 - alpha) fraction of samples.
    """
    # Convert the input to a NumPy array for easy manipulation
    ls = np.sort(np.asarray(loss_samples))
    # Determine the index corresponding to the alpha quantile
    k = int(np.ceil(alpha * len(ls))) - 1
    # Clamp the index to valid array bounds
    k = max(0, min(k, len(ls) - 1))
    # Extract the tail of the distribution from index k to the end
    tail = ls[k:]
    # Return the mean of the tail; if empty (shouldn't happen) return the value at k
    return float(np.mean(tail)) if len(tail) > 0 else float(ls[k])

# ---------------------------------------------------------------------------
# 1) Global constants and parameters
# ---------------------------------------------------------------------------
# Simulation horizon: 8760 hours corresponds to one full year at hourly resolution
HOURS = 24 * 365
# Time step length in hours (1 hour per step)
DT_H = 1.0

# Equipment and process limits (simplified and in consistent units)
P_ELE_MAX = 20000.0             # Maximum electrolyser power (kW)
P_ELE_MIN = 0.0                 # Minimum electrolyser power (kW)
A_ELE = 4000.0                  # Equivalent electrode area (m²) for current density
AUX_POWER = 1500.0              # Auxiliary power consumption (kW) constant load

# Acceptable H₂/CO syngas ratio range for methanol synthesis
RHO_MIN = 1.8
RHO_MAX = 2.6

# Methanol inventory constraints (kmol)
S_MEOH_MIN = 0.0
S_MEOH_MAX = 2.0e5
START_S = 0.5 * S_MEOH_MAX       # Start with half full inventory

# Electrolyser efficiency and stoichiometric coefficients
ETA_F0 = 0.85                    # Base Faradaic efficiency at zero catalyst degradation
K_H2 = 0.018                    # H₂ production coefficient (kmol per kWh)
K_CO = 0.012                    # CO production coefficient (kmol per kWh)
SYN_GAIN = 0.90                 # Overall conversion of syngas to methanol

# Catalyst degradation and Equivalent Health Consumption (EHC) cost parameters
CAT_COST_PER_EHC = 80.0         # Cost per unit EHC (USD per EHC unit)
BETA_EHC_J2 = 1e-6              # Quadratic weight on current density for EHC
BETA_EHC_DJ = 5e-3              # Weight on current density change for EHC

# Economic parameters
P_MEOH = 260.0                  # Methanol selling price (USD per kmol)
LAMBDA_RATIO = 2e4              # Penalty weight for H₂/CO ratio violation
LAMBDA_INV = 5.0                # Penalty weight for inventory limit violation

# CO₂ flow and demand baseline values (for synthetic data)
FCO2_MU = 8000.0                # Mean CO₂ flow rate (kmol/h)
FCO2_SIG = 800.0                # Standard deviation of CO₂ flow rate
DEMAND_MU = 420.0               # Mean methanol demand (kmol/h)
DEMAND_SIG = 60.0               # Standard deviation of demand

# Wind and solar capacity settings
WIND_CAP = 12000.0              # Wind power capacity (kW)
SOLAR_CAP = 10000.0             # Solar PV capacity (kW)

# Electricity price generation parameters
PRICE_BASE = 0.08               # Long term average price (USD/kWh)
PRICE_SIG = 0.02                # Price noise standard deviation (USD/kWh)
PRICE_PHI = 0.94                # Price AR(1) persistence coefficient

# Random seed for reproducibility
np.random.seed(2025)
random.seed(2025)

# Output directory for results and plots
OUTDIR = os.path.join(os.getcwd(), "risk_output_year")
# Ensure the output directory exists
os.makedirs(OUTDIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 2) Generate synthetic external data
# ---------------------------------------------------------------------------
# Create an array of hour indices (0 to HOURS-1) for one year
t = np.arange(HOURS)
# Compute daily and seasonal angles for periodic patterns
daily_phase = 2 * np.pi * (t % 24) / 24.0
season_phase = 2 * np.pi * (t / HOURS)

"""
Wind power generation:  
We model the wind capacity factor as a sum of a seasonal sinusoidal component,
a third harmonic seasonal component, and random Gaussian noise. The result is
clipped between 0 and 1. We then multiply by the wind capacity to obtain
wind power in kW at each hour.
"""
wind_cf = np.clip(
    0.45 + 0.12 * np.sin(season_phase + 0.3) + 0.08 * np.sin(3 * season_phase)
    + 0.10 * np.random.randn(HOURS), 0, 1)
P_wind = WIND_CAP * wind_cf

"""
Solar power generation:  
Solar output depends on the time of day and season. We model a diurnal profile
using a sine function clipped at zero and modulate it with a seasonal factor.
Random noise is added and the result is clipped to [0,1].
"""
solar_day_profile = np.maximum(0.0, np.sin(daily_phase))
solar_season_factor = 0.75 + 0.15 * np.sin(season_phase - 0.8)
solar_cf = np.clip(
    solar_season_factor * solar_day_profile + 0.03 * np.random.randn(HOURS), 0, 1)
P_solar = SOLAR_CAP * solar_cf

"""
Total renewable power is simply the sum of wind and solar contributions.
"""
P_RES = P_wind + P_solar

"""
Electricity price model:  
We generate a price series with mean reverting AR(1) dynamics. The price is
perturbed by random noise at each time step and inversely affected by
renewable availability to reflect the typical market behaviour that higher
renewable output suppresses prices. The result is non‑negative.
"""
price = np.zeros(HOURS)
price[0] = PRICE_BASE
for i in range(1, HOURS):
    # Relationship between renewable generation and price: high renewables lower price
    res_factor = 0.015 * (P_RES[i] / (WIND_CAP + SOLAR_CAP) - 0.5)
    # Gaussian noise term
    noise = np.random.randn() * PRICE_SIG
    # AR(1) update with mean reversion and renewable influence
    price[i] = max(0.0, PRICE_BASE + PRICE_PHI * (price[i-1] - PRICE_BASE) + noise - res_factor)

"""
Demand generation:  
Methanol demand is modelled as a weekly sinusoid plus random noise.
"""
weekly_phase = 2 * np.pi * (t % (24 * 7)) / (24.0 * 7.0)
demand = np.clip(DEMAND_MU + 30.0 * np.sin(weekly_phase + 0.2) + DEMAND_SIG * np.random.randn(HOURS), 0.0, None)

"""
CO₂ purity model:  
CO₂ purity takes on two discrete levels and evolves according to a two‑state
Markov chain. We predefine the states and transition matrix and simulate the
index sequence, then map it to purity values.
"""
z_states = (0.96, 0.86)  # High and low purity states
P_trans = np.array([[0.985, 0.015], [0.08, 0.92]])  # Transition probabilities
z_index = np.zeros(HOURS, dtype=int)  # Array to hold state indices
for i in range(1, HOURS):
    # Draw a random number to decide the next state based on the current state's row
    z_index[i] = 0 if random.random() < P_trans[z_index[i-1], 0] else 1
z_co2 = np.array([z_states[k] for k in z_index])

"""
CO₂ flow rate:  
Flow is generated from a truncated normal distribution to ensure positive
values and avoid unrealistic extremes.
"""
F_co2 = np.clip(np.random.normal(FCO2_MU, FCO2_SIG, HOURS), 0.3 * FCO2_MU, 1.7 * FCO2_MU)

# ---------------------------------------------------------------------------
# 3) Define the risk‑aware rolling horizon optimization components
# ---------------------------------------------------------------------------
# Candidate control levels for electrolyser power (as fractions of maximum)
P_FACTORS = np.array([0.2, 0.5, 0.8])
# Candidate H₂/CO ratio setpoints for the synthesis loop
RHO_SETPOINTS = np.array([2.0, 2.4])
# Number of stochastic scenarios to sample for evaluating each candidate
N_SCENARIOS = 6
# CVaR confidence level and weight for the objective
CVAR_ALPHA = 0.9
LAMBDA_CVAR = 0.9

"""
Simulation state variables and result storage:  
We preallocate arrays for the chosen control actions and resulting variables
over the entire horizon for performance and ease of analysis.
"""
P_ele_out = np.zeros(HOURS)        # Recorded electrolyser power setpoints
rho_out = np.zeros(HOURS)          # Recorded H₂/CO setpoints
ship_out = np.zeros(HOURS)         # Recorded shipping rate (kmol/h)
n_meoh_out = np.zeros(HOURS)       # Recorded methanol production (kmol/h)
inventory_out = np.zeros(HOURS)    # Recorded methanol inventory level (kmol)
x_cat_out = np.zeros(HOURS)        # Recorded catalyst degradation state
revenue_out = np.zeros(HOURS)      # Recorded revenue each hour (USD)
elec_cost_out = np.zeros(HOURS)    # Recorded electricity cost each hour (USD)
cat_cost_out = np.zeros(HOURS)     # Recorded catalyst cost each hour (USD)
ratio_violation_out = np.zeros(HOURS)  # Recorded H₂/CO ratio violation magnitude
profit_out = np.zeros(HOURS)       # Recorded profit each hour (USD)

"""
Initialize the inventory and catalyst degradation states.  
S is the methanol inventory (kmol) and x is a dimensionless catalyst state,
starting at zero and increasing as the catalyst degrades. prev_j is the
previous step's current density for EHC calculations.
"""
S_curr = START_S
x_curr = 0.0
prev_j = 0.0

def simulate_step(hour_idx, P_set, rho_set, S_in, x_in, prev_j_in, scenario):
    """Simulate one hour of operation for a given control action and scenario.

    Parameters
    ----------
    hour_idx : int
        The index of the current hour in the simulation (0..HOURS-1).  
    P_set : float
        Candidate electrolyser power setpoint (kW).  
    rho_set : float
        Candidate H₂/CO ratio setpoint (dimensionless).  
    S_in : float
        Current methanol inventory level (kmol).  
    x_in : float
        Current catalyst degradation state (dimensionless).  
    prev_j_in : float
        Current density from the previous hour (kW per m²).  
    scenario : dict
        A dictionary containing sampled scenario values for price, renewable
        power, CO₂ purity, and CO₂ flow.  

    Returns
    -------
    dict
        A dictionary with the resulting loss, revenue, costs, ratio violation,
        production, shipping, next inventory, next degradation state, and current density.
    """
    # Extract scenario values from the dictionary
    price_s = scenario["price"]    # Sampled electricity price (USD/kWh)
    P_RES_s = scenario["P_RES"]    # Sampled renewable power (kW)
    z_s = scenario["z"]            # Sampled CO₂ purity (dimensionless)
    F_s = scenario["F"]            # Sampled CO₂ flow (kmol/h)

    # Enforce control bounds by clamping the setpoints
    P_act = float(np.clip(P_set, P_ELE_MIN, P_ELE_MAX))
    rho_act = float(np.clip(rho_set, RHO_MIN, RHO_MAX))

    # Compute Faradaic efficiency as a linear function of catalyst degradation
    etaF = max(0.0, ETA_F0 - 0.25 * x_in)
    # Hydrogen and carbon monoxide production rates (kmol/h)
    n_H2 = K_H2 * P_act * DT_H
    n_CO = K_CO * etaF * P_act * DT_H

    # Compute the actual H₂/CO ratio and its deviation from the allowed band
    if n_CO > 1e-9:
        actual_ratio = n_H2 / n_CO
    else:
        actual_ratio = RHO_MAX + 10.0  # Extreme value if no CO is produced
    # Calculate the ratio violation magnitude
    if actual_ratio < RHO_MIN:
        rv = RHO_MIN - actual_ratio
    elif actual_ratio > RHO_MAX:
        rv = actual_ratio - RHO_MAX
    else:
        rv = 0.0

    # Project onto the feasible region: reduce effective syngas if violation is large
    # The factor reduces effective syngas by increasing penalty at high violations
    feas_factor = 1.0 / (1.0 + 5.0 * abs(rv))
    # Total syngas moles (H₂ + CO) scaled by feasibility factor
    syngas_kmol = feas_factor * (n_H2 + n_CO)

    # CO₂ purity factor mapping 0.75→0 to 1.0→1 linearly
    purity_factor = max(0.0, (z_s - 0.75) / 0.25)
    # CO₂ flow factor based on supply relative to baseline
    co2_factor = np.clip(F_s / (FCO2_MU + 3 * FCO2_SIG), 0.0, 1.0)

    # Methanol production (kmol/h) via simplified conversion
    n_meoh_h = SYN_GAIN * syngas_kmol * purity_factor * co2_factor

    # Determine shipped quantity limited by inventory plus production and demand
    ship_h = min(S_in + n_meoh_h, demand[hour_idx] * DT_H)
    # Update inventory based on production and shipment
    S_next = S_in + n_meoh_h - ship_h
    inv_violation = 0.0
    # Enforce inventory bounds with penalty; adjust inventory if necessary
    if S_next < S_MEOH_MIN:
        inv_violation = S_MEOH_MIN - S_next
        S_next = S_MEOH_MIN
    if S_next > S_MEOH_MAX:
        inv_violation = S_next - S_MEOH_MAX
        S_next = S_MEOH_MAX

    # Calculate grid power consumption (kW). Renewable energy offsets part of the load.
    P_grid = max(0.0, P_act + AUX_POWER - P_RES_s)
    # Electricity cost (USD)
    elec_cost_h = price_s * P_grid * DT_H
    # Revenue from methanol sales (USD)
    revenue_h = P_MEOH * ship_h

    # Compute current density and equivalent health consumption (EHC) cost
    j = P_act / max(A_ELE, 1.0)
    # EHC cost is weighted by the square of current density and its change from previous step
    ehc = BETA_EHC_J2 * (j ** 2) * DT_H + BETA_EHC_DJ * abs(j - prev_j_in)
    cat_cost_h = CAT_COST_PER_EHC * ehc

    # Define the loss as costs minus revenue plus penalty terms (higher is worse)
    loss_h = elec_cost_h + cat_cost_h + LAMBDA_RATIO * abs(rv) + LAMBDA_INV * inv_violation - revenue_h

    # Update catalyst degradation state; increase with current density and lower purity
    x_next = np.clip(
        x_in + 1.5e-5 * (j ** 1.2) * (1.0 + 0.2 * (1.0 - purity_factor)) + np.random.normal(0.0, 5e-5),
        0.0, 1.5)

    # Return all computed results in a dictionary
    return {
        "loss": loss_h,
        "revenue": revenue_h,
        "elec_cost": elec_cost_h,
        "cat_cost": cat_cost_h,
        "rv": abs(rv),
        "n_meoh": n_meoh_h,
        "ship": ship_h,
        "S_next": S_next,
        "x_next": x_next,
        "j": j,
    }

"""
Main simulation loop:  
For each hour, we generate a set of sampled scenarios around the current
observed environment variables and evaluate all candidate control actions
under these scenarios. The objective is the expected loss plus a weighted
CVaR. We select the control action with the lowest objective value and apply
it to the real environment (without sampling noise). The resulting state
variables and costs are recorded.
"""
for i in range(HOURS):
    # Construct N_SCENARIOS sampled scenarios based on current observed data
    scenarios = []
    for _ in range(N_SCENARIOS):
        scenarios.append({
            # Sample the price around the current observed price with small noise
            "price": max(0.0, np.random.normal(price[i], PRICE_SIG)),
            # Sample the renewable power around the current total with 5% noise
            "P_RES": max(0.0, np.random.normal(P_RES[i], 0.05 * (WIND_CAP + SOLAR_CAP))),
            # Sample the CO₂ purity around the current value with slight deviation
            "z": np.clip(np.random.normal(z_co2[i], 0.01), 0.80, 0.99),
            # Sample the CO₂ flow around the current value with limited spread
            "F": np.clip(np.random.normal(F_co2[i], 200.0), 0.3 * FCO2_MU, 1.7 * FCO2_MU),
        })

    # Initialize best objective value and action
    best_obj = float('inf')
    best_action = (0.0, RHO_MIN)

    # Enumerate over candidate actions (power factor and ratio setpoint)
    for pf in P_FACTORS:
        for rh in RHO_SETPOINTS:
            # Calculate the candidate power in kW
            P_candidate = pf * P_ELE_MAX
            # Evaluate the candidate on all sampled scenarios
            losses = []
            for scen in scenarios:
                result = simulate_step(i, P_candidate, rh, S_curr, x_curr, prev_j, scen)
                losses.append(result["loss"])
            # Compute expected loss and CVaR for this candidate
            exp_loss = float(np.mean(losses))
            cvar_loss = cvar_alpha(losses, alpha=CVAR_ALPHA)
            objective = exp_loss + LAMBDA_CVAR * cvar_loss
            # Update the best candidate if this objective is lower
            if objective < best_obj:
                best_obj = objective
                best_action = (P_candidate, rh)

    # Apply the best action to the real (unsampled) environment
    result_real = simulate_step(
        i,
        best_action[0],
        best_action[1],
        S_curr,
        x_curr,
        prev_j,
        {
            "price": price[i],
            "P_RES": P_RES[i],
            "z": z_co2[i],
            "F": F_co2[i],
        }
    )

    # Record outputs for analysis
    P_ele_out[i] = best_action[0]
    rho_out[i] = best_action[1]
    ship_out[i] = result_real["ship"]
    n_meoh_out[i] = result_real["n_meoh"]
    inventory_out[i] = result_real["S_next"]
    x_cat_out[i] = result_real["x_next"]
    revenue_out[i] = result_real["revenue"]
    elec_cost_out[i] = result_real["elec_cost"]
    cat_cost_out[i] = result_real["cat_cost"]
    ratio_violation_out[i] = result_real["rv"]
    # Profit defined as revenue minus costs and ratio penalty (inventory penalties captured via cost)
    profit_out[i] = result_real["revenue"] - result_real["elec_cost"] - result_real["cat_cost"] - LAMBDA_RATIO * result_real["rv"]

    # Update state variables for next iteration
    S_curr = result_real["S_next"]
    x_curr = result_real["x_next"]
    prev_j = result_real["j"]

    # Optionally print progress every 1000 hours to monitor simulation runtime
    if (i + 1) % 1000 == 0:
        print(f"Completed {i + 1} / {HOURS} hours...")

# ---------------------------------------------------------------------------
# 4) Save results to CSV and generate plots
# ---------------------------------------------------------------------------
# Create a DataFrame for convenient storage and further analysis
df = pd.DataFrame({
    "hour": t,
    "price": price,
    "P_RES": P_RES,
    "P_ele": P_ele_out,
    "rho": rho_out,
    "demand": demand,
    "ship": ship_out,
    "n_meoh": n_meoh_out,
    "inventory": inventory_out,
    "x_cat": x_cat_out,
    "z_co2": z_co2,
    "F_co2": F_co2,
    "revenue": revenue_out,
    "elec_cost": elec_cost_out,
    "cat_cost": cat_cost_out,
    "ratio_violation": ratio_violation_out,
    "profit": profit_out,
})

# Define the path to save the CSV file
csv_path = os.path.join(OUTDIR, "risk_sim_year.csv")
# Save the DataFrame to CSV
df.to_csv(csv_path, index=False)

"""
Plotting helper function: generates a plot, labels axes and title, saves to file.
"""
def save_plot(x_data, y_data, xlabel, ylabel, title, filename):
    """Create and save a single plot to a PNG file.

    Parameters
    ----------
    x_data : array_like
        X‑axis data points (e.g. hour indices).  
    y_data : array_like
        Y‑axis data points (e.g. price series).  
    xlabel : str
        Label for the x‑axis.  
    ylabel : str
        Label for the y‑axis.  
    title : str
        Title of the plot.  
    filename : str
        File name for saving the plot (PNG) inside OUTDIR.
    """
    plt.figure()
    plt.plot(x_data, y_data)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, filename), dpi=180)
    plt.close()

# Generate and save the key plots
save_plot(df["hour"], df["price"], "Hour", "USD/kWh", "Electricity Price — 1 Year", "price_year.png")
save_plot(df["hour"], df["P_RES"], "Hour", "kW", "Total RES Power — 1 Year", "res_year.png")
save_plot(df["hour"], df["P_ele"], "Hour", "kW", "Electrolyser Power (Risk-aware) — 1 Year", "pele_year.png")
save_plot(df["hour"], df["inventory"], "Hour", "kmol", "MeOH Inventory — 1 Year", "inventory_year.png")
save_plot(df["hour"], df["profit"], "Hour", "USD/h", "Profit (risk-aware) — 1 Year", "profit_year.png")
save_plot(df["hour"], df["ratio_violation"], "Hour", "|H2/CO violation|", "Syngas Ratio Violation — 1 Year", "ratio_violation_year.png")

# Write a summary file with aggregated metrics
with open(os.path.join(OUTDIR, "summary.txt"), "w") as f:
    f.write("Risk-aware rolling optimizer simulation (1 year)\n")
    f.write(f"Total profit (USD): {np.sum(profit_out):.2f}\n")
    f.write(f"Total revenue (USD): {np.sum(revenue_out):.2f}\n")
    f.write(f"Total electricity cost (USD): {np.sum(elec_cost_out):.2f}\n")
    f.write(f"Total catalyst cost (USD): {np.sum(cat_cost_out):.2f}\n")
    f.write(f"Service rate (fraction of demand satisfied): {(np.sum(ship_out) / (np.sum(demand) + 1e-9)):.4f}\n")
    f.write(f"Final inventory (kmol): {inventory_out[-1]:.2f}\n")
    f.write(f"Final catalyst state: {x_cat_out[-1]:.4f}\n")

print(f"Simulation complete. Results saved to {OUTDIR}")