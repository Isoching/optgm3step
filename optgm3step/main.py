import numpy as np
import matplotlib.pyplot as plt

np.random.seed(7)

# ===================== 1) 非凸可行域（多重约束，制造复杂形状） =====================
# 决策变量：eta(电解效率)、ren(可再生占比)、rco(合成气CO摩尔分率)，均在[0,1]
def feasible(eta, ren, rco):
    """非凸可行域：
       (i) 线性资源上限：eta + 0.6*ren + 0.5*rco <= 1.40
       (ii) 圆洞（排除区）：(ren-0.55)^2 + (rco-0.45)^2 >= (0.09)^2
       (iii) 波纹下边界：rco >= 0.15 + 0.10 * sin(6π*eta)
    """
    lin = (eta + 0.6*ren + 0.5*rco) <= 1.40 + 1e-12
    hole = (ren-0.55)**2 + (rco-0.45)**2 >= 0.09**2 - 1e-12
    ripple = rco >= 0.15 + 0.10*np.sin(6*np.pi*eta) - 1e-12
    box = (0 <= eta <= 1) and (0 <= ren <= 1) and (0 <= rco <= 1)
    return lin and hole and ripple and box

# ===================== 2) 强非线性目标函数（多峰、多项耦合） =====================
def energy_MWh_per_t(eta, ren, rco):
    """
    能耗E（越小越好）：
    - 凸项：~ 1/(a+b*eta)，eta越高能耗越低
    - 配比惩罚：(rco-0.33)^2
    - 周期耦合：sin/cos 交叉项产生多个局部极小
    """
    base = 6.0/(0.45 + 0.45*eta) + 1.5*(rco - 0.33)**2
    waves = 0.6*np.sin(5*np.pi*eta)*np.sin(3*np.pi*rco) + 0.4*np.cos(4*np.pi*ren)
    # 可再生对系统辅助能耗的缓解（非线性）
    ren_gain = -0.5*np.sqrt(np.clip(ren, 0, 1))
    return base + waves + ren_gain + 2.0

def elec_price_USD_per_MWh(ren):
    # 非线性电价：ren↑电价下降，但含低幅正弦扰动
    return 25 + 55*(1 - ren)**1.3 + 6*np.sin(2*np.pi*ren)

def capex_penalty(eta, ren):
    # CAPEX摊销：eta、ren提高一般有利，但叠加周期项生成多簇最优
    smooth = 140*(0.95 - 0.30*eta)*(0.97 - 0.18*ren)
    ripple = 15*np.cos(4*np.pi*eta)*np.cos(2*np.pi*ren)
    return smooth + ripple

def cost_USD_per_t(eta, ren, rco):
    E = energy_MWh_per_t(eta, ren, rco)
    elec = elec_price_USD_per_MWh(ren)*E
    opex = 35.0
    blend = 40.0*(rco - 0.33)**2
    return elec + capex_penalty(eta, ren) + opex + blend

def grid_intensity_g_per_kWh(ren):
    # 碳强度：随ren升高快速下降，叠加周期尾部
    return 25 + 520*(1 - ren)**1.2 + 40*np.sin(2*np.pi*(1 - ren))

def ghg_kg_per_t(eta, ren, rco):
    E = energy_MWh_per_t(eta, ren, rco)
    I = grid_intensity_g_per_kWh(ren)  # g/kWh
    # 工艺项：引入多峰项（sin^2），让碳足迹也出现多局部极小
    process = 20*(np.sin(3*np.pi*rco)**2) + 12*(np.sin(2*np.pi*eta)**2)
    return E*1000*(I/1000.0) + process

# ===================== 3) 采样可行空间 =====================
N = 16000
cand = np.random.rand(N, 3)  # eta, ren, rco ~ U(0,1)
mask = np.array([feasible(e, r, c) for e, r, c in cand])
X = cand[mask]
eta, ren, rco = X[:,0], X[:,1], X[:,2]

E = energy_MWh_per_t(eta, ren, rco)
C = cost_USD_per_t(eta, ren, rco)
G = ghg_kg_per_t(eta, ren, rco)

print(f"Feasible samples: {len(E)} / {N}")

# ===================== 4) 帕累托筛选（最小化三目标） =====================
EPS = 1e-12
def pareto_min(E, C, G):
    data = np.vstack([E, C, G]).T
    Np = data.shape[0]
    is_nd = np.ones(Np, dtype=bool)
    for i in range(Np):
        if not is_nd[i]:
            continue
        le = (E <= E[i]+EPS) & (C <= C[i]+EPS) & (G <= G[i]+EPS)
        sl = (E <  E[i]-EPS) | (C <  C[i]-EPS) | (G <  G[i]-EPS)
        if np.any(le & sl):
            is_nd[i] = False
    return is_nd

mask_p = pareto_min(E, C, G)
E_p, C_p, G_p = E[mask_p], C[mask_p], G[mask_p]
eta_p, ren_p, rco_p = eta[mask_p], ren[mask_p], rco[mask_p]
print(f"Pareto points: {len(E_p)}")

# ===================== 5) 帕累托前沿上的“纳什”折中点（Nash product） =====================
mins = np.array([E_p.min(), C_p.min(), G_p.min()])
maxs = np.array([E_p.max(), C_p.max(), G_p.max()])
rng  = np.clip(maxs - mins, 1e-12, None)
U = np.column_stack([(maxs[0]-E_p)/rng[0], (maxs[1]-C_p)/rng[1], (maxs[2]-G_p)/rng[2]])
logNSW = np.log(np.clip(U, 1e-12, None)).sum(axis=1)
idxN = np.argmax(logNSW)

# 纳什点
EN, CN, GN = E_p[idxN], C_p[idxN], G_p[idxN]
etaN, renN, rcoN = eta_p[idxN], ren_p[idxN], rco_p[idxN]

# ===================== 6) 随机设一个 basecase，并讲述与帕累托/纳什的关系 =====================
# 在可行域内随机取一点作为basecase
for _ in range(100000):
    e, r, c = np.random.rand(3)
    if feasible(e, r, c):
        eta_b, ren_b, rco_b = e, r, c
        break

Eb, Cb, Gb = energy_MWh_per_t(eta_b, ren_b, rco_b), \
             cost_USD_per_t(eta_b, ren_b, rco_b), \
             ghg_kg_per_t(eta_b, ren_b, rco_b)

# basecase是否被帕累托集支配？
dominated = np.any((E_p <= Eb+EPS) & (C_p <= Cb+EPS) & (G_p <= Gb+EPS) &
                   ((E_p < Eb-EPS) | (C_p < Cb-EPS) | (G_p < Gb-EPS)))

# 在归一化目标空间中寻找“最近”的帕累托点（作为最小改动的有效替代）
b_norm = np.array([(Eb - mins[0])/rng[0], (Cb - mins[1])/rng[1], (Gb - mins[2])/rng[2]])
P_norm = np.column_stack([(E_p - mins[0])/rng[0], (C_p - mins[1])/rng[1], (G_p - mins[2])/rng[2]])
idxNear = np.argmin(np.linalg.norm(P_norm - b_norm, axis=1))

ENe, CNe, GNe = E_p[idxNear], C_p[idxNear], G_p[idxNear]
etaNe, renNe, rcoNe = eta_p[idxNear], ren_p[idxNear], rco_p[idxNear]

def imp(base, new): return (base - new)/(base+1e-12)*100
imp_N   = (imp(Eb, EN),  imp(Cb, CN),  imp(Gb, GN))
imp_ne  = (imp(Eb, ENe), imp(Cb, CNe), imp(Gb, GNe))

print("\n=== Storyline for reporting ===")
print(f"Basecase vars : eta={eta_b:.3f}, ren={ren_b:.3f}, rco={rco_b:.3f}")
print(f"Basecase objs : E={Eb:.2f} MWh/t, C={Cb:.1f} $/t, G={Gb:.0f} kgCO2e/t")
print(f"Dominated by Pareto set? -> {dominated}")
print(f"Nash point    : E={EN:.2f}, C={CN:.1f}, G={GN:.0f} | vars: eta={etaN:.3f}, ren={renN:.3f}, rco={rcoN:.3f}")
print(f"Nearest Pareto: E={ENe:.2f}, C={CNe:.1f}, G={GNe:.0f} | vars: eta={etaNe:.3f}, ren={renNe:.3f}, rco={rcoNe:.3f}")
print(f"Improvements vs. basecase (Nash)  : ΔE={imp_N[0]:.1f}%, ΔC={imp_N[1]:.1f}%, ΔG={imp_N[2]:.1f}%")
print(f"Improvements vs. basecase (Nearest): ΔE={imp_ne[0]:.1f}%, ΔC={imp_ne[1]:.1f}%, ΔG={imp_ne[2]:.1f}%")

# ===================== 7) 可视化：3D 目标空间（多簇帕累托 + 纳什 + basecase） =====================
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
fig = plt.figure(figsize=(7.6,6.2))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(E, C, G, c='lightgray', s=5, alpha=0.15, label='Feasible samples')
ax.scatter(E_p, C_p, G_p, c='#5B8FF9', s=12, alpha=0.75, label='Pareto front (multi-cluster)')
ax.scatter([EN], [CN], [GN], c='#F4664A', s=80, label='Nash on Pareto')
ax.scatter([ENe],[CNe],[GNe], c='#36CFC9', s=80, label='Nearest Pareto to basecase')
ax.scatter([Eb], [Cb], [Gb], c='#8B1A1A', s=90, marker='^', label='Basecase')

ax.set_xlabel('Energy [MWh/t-MeOH]')
ax.set_ylabel('Cost   [$/t-MeOH]')
ax.set_zlabel('GHG    [kg CO2e/t-MeOH]')
ax.view_init(elev=22, azim=36)
ax.legend(loc='best')
plt.tight_layout()
plt.show()
