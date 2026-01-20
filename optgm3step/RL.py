# -*- coding: utf-8 -*-
"""
Risk-aware rolling decision (stochastic CVaR-regularized) — FAST version
Simulates ~90 days (2160 hours) to ensure runtime within limits.

- Generates hourly wind/solar/price/demand/CO2 series.
- Uses a rolling one-step stochastic optimizer with CVaR on a small discrete action set.
- Applies stricter feasibility projection for H2/CO ratio.
- Outputs plots and CSV.

This balances fidelity and speed for a runnable demo.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import os
import random

# ------------------------------
# 0) Helper: CVaR computation
# ------------------------------
def cvar_alpha(loss_samples, alpha=0.9):
    ls = np.sort(loss_samples)                                  # sort losses
    k = int(np.ceil(alpha * len(ls))) - 1                       # VaR index
    k = max(0, min(k, len(ls)-1))                               # clamp
    tail = ls[k:]                                               # tail losses
    return np.mean(tail) if len(tail) > 0 else ls[k]            # CVaR

# ------------------------------
# 1) Global configuration
# ------------------------------

HOURS = 24 * 90                         # 2160 hours (~90 days)
DT_H = 1.0                              # 1 hour per step

# Plant & process parameters
P_ELE_MAX = 20000.0                     # kW
P_ELE_MIN = 0.0                         # kW
A_ELE = 4000.0                          # m^2
AUX_POWER = 1500.0                      # kW
RHO_MIN, RHO_MAX = 1.8, 2.6             # feasible H2/CO
S_MEOH_MIN, S_MEOH_MAX = 0.0, 2.0e5     # kmol
START_S = 0.5 * S_MEOH_MAX              # initial inventory

# eCO2R / electrolysis proxies
ETA_F0 = 0.85
ALPHA_ETA = 0.25
ES0 = 45.0
ALPHA_E = 12.0
K_H2 = 0.018                            # kmol/kWh
K_CO = 0.012                            # kmol/kWh (scaled by etaF)
SYN_GAIN = 0.90

# Catalyst Equivalent Health Consumption (EHC) cost
CAT_COST_PER_EHC = 80.0
BETA_EHC_J2 = 1e-6
BETA_EHC_DJ = 5e-3

# Economics
P_MEOH = 260.0                          # USD per kmol
LAMBDA_RATIO = 2e4                      # penalty on ratio violation
LAMBDA_INV = 5.0                        # mild inventory penalty

# CO2 feed / demand processes
FCO2_MU, FCO2_SIG = 8000.0, 800.0       # kmol/h
DEMAND_MU, DEMAND_SIG = 420.0, 60.0     # kmol/h

# RES capacities (kW)
WIND_CAP = 12000.0
SOLAR_CAP = 10000.0

# Electricity price baseline
PRICE_BASE = 0.08
PRICE_SIG = 0.02
PRICE_PHI = 0.94

# Random seeds
np.random.seed(2025)
random.seed(2025)

# Output directory
#OUTDIR = "/mnt/data/methanol_demo_risk_fast"
#os.makedirs(OUTDIR, exist_ok=True)
OUTDIR = os.path.join(os.getcwd(), "results")  # 当前工作目录下
os.makedirs(OUTDIR, exist_ok=True)
# ------------------------------
# 2) Synthetic exogenous data (90 days)
# ------------------------------
t = np.arange(HOURS)
daily = 2 * np.pi * (t % 24) / 24.0
season = 2 * np.pi * (t / HOURS)        # seasonal over 90 days

# Wind CF
wind_cf = 0.45 + 0.12 * np.sin(season + 0.3) + 0.08 * np.sin(3 * season) + 0.10 * np.random.randn(HOURS)
wind_cf = np.clip(wind_cf, 0.0, 1.0)
P_wind = WIND_CAP * wind_cf

# Solar CF
solar_day = np.maximum(0.0, np.sin(daily))
solar_env = 0.75 + 0.15 * np.sin(season - 0.8)
solar_cf = np.clip(solar_env * solar_day + 0.03 * np.random.randn(HOURS), 0.0, 1.0)
P_solar = SOLAR_CAP * solar_cf

# Total RES
P_RES = P_wind + P_solar

# Price AR(1) influenced by RES
price = np.zeros(HOURS)
price[0] = PRICE_BASE
for i in range(1, HOURS):
    res_factor = 0.015 * (P_RES[i] / (WIND_CAP + SOLAR_CAP) - 0.5)
    noise = np.random.randn() * PRICE_SIG
    price[i] = max(0.0, PRICE_BASE + PRICE_PHI * (price[i-1] - PRICE_BASE) + noise - res_factor)

# Demand with weekly pattern
weekly = 2 * np.pi * (t % (24*7)) / (24.0*7.0)
demand = np.clip(DEMAND_MU + 30.0 * np.sin(weekly + 0.2) + np.random.randn(HOURS) * DEMAND_SIG, 0.0, None)

# CO2 purity two-state Markov
z_states = (0.96, 0.86)
P_trans = np.array([[0.985, 0.015],[0.08, 0.92]])
z_idx = np.zeros(HOURS, dtype=int)
for i in range(1, HOURS):
    z_idx[i] = 0 if random.random() < P_trans[z_idx[i-1],0] else 1
z_co2 = np.array([z_states[k] for k in z_idx])

# CO2 flow
F_co2 = np.clip(np.random.normal(FCO2_MU, FCO2_SIG, HOURS), 0.3*FCO2_MU, 1.7*FCO2_MU)

# ------------------------------
# 3) Risk-aware rolling optimizer (one-step, stochastic)
# ------------------------------

# Discrete action sets (small for speed)
P_FACTORS = np.array([0.2, 0.5, 0.8])          # 3 choices
RHO_SETPOINTS = np.array([2.0, 2.4])           # 2 choices

# Risk parameters
N_SCEN = 12                                     # scenarios per hour
ALPHA = 0.9                                     # CVaR level
LAMBDA_CVAR = 0.9                               # CVaR weight

# Containers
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

# Initial states
S = START_S
x = 0.0
prev_j = 0.0

def simulate_one_step(i, P_set, rho_set, S_curr, x_curr, prev_j_curr, scen):
    """One-step plant simulation under given action and scenario."""
    # Scenario values
    price_s = scen["price"]
    P_RES_s = scen["P_RES"]
    z_s = scen["z"]
    F_s = scen["F"]

    # Enforce action bounds (projection)
    P_act = float(np.clip(P_set, P_ELE_MIN, P_ELE_MAX))
    rho_act = float(np.clip(rho_set, RHO_MIN, RHO_MAX))

    # Catalyst-influenced performance
    etaF = max(0.0, ETA_F0 - ALPHA_ETA * x_curr)
    # Production
    n_H2 = K_H2 * P_act * DT_H
    n_CO = K_CO * etaF * P_act * DT_H

    # Actual ratio
    actual_ratio = (n_H2 / n_CO) if n_CO > 1e-9 else RHO_MAX + 10.0
    # Ratio violation
    if actual_ratio < RHO_MIN:
        rv = RHO_MIN - actual_ratio
    elif actual_ratio > RHO_MAX:
        rv = actual_ratio - RHO_MAX
    else:
        rv = 0.0

    # Stricter feasibility projection: bleed/recycle factor
    feas_factor = 1.0 / (1.0 + 5.0 * rv)
    syngas_kmol = feas_factor * (n_H2 + n_CO)

    # Purity & CO2 supply
    purity_factor = max(0.0, (z_s - 0.75) / 0.25)
    co2_factor = np.clip(F_s / (FCO2_MU + 3 * FCO2_SIG), 0.0, 1.0)

    # MeOH production
    n_meoh_h = SYN_GAIN * syngas_kmol * purity_factor * co2_factor

    # Shipments
    ship_h = min(S_curr + n_meoh_h, demand[i] * DT_H)

    # Inventory
    S_next = S_curr + n_meoh_h - ship_h
    if S_next < S_MEOH_MIN:
        inv_violation = S_MEOH_MIN - S_next
        S_next = S_MEOH_MIN
    elif S_next > S_MEOH_MAX:
        inv_violation = S_next - S_MEOH_MAX
        S_next = S_MEOH_MAX
    else:
        inv_violation = 0.0

    # Grid power and costs
    P_grid = max(0.0, P_act + AUX_POWER - P_RES_s)
    elec_cost_h = price_s * P_grid * DT_H
    revenue_h = P_MEOH * ship_h

    # Catalyst EHC
    j = P_act / max(A_ELE, 1.0)
    ehc = BETA_EHC_J2 * (j ** 2) * DT_H + BETA_EHC_DJ * abs(j - prev_j_curr)
    cat_cost_h = CAT_COST_PER_EHC * ehc

    # Loss
    loss_h = elec_cost_h + cat_cost_h + LAMBDA_RATIO * rv + LAMBDA_INV * inv_violation - revenue_h

    # Catalyst state update
    x_next = np.clip(x_curr + 1.5e-5 * (j ** 1.2) * (1.0 + 0.2 * (1.0 - purity_factor)) + np.random.normal(0.0, 5e-5),
                     0.0, 1.5)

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
        "j": j
    }

# Rolling loop
for i in range(HOURS):
    # Scenario set around current hour
    scen_list = []
    for k in range(N_SCEN):
        scen = {
            "price": max(0.0, np.random.normal(price[i], PRICE_SIG)),
            "P_RES": max(0.0, np.random.normal(P_RES[i], 0.05 * (WIND_CAP + SOLAR_CAP))),
            "z": np.clip(np.random.normal(z_co2[i], 0.01), 0.80, 0.99),
            "F": np.clip(np.random.normal(F_co2[i], 200.0), 0.3 * FCO2_MU, 1.7 * FCO2_MU)
        }
        scen_list.append(scen)

    # Enumerate discrete actions
    best_obj = np.inf
    best_a = (0.0, RHO_MIN)
    for pf in P_FACTORS:
        for rho_cand in RHO_SETPOINTS:
            P_cand = pf * P_ELE_MAX
            # Scenario simulation
            losses = []
            for scen in scen_list:
                out = simulate_one_step(i, P_cand, rho_cand, S, x, prev_j, scen)
                losses.append(out["loss"])
            losses = np.array(losses)
            # Risk-averse objective
            obj = np.mean(losses) + LAMBDA_CVAR * cvar_alpha(losses, alpha=0.9)
            if obj < best_obj:
                best_obj = obj
                best_a = (P_cand, rho_cand)

    # Apply best action to realized world
    P_act, rho_act = best_a
    real_scen = {"price": price[i], "P_RES": P_RES[i], "z": z_co2[i], "F": F_co2[i]}
    out_real = simulate_one_step(i, P_act, rho_act, S, x, prev_j, real_scen)

    # Commit
    P_ele[i] = P_act
    rho[i] = rho_act
    revenue[i] = out_real["revenue"]
    elec_cost[i] = out_real["elec_cost"]
    cat_cost[i] = out_real["cat_cost"]
    ratio_violation[i] = out_real["rv"]
    n_meoh[i] = out_real["n_meoh"]
    ship[i] = out_real["ship"]
    profit[i] = revenue[i] - elec_cost[i] - cat_cost[i] - LAMBDA_RATIO * ratio_violation[i]
    S = out_real["S_next"]
    x = out_real["x_next"]
    prev_j = out_real["j"]
    S_meoh[i] = S
    x_cat[i] = x

# KPIs
service_rate = np.sum(ship) / (np.sum(demand) + 1e-9)
total_profit = np.sum(profit)

# Save dataframe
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
# 4) Plots (one chart per figure)
# ------------------------------
plt.figure()
plt.plot(df["t"], df["price"])
plt.xlabel("Hour")
plt.ylabel("Electricity price (USD/kWh)")
plt.title("Electricity Price — 90 Days")
price_path = os.path.join(OUTDIR, "price_90d.png")
plt.savefig(price_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["P_RES"])
plt.xlabel("Hour")
plt.ylabel("RES power (kW)")
plt.title("Total RES Power — 90 Days")
res_path = os.path.join(OUTDIR, "res_90d.png")
plt.savefig(res_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["P_ele"])
plt.xlabel("Hour")
plt.ylabel("Electrolyser power (kW)")
plt.title("Electrolyser Power (Risk-aware) — 90 Days")
pele_path = os.path.join(OUTDIR, "pele_90d.png")
plt.savefig(pele_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["rho"])
plt.xlabel("Hour")
plt.ylabel("H2/CO setpoint")
plt.title("H2/CO Ratio Setpoint (Risk-aware) — 90 Days")
rho_path = os.path.join(OUTDIR, "rho_90d.png")
plt.savefig(rho_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["S_meoh"])
plt.xlabel("Hour")
plt.ylabel("Inventory S_meoh (kmol)")
plt.title("MeOH Inventory — 90 Days")
inv_path = os.path.join(OUTDIR, "inventory_90d.png")
plt.savefig(inv_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["x_cat"])
plt.xlabel("Hour")
plt.ylabel("Catalyst state x_cat (-)")
plt.title("Catalyst Degradation — 90 Days")
xcat_path = os.path.join(OUTDIR, "xcat_90d.png")
plt.savefig(xcat_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["n_meoh"])
plt.xlabel("Hour")
plt.ylabel("MeOH production (kmol/h)")
plt.title("MeOH Production — 90 Days")
prod_path = os.path.join(OUTDIR, "production_90d.png")
plt.savefig(prod_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["ship"])
plt.xlabel("Hour")
plt.ylabel("Shipments (kmol/h)")
plt.title("Shipments — 90 Days")
ship_path = os.path.join(OUTDIR, "ship_90d.png")
plt.savefig(ship_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["elec_cost"])
plt.xlabel("Hour")
plt.ylabel("Electricity cost (USD/h)")
plt.title("Electricity Cost — 90 Days")
elec_path = os.path.join(OUTDIR, "elec_cost_90d.png")
plt.savefig(elec_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["cat_cost"])
plt.xlabel("Hour")
plt.ylabel("Catalyst cost (USD/h)")
plt.title("Catalyst Cost — 90 Days")
catc_path = os.path.join(OUTDIR, "cat_cost_90d.png")
plt.savefig(catc_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["profit"])
plt.xlabel("Hour")
plt.ylabel("Profit (USD/h)")
plt.title("Profit (risk-aware, with ratio penalty) — 90 Days")
profit_path = os.path.join(OUTDIR, "profit_90d.png")
plt.savefig(profit_path, dpi=200, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(df["t"], df["ratio_violation"])
plt.xlabel("Hour")
plt.ylabel("Abs ratio violation")
plt.title("H2/CO Ratio Violation — 90 Days")
rv_path = os.path.join(OUTDIR, "ratio_90d.png")
plt.savefig(rv_path, dpi=200, bbox_inches="tight")
plt.show()

# Summary
summary_path = os.path.join(OUTDIR, "summary.txt")
with open(summary_path, "w") as f:
    f.write(f"FAST risk-aware rolling optimizer\n")
    f.write(f"N_SCEN={N_SCEN}, ALPHA={ALPHA}, LAMBDA_CVAR={LAMBDA_CVAR}\n")
    f.write(f"Total profit (USD): {np.sum(profit):.2f}\n")
    f.write(f"Total revenue (USD): {np.sum(revenue):.2f}\n")
    f.write(f"Total electricity cost (USD): {np.sum(elec_cost):.2f}\n")
    f.write(f"Total catalyst cost (USD): {np.sum(cat_cost):.2f}\n")
    f.write(f"Service rate (-): {np.sum(ship)/(np.sum(demand)+1e-9):.4f}\n")
    f.write(f"Inventory final (kmol): {S_meoh[-1]:.2f}\n")
    f.write(f"Catalyst x_cat final: {x_cat[-1]:.4f}\n")

{
 "CSV": csv_path,
 "Summary": summary_path,
 "Price": price_path,
 "RES": res_path,
 "P_ele": pele_path,
 "Rho": rho_path,
 "Inventory": inv_path,
 "Catalyst": xcat_path,
 "Production": prod_path,
 "Ship": ship_path,
 "ElecCost": elec_path,
 "CatCost": catc_path,
 "Profit": profit_path,
 "RatioViolation": rv_path
}
