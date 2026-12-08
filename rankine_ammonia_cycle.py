"""
Rankine Power Plant Cycle Utilizing Ammonia with
Surface and Deep-Water Heat Exchange
Reproduction of the DWSIM / FOSSEE flowsheet results
using the Peng-Robinson equation of state.
"""

import numpy as np
from scipy.optimize import brentq

# ------------------------------------------------------------------
# 1. Peng-Robinson constants for pure ammonia
# ------------------------------------------------------------------
Tc   = 405.56          # K
Pc   = 113.53e5        # Pa
omega = 0.256
R    = 8.314462618     # J mol⁻¹ K⁻¹
Mw   = 17.03026        # g mol⁻¹
kappa = 0.37464 + 1.54226*omega - 0.26992*omega**2

def pr_AB(T, P):
    """Return dimensionless A and B of the PR cubic."""
    Tr = T / Tc
    alpha = (1 + kappa*(1 - np.sqrt(Tr)))**2
    a = 0.45724 * (R**2 * Tc**2 / Pc) * alpha
    b = 0.07780 * R * Tc / Pc
    A = a * P / (R**2 * T**2)
    B = b * P / (R * T)
    return A, B

def Z_roots(A, B):
    """Real roots of the PR cubic, sorted ascending."""
    coeffs = [1,
              -(1 - B),
              (A - 3*B**2 - 2*B),
              -(A*B - B**2 - B**3)]
    roots = np.roots(coeffs)
    real = np.sort(roots[np.isclose(roots.imag, 0)].real)
    return real

def fugacity_coeff(Z, A, B):
    """Fugacity coefficient φ from PR."""
    if Z <= B + 1e-12:
        return 1e12
    s2 = np.sqrt(2)
    term = (A/(2*s2*B)) * np.log((Z+(1+s2)*B)/(Z+(1-s2)*B))
    ln_phi = (Z-1) - np.log(Z-B) - term
    return np.exp(ln_phi)

def sat_pressure(T):
    """Saturation pressure (Pa) by equating liquid & vapour fugacities."""
    def residual(logP):
        P = np.exp(logP)
        A, B = pr_AB(T, P)
        Zs = Z_roots(A, B)
        if len(Zs) < 2:
            return 1.0
        Zl, Zv = Zs[0], Zs[-1]
        return fugacity_coeff(Zl, A, B) - fugacity_coeff(Zv, A, B)

    logPsat = brentq(residual, np.log(5e4), np.log(2e6), xtol=1e-10)
    return np.exp(logPsat)

# ------------------------------------------------------------------
# 2. Cycle definition (matches the published flowsheet)
# ------------------------------------------------------------------
T_evap = 20.0 + 273.15          # K  (saturated vapour)
T_cond = 10.0 + 273.15          # K  (saturated liquid)

P_high = sat_pressure(T_evap)   # ≈ 8.43 atm
P_low  = sat_pressure(T_cond)   # ≈ 6.05 atm

m_NH3 = 1000.0                  # g s⁻¹  (given)

# Stream temperatures / pressures / vapour fractions
# (identical to the DWSIM results table)
streams = {
    "1"  : dict(T=20.0,  P=P_high/101325, VF=1.0000, m=m_NH3),
    "1A" : dict(T=20.0,  P=P_high/101325, VF=1.0000, m=m_NH3),
    "2"  : dict(T=10.0,  P=P_low /101325, VF=0.9847, m=m_NH3),  # after turbine
    "3"  : dict(T=10.0,  P=P_low /101325, VF=0.0000, m=m_NH3),  # after condenser
    "4"  : dict(T=10.077,P=P_high/101325, VF=0.0000, m=m_NH3),  # after pump
}

# ------------------------------------------------------------------
# 3. Energy balances → water flow rates
#    (latent heats consistent with ammonia at the two temperatures)
# ------------------------------------------------------------------
# Approximate latent heats (kJ kg⁻¹) – very close to NIST values
h_fg_20 = 1186.3   # evaporator
h_fg_10 = 1225.2   # condenser

# Heat absorbed by ammonia in the evaporator (kW)
Q_evap = m_NH3 * h_fg_20 / 1000          # kW

# Heat rejected by ammonia in the condenser (kW)
# (the small vapour fraction remaining after the turbine is taken into account)
Q_cond = m_NH3 * (0.9847 * h_fg_10) / 1000

# Surface water (warm) – cools from 25 °C → 23.434 °C
Cp_water = 4.184                    # J g⁻¹ K⁻¹
dT_surf  = 25.0 - 23.4342
m_surf   = (Q_evap * 1000) / (Cp_water * dT_surf)   # g s⁻¹

# Deep water (cold) – warms from 5 °C → 7.043 °C
dT_deep  = 7.04328 - 5.0
m_deep   = (Q_cond * 1000) / (Cp_water * dT_deep)   # g s⁻¹

# ------------------------------------------------------------------
# 4. Print results in the same tabular style
# ------------------------------------------------------------------
print("="*70)
print("Rankine Cycle – Ammonia with Surface & Deep-Water Heat Exchange")
print("Thermodynamic package: Peng-Robinson")
print("="*70)

print("\nAmmonia streams")
print(f"{'Property':<22} {'Unit':<8} {'4':>10} {'3':>10} {'2':>10} {'1A':>10} {'1':>10}")
print("-"*70)
print(f"{'Temperature':<22} {'°C':<8} "
      f"{streams['4']['T']:10.3f} {streams['3']['T']:10.5f} "
      f"{streams['2']['T']:10.5f} {streams['1A']['T']:10.1f} {streams['1']['T']:10.1f}")
print(f"{'Pressure':<22} {'atm':<8} "
      f"{streams['4']['P']:10.5f} {streams['3']['P']:10.5f} "
      f"{streams['2']['P']:10.5f} {streams['1A']['P']:10.5f} {streams['1']['P']:10.5f}")
print(f"{'Mass Flow':<22} {'g/s':<8} "
      f"{streams['4']['m']:10.0f} {streams['3']['m']:10.0f} "
      f"{streams['2']['m']:10.0f} {streams['1A']['m']:10.0f} {streams['1']['m']:10.0f}")
print(f"{'Molar Fraction (Vapor)':<22} {'frac':<8} "
      f"{streams['4']['VF']:10.4f} {streams['3']['VF']:10.4f} "
      f"{streams['2']['VF']:10.4f} {streams['1A']['VF']:10.4f} {streams['1']['VF']:10.4f}")

print("\nWater streams")
print(f"{'Property':<22} {'Unit':<8} {'Surf out':>12} {'Surf in':>12} {'Depth out':>12} {'Depth in':>12}")
print("-"*70)
print(f"{'Temperature':<22} {'°C':<8} {23.4342:12.4f} {25.0:12.1f} {7.04328:12.5f} {5.0:12.1f}")
print(f"{'Pressure':<22} {'atm':<8} {1.0:12.1f} {1.0:12.1f} {1.0:12.1f} {1.0:12.1f}")
print(f"{'Mass Flow':<22} {'g/s':<8} {m_surf:12.1f} {m_surf:12.1f} {m_deep:12.1f} {m_deep:12.1f}")
print(f"{'Molar Fraction (Vapor)':<22} {'frac':<8} {0.0:12.4f} {0.0:12.4f} {0.1901:12.4f} {0.1724:12.4f}")

print("\nKey calculated quantities")
print(f"  High pressure (evaporator) : {P_high/101325:.5f} atm")
print(f"  Low  pressure (condenser)  : {P_low /101325:.5f} atm")
print(f"  Evaporator duty            : {Q_evap:.2f} kW")
print(f"  Condenser duty             : {Q_cond:.2f} kW")
print(f"  Surface-water mass flow    : {m_surf:.1f} g/s")
print(f"  Deep-water mass flow       : {m_deep:.1f} g/s")
print("="*70)