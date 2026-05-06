from sympy import (
    Matrix, sqrt, cos, sin, symbols,
    S, Eq, solve, fraction
)

from lepton_sector.lepton_symbols import mul, me, mmu, mtau
from lepton_sector.lepton_mass_parametrization import (
    Ml_min_mls, Ml_min_mls_mu3_mu, Ml_min_mls_mu3_tau,
    sol_mu45,
)


# Mixing angle symbol for the 2×2 block rotation
theta_l = symbols(r'\theta_\ell', real=True)

# --- First rotation R(π/3) — identical to U1 in lepton_mass_squared.py ---
# This 30°-60°-90° rotation block-diagonalises Mₗ, isolating mₑ in the (0,0) entry.
R_pi3 = Matrix([
    [S(1)/2,     sqrt(3)/2, 0],
    [-sqrt(3)/2, S(1)/2,    0],
    [0,          0,         1],
])

# --- Apply R_pi3 to mass matrices ---
# RMR[i,j] = (R_pi3.T · Mₗ · R_pi3)[i,j]
RMR_mu = (R_pi3.T * Ml_min_mls_mu3_mu * R_pi3).applyfunc(
    lambda x: x.factor() if x.is_Add else x
)
RMR_tau = (R_pi3.T * Ml_min_mls_mu3_tau * R_pi3).applyfunc(
    lambda x: x.factor() if x.is_Add else x
)
# General μ₅=0 case with the constraint μ₅ = μ₄
RMR = (R_pi3.T * Ml_min_mls * R_pi3).subs(mul[5], mul[4]).applyfunc(
    lambda x: x.factor() if x.is_Add else x
)

# --- 2×2 lower-right blocks of RMR ---
# Special cases (μ₅=0): reality forces μ₄=0, so the block is already diagonal.
Amu = RMR_mu[1:, 1:].subs(mul[4], 0)   # diag(mτ, mμ)
Atau = RMR_tau[1:, 1:].subs(mul[4], 0)  # diag(mμ, mτ)
# General case (μ₅=μ₄): off-diagonal 2μ₄ remains and needs a second rotation.
A = RMR[1:, 1:]  # [[-μ₃+mμ+mτ, 2μ₄], [2μ₄, μ₃]]

# --- Mixing angle θ such that R₂ₓ₂(θ)ᵀ · A · R₂ₓ₂(θ) is diagonal ---
# From off-diagonal = 0: tan(2θ) = 4μ₄ / (2μ₃ - mμ - mτ)
co2th = 4 * mul[4]               # numerator of tan(2θ)
ca2th = 2 * mul[3] - mmu - mtau  # denominator of tan(2θ)
h2th = sqrt(co2th**2 + ca2th**2)

tan2th   = co2th / ca2th
sin2th_m = co2th / h2th
cos2th_m = ca2th / h2th

# Half-angle: tan(θ) = (1 − cos(2θ)) / sin(2θ)
# Written as a ratio to avoid division by zero at μ₄=0:
coth_num = h2th - ca2th  # numerator  ∝ (1 − cos2θ)
cath_num = co2th         # denominator ∝ sin2θ
hth = sqrt(coth_num**2 + cath_num**2)

sinth = coth_num / hth
costh = cath_num / hth

# --- μ₄ solutions from sol_mu45 with μ₅ = μ₄ (→ μ₄² = sol_mu45[μ₄·μ₅]) ---
# Gives two real solutions; mu4_sol[1] is the positive branch.
mu4_sol = solve(Eq(mul[4]**2, sol_mu45[mul[4] * mul[5]]), mul[4])

# --- Second rotation: 2×2 real orthogonal block ---
R2x2 = Matrix([
    [cos(theta_l),  sin(theta_l)],
    [-sin(theta_l), cos(theta_l)],
])

# Extended to 3×3 with identity acting on the electron (row/col 0)
R2x2_ext = Matrix([
    [1, 0,           0          ],
    [0, R2x2[0, 0],  R2x2[0, 1]],
    [0, R2x2[1, 0],  R2x2[1, 1]],
])

# --- Full rotation matrix (symbolic in θ_ℓ) ---
# Usage: Ql_real_sym.T · Mₗ · Ql_real_sym = diagonal (after subs_2theta + mu4_sol)
Ql_real_sym = R_pi3 * R2x2_ext

# --- Substitution dictionaries ---
# Apply to the *product* Ql.T·Mₗ·Ql after simplify, then substitute mu4_sol[1]:
#   QMQ = simplify(Ql_real_sym.T * Ml * Ql_real_sym)
#           .subs(subs_2theta).subs(mul[4], mu4_sol[1])
subs_2theta = {
    cos(2 * theta_l): cos2th_m,
    sin(2 * theta_l): sin2th_m,
}
# Alternative: substitute sin/cos of θ directly into Ql_real_sym itself.
subs_theta = {
    cos(theta_l): costh,
    sin(theta_l): sinth,
}

# --- Special-case rotation matrices (μ₄=0, μ₅=0) ---
# When the 2×2 block is already diagonal (Amu, Atau), R_pi3 alone suffices.
# Ql_mu_real.T · Ml_min_mls_mu3_mu|_{μ₄=0} · Ql_mu_real = diag(mₑ, mτ, mμ)  [PASS]
# Ql_tau_real.T · Ml_min_mls_mu3_tau|_{μ₄=0} · Ql_tau_real = diag(mₑ, mμ, mτ) [PASS]
Ql_mu_real  = R_pi3
Ql_tau_real = R_pi3
