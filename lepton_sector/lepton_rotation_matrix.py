from sympy import (
    exp, I, Abs,
    simplify, Eq, solve
)
from sympy.physics.quantum import Dagger

from .lepton_symbols import (
    mul, me, mmu, mtau, m_mu_tau, m_tau_mu,
    phil, Ccc, gmutau, c1, phi,
    g, Cmutau, fmutau
)
from .lepton_mass_parametrization import (
    Ml_min_mls, subs_mul_abs, subs_abs_mul,
    sol_mu3, exp_phi2, exp_phi3,
    Kl,
    Ml_min_mls_mu3_mu, Ml_min_mls_mu3_tau,
    Omu, Otau,
)
from .lepton_mass_squared import (
    U1, P, P_dagger, PMMP, MM2c
)


# --- Recover M_l M_l† and build rotation matrix Ql ---

MlMl_m = Kl * U1 * P * PMMP * P_dagger * Dagger(U1) * Dagger(Kl)
mlml_m = U1 * P * PMMP * P_dagger * Dagger(U1)

Ql_dagger = P_dagger * Dagger(U1) * Dagger(Kl)
Ql = Kl * U1 * P

Ql = Ql.subs(
    gmutau**2 + 4*c1**2, (mmu - mtau)**2*(mmu + mtau)**2
).applyfunc(lambda x: x.subs(mmu - mtau, m_mu_tau).simplify().subs(m_mu_tau, mmu - mtau))

Ql_dagger = Ql_dagger.subs(
    gmutau**2 + 4*c1**2, (mmu - mtau)**2*(mmu + mtau)**2
).applyfunc(lambda x: x.subs(mmu - mtau, m_mu_tau).simplify().subs(m_mu_tau, mmu - mtau))

# --- Solve for c1 in terms of gmutau ---

ec_c1_g = Eq(g.subs(Ccc, c1*exp(I*phi)), gmutau**2)
sol_c1 = solve(ec_c1_g, c1**2, dict=True)[0]
sol_c1[c1**2] = sol_c1[c1**2].factor()

# --- Substitute for gmutau factors ---

fg_mutau1 = gmutau - mmu**2 + mtau**2
fg_mutau1 = (
    fg_mutau1
    .subs(gmutau**2, g.factor()).subs(Ccc, c1*exp(I*phi)).subs(sol_c1)
    .subs(fmutau, fmutau.factor().subs(mmu - mtau, -m_tau_mu))
    .subs(m_tau_mu, mtau - mmu)
)

fg_mutau2 = gmutau + mmu**2 - mtau**2
fg_mutau2 = (
    fg_mutau2
    .subs(gmutau**2, g.factor()).subs(Ccc, c1*exp(I*phi)).subs(sol_c1)
    .subs(fmutau, fmutau.factor().subs(mmu - mtau, -m_tau_mu))
    .subs(m_tau_mu, mtau - mmu)
)

subs_gmutau_m = {
    (gmutau - mmu**2 + mtau**2)*(gmutau + mmu**2 - mtau**2):
        (fg_mutau1 * fg_mutau2).simplify().subs(fmutau, fmutau.factor())
}

# --- Final simplified rotation matrix ---

Ql_dagger_c1 = simplify(
    Ql_dagger.subs(sol_c1).subs(subs_gmutau_m)
    .subs(mmu - mtau, -m_tau_mu).subs(m_tau_mu, mtau - mmu)
)
Ql_c1 = simplify(
    Ql.subs(sol_c1).subs(subs_gmutau_m)
    .subs(mmu - mtau, -m_tau_mu).subs(m_tau_mu, mtau - mmu)
)

# --- Verification ---

QQ_c1 = simplify(Ql_dagger_c1 * Ql_c1)

QMQ_c1 = simplify(Ql_dagger_c1 * Ml_min_mls.subs(subs_mul_abs) * Ql_c1)
QMQ_c1 = simplify(QMQ_c1)
QMQ_c1 = simplify(QMQ_c1.subs(subs_abs_mul))

# --- Phase expressions for μ₄, μ₅ ---

exp_phi4 = mul[4] / Abs(mul[4])
exp_phi5 = mul[5] / Abs(mul[5])

# --- Ml in lepton mass basis (μ₅=0, second solution for μ₃) ---

Ml_min_mls_c1 = (
    Ml_min_mls.subs(subs_mul_abs)
    .subs(sol_mu3[1])
    .subs(exp(I*phil[3]), exp_phi3.subs(sol_mu3[1]))
    .expand()
    .subs({exp(I*phil[4]): exp_phi4, exp(I*phil[5]): exp_phi5})
    .simplify()
)

QMQ_f = simplify(Ql_dagger_c1 * Ml_min_mls_c1 * Ql_c1)

# --- Special cases μ₅ = 0: rotation matrices from .diagonalize() ---
# Omu/Otau are the eigenvector matrices already computed in lepton_mass_parametrization.
# Each diagonalizes M_l directly: Omu^{-1} * Ml_mu * Omu = D.
# If Omu is unitary (verified in the test), it also diagonalizes M_l M_l†.

MlMlD_mu = simplify(Ml_min_mls_mu3_mu * Dagger(Ml_min_mls_mu3_mu))
MlMlD_tau = simplify(Ml_min_mls_mu3_tau * Dagger(Ml_min_mls_mu3_tau))

Ql_mu = Omu
Ql_dagger_mu = Dagger(Omu)

Ql_tau = Otau
Ql_dagger_tau = Dagger(Otau)
