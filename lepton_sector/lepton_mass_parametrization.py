from sympy import (
    Matrix, sqrt, exp, I, Abs,
    simplify, S, trace, Eq, solve
)
from sympy.physics.quantum import Dagger

from .lepton_symbols import (
    mul, Ml, Ml_min, Ml_diag,
    me, mmu, mtau, m_mu_tau, m_tau_mu,
    phil, dl12, dl52, dl34
)


def xi(M):
    return S(1)/2 * (trace(M*M) - trace(M)**2)


# --- Eigenvalues and solving for μ parameters ---

Ml_eigenvals = list(Ml_min.eigenvals().keys())
l1, l2, l3 = Ml_eigenvals

ec1 = Eq(me, l1)
ec2 = Eq(mmu + mtau, l2 + l3)
sols_mu12_lamb = solve([ec1, ec2], [mul[1], mul[2]])

ec3 = Eq(mtau - mmu, (l3 - l2).subs(sols_mu12_lamb).simplify())
sol_mu45 = solve(ec3, mul[4]*mul[5], dict=True)[0]
sol_mu45[mul[4]*mul[5]] = sol_mu45[mul[4]*mul[5]].factor()

Ml_min_mls = simplify(Ml_min.subs(sols_mu12_lamb))

# --- Special case μ₅ = 0: two solutions for μ₃ ---

sol_mu3 = solve(ec3.subs(mul[5], 0), mul[3], dict=True)

Ml_min_mls_mu3_mu = simplify(
    Ml_min_mls.subs(sol_mu3[0]).subs(mul[5], 0)
).applyfunc(lambda x: x.factor() if x.is_Add else x)

Omu, Pmu = Ml_min_mls_mu3_mu.diagonalize()

Ml_min_mls_mu3_tau = simplify(
    Ml_min_mls.subs(sol_mu3[1]).subs(mul[5], 0)
).applyfunc(lambda x: x.factor() if x.is_Add else x)

Otau, Ptau = Ml_min_mls_mu3_tau.diagonalize()

# --- Polar form substitutions ---

subs_mul_abs = {
    mul[1]: Abs(mul[1]) * exp(I*phil[1]),
    mul[2]: Abs(mul[2]) * exp(I*phil[2]),
    mul[3]: Abs(mul[3]) * exp(I*phil[3]),
    mul[4]: Abs(mul[4]) * exp(I*phil[4]),
    mul[5]: Abs(mul[5]) * exp(I*phil[5])
}

subs_abs_mul = {
    Abs(mul[1]): mul[1] * exp(-I*phil[1]),
    Abs(mul[2]): mul[2] * exp(-I*phil[2]),
    Abs(mul[3]): mul[3] * exp(-I*phil[3]),
    Abs(mul[4]): mul[4] * exp(-I*phil[4]),
    Abs(mul[5]): mul[5] * exp(-I*phil[5])
}

Ml_min_abs = Ml_min.subs(subs_mul_abs)

# --- Phase expressions from μ₁, μ₂, μ₃ ---

mu1 = mul[1].subs(sols_mu12_lamb)
mu2 = mul[2].subs(sols_mu12_lamb)
mu3 = mul[3]
exp_phi1 = simplify(mu1 / Abs(mu1))
exp_phi2 = simplify(mu2 / Abs(mu2))
exp_phi3 = simplify(mu3 / Abs(mu3))

subs_phases_absolute = {
    exp(I*phil[1]): exp_phi1,
    exp(I*phil[2]): exp_phi2,
    exp(I*phil[3]): exp_phi3
}

# --- Phase matrix Kl ---

Kl = Matrix([
    [exp(I*phil[2]), 0, 0],
    [0, exp(I*phil[2]), 0],
    [0, 0, exp(I*phil[4])]
])
Kl_inv = Kl.inv()
Kl_mls = Kl.subs(subs_phases_absolute)
kl_mls_inv = Kl_mls.inv()

# --- Phase difference dictionaries ---

dlij = {
    I*phil[1] - I*phil[2]: I*dl12,
    I*(phil[5] - phil[2]): I*dl52,
    I*(phil[3] - phil[4]): I*dl34
}

philij = {
    I*dl12: I*phil[1] - I*phil[2],
    I*dl52: I*(phil[5] - phil[2]),
    I*dl34: I*(phil[3] - phil[4])
}

# --- Tilde matrices (phases factored out via Kl) ---

Mltilde = simplify(Kl_inv * Ml_min_abs).subs(dlij)

Mltilde_mls = simplify(
    Kl_inv * Ml_min_abs.subs(sols_mu12_lamb)
).subs(dlij)

Ml_min_mls_phi345 = Ml_min_mls.subs(subs_mul_abs)
