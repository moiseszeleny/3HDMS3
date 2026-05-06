from sympy import (
    Matrix, sqrt, exp, I,
    simplify, conjugate, S, trace, det, Eq, solve
)
from sympy.physics.quantum import Dagger

from diagonalization_hermitian2x2 import HermitianMatrix2x2
from matrix_tools.tools import structure_of_matrix

from .lepton_symbols import (
    me, mmu, mtau, m_mu_tau,
    Aa, Bb, Ff, Ccc,
    gmutau, c1, phi,
    g, Cmutau
)
from .lepton_mass_parametrization import (
    Mltilde, Mltilde_mls, Kl, xi
)


def simplify_matrix(M):
    for i in range(3):
        for j in range(3):
            M[i, j] = (
                M[i, j]
                .subs(gmutau**2, g.subs(Cmutau, Cmutau.factor()).subs(Ccc, c1*exp(I*phi)))
                .subs(mmu - mtau, m_mu_tau).simplify()
                .subs(m_mu_tau, mmu - mtau).simplify()
            )


# --- Build M_l M_l† ---

MlMlD = simplify(Mltilde * Dagger(Mltilde))
MlMlD_mls = simplify(Mltilde_mls * Dagger(Mltilde_mls))

# --- U1 rotation (30°-60°-90°) to reveal block-diagonal structure ---

U1 = Matrix([
    [S(1)/2, sqrt(3)/2, 0],
    [-sqrt(3)/2, S(1)/2, 0],
    [0, 0, 1]
])

UMMU = simplify(U1.T * MlMlD * U1)
UMMU_mls = simplify((U1.T * MlMlD_mls * U1).expand())

# --- Block-diagonal parametrization ---

Ml2_A = Matrix([
    [Aa, 0, 0],
    [0, Bb, Ccc],
    [0, conjugate(Ccc), Ff]
])

ml2_A = Matrix([
    [Bb, Ccc],
    [conjugate(Ccc), Ff]
])

ml2_m = Matrix([
    [mmu**2, 0],
    [0, mtau**2]
])

# --- Solve for B, F from invariant equations ---

tr_ml2_A, tr_ml2_m = trace(ml2_A), trace(ml2_m)
ec_trace = Eq(tr_ml2_m, tr_ml2_A)

xi_ml2_A, xi_ml2_m = xi(ml2_A), xi(ml2_m)
ec_xi = Eq(xi_ml2_m.expand().simplify(), xi_ml2_A.simplify())

det_ml2_A, det_ml2_m = det(ml2_A), det(ml2_m)
ec_det = Eq(det_ml2_m, det_ml2_A.simplify())

solB = solve(ec_trace, Bb, dict=True)[0]
ec_F = Eq(xi_ml2_A.simplify().subs(solB).expand().simplify(), xi_ml2_m.simplify())
solF1, solF2 = solve(ec_F, Ff, dict=True)

MM = Ml2_A.subs(solB).subs(Aa, me**2).subs(solF2)

MM2 = MM.subs(g, gmutau**2)

# C = c1 * exp(i*phi) in polar form
c_exp = c1 * exp(I*phi)
MM2c = MM2.subs(Ccc, c_exp)

# --- Diagonalize the 2×2 block via HermitianMatrix2x2 ---

H = HermitianMatrix2x2([
    [MM2c[1, 1], MM2c[1, 2]],
    [MM2c[2, 1], MM2c[2, 2]]
])
U, DaggerU = H.unitary_transformation()

# --- Extend to 3×3 rotation P ---

P = Matrix([
    [1, 0, 0],
    [0, U[0, 0], U[0, 1]],
    [0, U[1, 0], U[1, 1]]
])
P_dagger = Matrix([
    [1, 0, 0],
    [0, DaggerU[0, 0], DaggerU[0, 1]],
    [0, DaggerU[1, 0], DaggerU[1, 1]]
])

simplify_matrix(P)
simplify_matrix(P_dagger)

# --- Diagonalized block-diagonal matrix ---

PMMP = P_dagger * MM2c * P
simplify_matrix(PMMP)
