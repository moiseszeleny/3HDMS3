from sympy import symbols, Matrix, sqrt, exp, I, S, simplify, factor

from .lepton_symbols import (
    mul, mmu, mtau, m_mu_tau, m_tau_mu,
    Ccc, gmutau, c1, phi,
    g, Cmutau, fmutau,
    v1_s, v2_s, vs_s
)
from .lepton_mass_parametrization import sols_mu12_lamb, subs_mul_abs
from .lepton_rotation_matrix import (
    Ql_c1, Ql_dagger_c1, sol_c1, subs_gmutau_m
)


def simplify_matrix2(matrix):
    lista = []
    for i in range(3):
        row = []
        for j in range(3):
            row.append(
                matrix[i, j]
                .subs(gmutau**2, g.subs(Cmutau, Cmutau.factor()).subs(Ccc, c1*exp(I*phi)))
                .subs(mmu - mtau, m_mu_tau).simplify()
                .subs(m_mu_tau, mmu - mtau).simplify()
                .subs(fmutau, fmutau.factor())
                .subs(mmu - mtau, -m_tau_mu).simplify()
                .subs(fmutau, fmutau.factor())
                .subs(mmu - mtau, -m_tau_mu).simplify()
                .subs(m_tau_mu, mtau - mmu).subs(sol_c1).factor()
                .subs(fmutau, fmutau.factor())
                .subs(mmu - mtau, -m_tau_mu).simplify()
                .subs(m_tau_mu, mtau - mmu).subs(sol_c1).simplify()
            )
        lista.append(row)
    return Matrix(lista)


# --- Yukawa coupling symbols ---

yl = {i: symbols(rf'y_{i}^\ell', real=True) for i in range(1, 6)}

# --- Yukawa matrices in the weak eigenstate basis ---

Y1W = Matrix([
    [0, S(1)/2 * yl[2], (1/sqrt(2)) * yl[5]],
    [S(1)/2 * yl[2], 0, 0],
    [(1/sqrt(2)) * yl[4], 0, 0]
])

Y2W = Matrix([
    [S(1)/2 * yl[2], 0, 0],
    [0, -S(1)/2 * yl[2], (1/sqrt(2)) * yl[5]],
    [0, (1/sqrt(2)) * yl[4], 0]
])

YSW = Matrix([
    [(1/sqrt(2)) * yl[1], 0, 0],
    [0, (1/sqrt(2)) * yl[5], 0],
    [0, 0, yl[3]]
])

YW = Y1W + Y2W + YSW

# --- Raw rotated Yukawa matrices ---

QYSWQ = Ql_dagger_c1 * YSW * Ql_c1
QY1WQ = Ql_dagger_c1 * Y1W * Ql_c1
QY2WQ = Ql_dagger_c1 * Y2W * Ql_c1

# --- Simplified rotated Yukawa matrices ---

QYSWQ_s = simplify_matrix2(QYSWQ)
QY1WQ_s = simplify_matrix2(QY1WQ)
QY2WQ_s = simplify_matrix2(QY2WQ)

# --- Yukawa-to-μ substitution dictionary ---

subs_yl = {
    yl[1]: -(1/(sqrt(2)*vs_s)) * mul[1],
    yl[2]: -(1/v2_s) * mul[2],
    yl[3]: -(1/(2*vs_s)) * mul[3],
    yl[4]: -(1/(sqrt(2)*v2_s)) * mul[4],
    yl[5]: -(1/(sqrt(2)*v2_s)) * mul[5],
}

yl15p = yl[1] + 3*yl[5]
yl15m = yl[5] - yl[1]
yl15p2 = yl15p.subs(subs_yl).subs(sols_mu12_lamb).simplify()
yl15m2 = yl15m.subs(subs_yl).subs(sols_mu12_lamb).simplify()

# --- Yukawa matrices expressed in terms of μ parameters ---

Y1W_m = Y1W.subs(subs_yl).subs(sols_mu12_lamb)
Y2W_m = Y2W.subs(subs_yl).subs(sols_mu12_lamb)
YSW_m = YSW.subs(subs_yl).subs(sols_mu12_lamb)

# --- Rotated Yukawa matrices in the lepton mass basis ---

QY1Q = simplify(Ql_dagger_c1 * Y1W_m * Ql_c1)
QY2Q = simplify(Ql_dagger_c1 * Y2W_m * Ql_c1)
QYSQ = simplify(Ql_dagger_c1 * YSW_m * Ql_c1)
