# lepton_mass_matrix_3_doblets.py
"""
Lepton mass matrix analysis for the case of three Higgs doublets.
This script uses symbolic computation (SymPy) to construct, manipulate, and diagonalize the lepton mass matrix under S3 symmetry.
"""

# === Imports ===
from sympy import (
    symbols, init_printing, Matrix, sqrt, sin, cos, exp, I, Abs, Dummy,
    simplify, conjugate, S, trace, det, Eq, solve, factor
)
from sympy.physics.quantum import Dagger

# === Initialization ===
init_printing(latex_mode='equation', scale=4.0)

# === Utility Functions ===
def xi(M):
    """Second invariant of a matrix: xi(M) = 1/2 (Tr(M^2) - Tr(M)^2)"""
    return S(1)/2 * (trace(M*M) - trace(M)**2)

def simplify_matrix2(matrix):
    """Apply a series of substitutions and simplifications to a 3x3 matrix."""
    lista = []
    for i in range(3):
        row = []
        for j in range(3):
            row.append(matrix[i, j]
                .subs(gmutau**2, g.subs(Cmutau, Cmutau.factor()).subs(Ccc, c1*exp(I*phi)))
                .subs(mmu - mtau, m_mu_tau).simplify().subs(m_mu_tau, mmu - mtau)
                .simplify().subs(fmutau, fmutau.factor())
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

# === Symbol Definitions ===
# ## Definitions

mul = {i:symbols(fr'\mu_{i}^l') for i in range(1,9)}

Ml = Matrix(
    [
        [mul[1] + mul[2], mul[6], mul[8]],
        [mul[6], mul[1] - mul[2], mul[5]],
        [mul[7], mul[4], mul[3]]
    ]
)


# Minimum condition
cond_min = {
    mul[6]:sqrt(3)*mul[2],
    mul[7]:sqrt(3)*mul[4],
    mul[8]:sqrt(3)*mul[5]
    }

# Yukawa symbols
Yul = {i:symbols(fr'Y_{i}^l') for i in range(1,6)}
Yul

th, phi = symbols(r'\theta, \phi', real=True)
v = symbols('v', nonnegative=True)
vs = v*cos(th)
v1 = v*sin(th)*cos(phi)
v2 = v*sin(th)*sin(phi)

Ml_min = Ml.subs(cond_min)

# ## Rewriting Ml
# We use the eigenvalues of `Ml_min` to rewrite `Ml_min` in terms of charged lepton masses

# Invariants

# %%
me, mmu, mtau = symbols(r'm_e, m_\mu, m_\tau', positive=True)
# Mass matrix with diagonal  elements.
Ml_diag =  Matrix(
    [
        [me, 0, 0],
        [0, mmu, 0],
        [0, 0, mtau]
    ]
)

# %%
l1, l2, l3 = list(Ml_min.eigenvals().keys())

# Eigenvals l1, l2 equations
ec1 = Eq(me, l1)
ec2 = Eq(mmu + mtau, l2 + l3 )
sols_mu12_lamb = solve([ec1, ec2], [mul[1], mul[2]])

# Eigenval l3 equation
ec3 = Eq(mtau - mmu, (l3 - l2).subs(sols_mu12_lamb).simplify())
sol_mu3 = solve(ec3, mul[3],dict=True)
sol_mu3_square = solve(ec3, mul[3]**2,dict=True)[0]

g45 = symbols('g_{45}', positive=True)
sol_mu3_1 = sol_mu3[0][mul[3]].subs((-mmu + mtau)**2 - 16*mul[4]*mul[5], g45**2)

sol_mu3_2 = sol_mu3[1][mul[3]].subs((-mmu + mtau)**2 - 16*mul[4]*mul[5], g45**2)

# %%
sol_mul45 = solve(Eq((-mmu + mtau)**2 - 16*mul[4]*mul[5], g45**2), mul[4]*mul[5], dict=True)[0]

# Ml_min with mu 1 and mu2 solutions
Ml_min_mls = simplify(Ml_min.subs(sols_mu12_lamb))#.subs(sol_mu3[1])


# sign definite symbols for
m_mu_tau = Dummy(negative=True) # mmu - mtau
m_tau_mu = Dummy(positive=True) # mtua -mmu

# ## Factorizing phases
phil = {i:symbols(fr'\phi_{i}^l',real=True) for i in range(1,6)}

# The last matrix `Ml_min` can be rewriting in a polar form as

subs_mul_abs = {
    mul[1]: Abs(mul[1])*exp(I*phil[1]), # polar form of mul[i]
    mul[2]: Abs(mul[2])*exp(I*phil[2]),
    mul[3]: Abs(mul[3])*exp(I*phil[3]),
    mul[4]: Abs(mul[4])*exp(I*phil[4]),
    mul[5]: Abs(mul[5])*exp(I*phil[5])
}

Ml_min_abs = Ml_min.subs(subs_mul_abs)
# We recover the original form by means of

# %%
subs_abs_mul = {
    Abs(mul[1]): mul[1]*exp(-I*phil[1]),
    Abs(mul[2]): mul[2]*exp(-I*phil[2]),
    Abs(mul[3]): mul[3]*exp(-I*phil[3]),
    Abs(mul[4]): mul[4]*exp(-I*phil[4]),
    Abs(mul[5]): mul[5]*exp(-I*phil[5])
}

Ml_min_abs.subs(subs_abs_mul)
# %% [markdown]
# On the other hand we can define the phases of $\mu^l_{123}$ as follows

# %%
mu1 = mul[1].subs(sols_mu12_lamb)#.subs(sol_mu3[1])
mu2 = mul[2].subs(sols_mu12_lamb)#.subs(sol_mu3[1])
mu3 = mul[3]#.subs(sol_mu3[1])
exp_phi1 = simplify(mu1/Abs(mu1))
exp_phi2 = simplify(mu2/Abs(mu2))
exp_phi3 = simplify(mu3/Abs(mu3))

subs_phases_absolute = {
    exp(I*phil[1]): exp_phi1,
    exp(I*phil[2]): exp_phi2,
    exp(I*phil[3]): exp_phi3
}
# we define the phases matrix
Kl = Matrix(
    [
        [exp(I*phil[2]), 0, 0],
        [0, exp(I*phil[2]), 0],
        [0, 0, exp(I*phil[4])]
    ]
)
# its inverse
Kl_inv = Kl.inv()
Kl_mls = Kl.subs(subs_phases_absolute)
kl_mls_inv = Kl_mls.inv()
#
dl12, dl52, dl34 = symbols(r'\delta_{12}, \delta_{52}, \delta_{34}',real=True)
dlij = {
    I*phil[1] - I*phil[2]:I*dl12,
    I*(phil[5] - phil[2]):I*dl52,
    I*(phil[3] - phil[4]):I*dl34
    }

Mltilde = simplify(Kl_inv*Ml_min_abs).subs(dlij)

philij = {
    I*dl12:I*phil[1] - I*phil[2],
    I*dl52:I*(phil[5] - phil[2]),
    I*dl34:I*(phil[3] - phil[4])
    }

# On the other hand such as we rewrite `Ml_min_mls` in terms of charged lepton masses, we can rewrite `Mltilde` as
Mltilde_mls = simplify(
    Kl_inv*Ml_min_abs.subs(sols_mu12_lamb)
    ).subs(dlij)

# Constructing $M_l M_l^\dagger$

MlMlD = simplify(Mltilde*Dagger(Mltilde)) # simplify(Ml_min_mls*Dagger(Ml_min_mls))
MlMlD_mls = simplify(Mltilde_mls*Dagger(Mltilde_mls)) # simplify(Ml_min_mls*Dagger(Ml_min_mls))

# ## Rewriting $M_l M_l^\dagger$
# we can rotate $M_l M_l^\dagger$ by means of
U1 = Matrix(
    [
        [S(1)/2, sqrt(3)/2, 0],
        [-sqrt(3)/2, S(1)/2, 0],
        [0, 0, 1]
    ]
)
# and the structure of obtained is

UMMU = simplify(U1.T*MlMlD*U1)

sol_mul45_det = solve(Eq(Ml_min.det().subs(sols_mu12_lamb).simplify(), me*mmu*mtau), mul[4]*mul[5], dict=True)[0]

sol_mu3_tr = solve(Eq(Ml_min.trace(), me + mmu + mtau), mul[3], dict=True)[0]

UMMU_mls = simplify((U1.T*MlMlD_mls*U1).expand())

# in both cases `UMMU` and `UMMU_mls`. As a consecuence we can rewrite `Ml_tilde` and `Ml_tilde_mls` as

Aa, Bb, Ff = symbols('A, B, F', real=True)
Ccc = symbols('C')

Ml2_A = Matrix(
    [
        [Aa, 0, 0],
        [0, Bb, Ccc],
        [0, conjugate(Ccc), Ff]
    ]
)
Ml2_A


# %% [markdown]
# But this matrix is block diagonal, then, the problem of finding the matrix which diagonalize it, it is reduced 
# to the proble of diagobaliza the matrix
ml2_A = Matrix(
    [
        [Bb, Ccc],
        [conjugate(Ccc), Ff]
    ]
)
# ### Diagonalize `ml2_A`
# For this propose we compare the invariants of both matrices
ml2_m = Matrix(
    [
        [mmu**2, 0],
        [0, mtau**2]
    ]
)

tr_ml2_A, tr_ml2_m = trace(ml2_A), trace(ml2_m)
ec_trace = Eq( tr_ml2_m,  tr_ml2_A)

xi_ml2_A, xi_ml2_m = xi(ml2_A), xi(ml2_m)
ec_xi = Eq(xi_ml2_m.expand().simplify(),  xi_ml2_A.simplify())

det_ml2_A, det_ml2_m = det(ml2_A), det(ml2_m)
ec_det = Eq( det_ml2_m,  det_ml2_A.simplify())

ec_BF = solve(ec_xi, Ccc*conjugate(Ccc), dict=True)[0]

solB = solve(ec_trace, Bb, dict=True)[0]

ec_F = Eq(xi_ml2_A.simplify().subs(solB).expand().simplify(),  xi_ml2_m.simplify())

solF1, solF2 = solve(ec_F, Ff, dict=True)

MM = Ml2_A.subs(solB).subs(Aa,me**2).subs(solF2)

# by simplicity we define

g = -4*Ccc*conjugate(Ccc) + mmu**4 - 2*mmu**2*mtau**2 + mtau**4
gmutau = symbols(r'g_{\mu\tau}', positive=True) 
MM2 = MM.subs(g, gmutau**2)

# in polar form for $C$
c1 = symbols('c_1', positive=True)
phi = symbols(r'\phi', real=True)
c_exp = c1*exp(I*phi)
MM2c = MM2.subs(Ccc, c_exp)

# then to diagonalize the matrix, we use the method presented in [A tale of three neutrino diagonalization](https://arxiv.org/abs/2009.03990v3)

from diagonalization_hermitian2x2 import HermitianMatrix2x2

H = HermitianMatrix2x2(
    [
        [MM2c[1,1], MM2c[1,2]],
        [MM2c[2,1], MM2c[2,2]]
    ]
)
U, DaggerU = H.unitary_transformation()
#
# UU = DaggerU*U
#
# correctly $U$ is unitary. Then `H` is diagonalized  by $U$.
# UHU = DaggerU*H*U


Cmutau = mmu**4 - 2*mmu**2*mtau**2 + mtau**4
# with the following simplifications

#for i in range(2):
#    for j in range(2):
#        print(f'the component {i,j} of UHU is:')
#        UHU[i, j].simplify().subs(
#            gmutau**2, g.subs(Cmutau, Cmutau.factor()).subs(Ccc, c1*exp(I*phi))
#                         ).subs(mmu - mtau, m_mu_tau).simplify().subs(
#                             m_mu_tau, mmu - mtau).simplify()

# ## Diagonalizing `Ml2_A` 
# Coming back to the case of the $3 \times 3$ matrix `Ml2_A`, we define,  the matrix `P` and `P_dagger`

P = Matrix(
    [
        [1, 0, 0],
        [0, U[0, 0], U[0, 1]],
        [0, U[1, 0], U[1, 1]]
    ]
)
P_dagger  = Matrix(
    [
        [1, 0, 0],
        [0, DaggerU[0, 0], DaggerU[0, 1]],
        [0, DaggerU[1, 0], DaggerU[1, 1]]
    ]
)

#PP = P_dagger*P
# As a intermediate step, we define useful simplifications
def simplify_matrix(M):
    for i in range(3):
        for j in range(3):
            M[i,j] = M[i,j].subs(gmutau**2, g.subs(Cmutau, Cmutau.factor()).subs(Ccc, c1*exp(I*phi))
                            ).subs(mmu - mtau, m_mu_tau).simplify().subs(m_mu_tau, mmu - mtau
                                                                                    ).simplify()

#simplify_matrix(PP)

# And then, `P` is an unitary matrix correctly
# PP

# This matrix must diagonalize to `MM2c`

PMMP = P_dagger*MM2c*P
#simplify_matrix(PMMP)

# %%

# ## Recover $M_l M_l^\dagger$
# we know that 
# $$M_\ell M_\ell^\dagger = K_\ell U \hat{M}_\ell^2 U^\dagger K_\ell^\dagger$$

MlMl_m = Kl*U1*P*PMMP*P_dagger*Dagger(U1)*Dagger(Kl)
MlMl_m

#simplify_matrix(MlMl_m)

# then the rotations matrix that diagonaliza  the matrix $M_\ell M_\ell^\dagger$ is given by
Ql_dagger = P_dagger*Dagger(U1)*Dagger(Kl)
Ql = Kl*U1*P

Ql = Ql.subs(
    gmutau**2 + 4*c1**2, (mmu - mtau)**2*(mmu + mtau)**2
).applyfunc(lambda x:x.subs(mmu - mtau, m_mu_tau).simplify().subs(
    m_mu_tau, mmu - mtau
))

Ql_dagger = Ql_dagger.subs(
    gmutau**2 + 4*c1**2, (mmu - mtau)**2*(mmu + mtau)**2
).applyfunc(lambda x:x.subs(mmu - mtau, m_mu_tau).simplify().subs(
    m_mu_tau, mmu - mtau
))
#QQ = Ql_dagger*Ql
#simplify_matrix(QQ)
#QQ

#QMMQ = Ql_dagger*MlMl_m*Ql
#simplify_matrix(QMMQ)
#QMMQ

# ## Reductions
QMQ = simplify(Ql_dagger*Ml_min_mls.subs(subs_mul_abs)*Ql)

ec_c1_g = Eq(g.subs(Ccc, c1*exp(I*phi)), gmutau**2)

sol_c1 = solve(ec_c1_g, c1**2, dict=True)[0]
sol_c1[c1**2] = sol_c1[c1**2].factor()

# we remember that $c = |c|e^{i \phi}$

fmutau = mmu**4 - 2*mmu**2*mtau**2 + mtau**4

fg_mutau1 =  gmutau - mmu**2 + mtau**2
fg_mutau1 = fg_mutau1.subs(gmutau**2, g.factor()).subs(Ccc, c1*exp(I*phi)).subs(sol_c1).subs(
    fmutau, fmutau.factor().subs(mmu - mtau, -m_tau_mu)
    ).subs(
        m_tau_mu, mtau - mmu
    )
# fg_mutau1
fg_mutau2 =  gmutau + mmu**2 - mtau**2
fg_mutau2 = fg_mutau2.subs(gmutau**2, g.factor()).subs(Ccc, c1*exp(I*phi)).subs(sol_c1).subs(
    fmutau, fmutau.factor().subs(mmu - mtau, -m_tau_mu)
    ).subs(
        m_tau_mu, mtau - mmu
    )
# fg_mutau2

# (fg_mutau1*fg_mutau2).simplify().subs(fmutau, fmutau.factor())

subs_gmutau_m = {
    (gmutau - mmu**2 + mtau**2)*(gmutau + mmu**2 - mtau**2):(fg_mutau1*fg_mutau2).simplify().subs(fmutau, fmutau.factor())
}
subs_gmutau_m

# %%
Ql_dagger_c1 = simplify(Ql_dagger.subs(sol_c1).subs(subs_gmutau_m).subs(mmu - mtau, - m_tau_mu).subs(m_tau_mu, mtau - mmu))
Ql_c1 = simplify(Ql.subs(sol_c1).subs(subs_gmutau_m).subs(mmu - mtau, - m_tau_mu).subs(m_tau_mu, mtau - mmu))

# %%
QQ_c1 = simplify(Ql_dagger_c1*Ql_c1)

QMQ_c1 = simplify(Ql_dagger_c1*Ml_min_mls.subs(subs_mul_abs)*Ql_c1)

exp_phi4 = mul[4]/Abs(mul[4])
exp_phi5 = mul[5]/Abs(mul[5])

# %%
QMQ_c1 = simplify(QMQ_c1)

QMQ_c1 = simplify(QMQ_c1.subs(subs_abs_mul))

mmutau_plus = Dummy(positive=True)
sqrt_c1 = symbols(r'\sqrt(c1)')

Ml_min_mls_c1 = Ml_min_mls.subs(subs_mul_abs).subs(sol_mu3[1]).subs(exp(I*phil[3]), exp_phi3.subs(sol_mu3[1])).expand().subs(
    {
        exp(I*phil[4]): exp_phi4 ,  # restore original value of phil[4]
        exp(I*phil[5]): exp_phi5
    }
).simplify()

QMQ_f = simplify(Ql_dagger_c1*Ml_min_mls_c1*Ql_c1)

# ## Rotating the Yukawas for each neutral doublet interactions
yl = {i:symbols(rf'y_{i}^\ell', real=True) for i in range(1,6)}

Y1W = Matrix(
    [
        [0, (S(1)/2)*yl[2], (1/(sqrt(2)))*yl[5]],
        [(S(1)/2)*yl[2], 0, 0],
        [(1/(sqrt(2)))*yl[4], 0, 0]
    ]
)

Y2W = Matrix(
    [
        [(S(1)/2)*yl[2], 0, 0],
        [0, -(S(1)/2)*yl[2], (1/(sqrt(2)))*yl[5]],
        [0, (1/(sqrt(2)))*yl[4], 0]
    ]
)

YSW = Matrix(
    [
        [(1/(sqrt(2)))*yl[1], 0, 0],
        [0, (1/(sqrt(2)))*yl[5], 0],
        [0, 0, yl[3]]
    ]
)

Y1W, Y2W, YSW

# %%
YW = Y1W + Y2W + YSW
YW

# %%
QYSWQ = Ql_dagger_c1*YSW*Ql_c1
QY1WQ = Ql_dagger_c1*Y1W*Ql_c1
QY2WQ = Ql_dagger_c1*Y2W*Ql_c1
QYWQ = Ql_dagger_c1*YW*Ql_c1


# %%
fmutau = mmu**4 - 2*mmu**2*mtau**2 + mtau**4

fmutau, fmutau.factor().subs(mmu - mtau, -m_tau_mu)

# %%
def simplify_matrix2(matrix):
    # matrix = simplify(matrix)
    lista = []
    for i in range(3):
        row = []
        for j in range(3):
            row.append(matrix[i,j].subs(gmutau**2, g.subs(Cmutau, Cmutau.factor()).subs(Ccc, c1*exp(I*phi))
                            ).subs(mmu - mtau, m_mu_tau).simplify().subs(m_mu_tau, mmu - mtau
                                                                                    ).simplify().subs(
                                                                                        fmutau, fmutau.factor()
                                                                                        ).subs(mmu - mtau, -m_tau_mu).simplify(
                                                                                        ).subs(
                                                                                        fmutau, fmutau.factor()
                                                                                        ).subs(mmu - mtau, -m_tau_mu).simplify(
                                                                                        ).subs(m_tau_mu, mtau - mmu).subs(sol_c1).factor(
                                                                                        ).subs(
                                                                                        fmutau, fmutau.factor()
                                                                                        ).subs(mmu - mtau, -m_tau_mu).simplify(
                                                                                        ).subs(m_tau_mu, mtau - mmu).subs(sol_c1).simplify()
            )
        lista.append(row)
    return Matrix(lista)

# %%
QYSWQ_s = simplify_matrix2(QYSWQ)

# %%

QY1WQ_s = simplify_matrix2(QY1WQ)
QY2WQ_s = simplify_matrix2(QY2WQ)

# QY1WQ_s.applyfunc(lambda x:x.collect([yl[2], yl[4]], factor))
# QY2WQ_s.applyfunc(lambda x:x.collect([yl[2], yl[4]], factor))
# QYSWQ_s.subs(subs_gmutau_m)

# %%
v1_s, v2_s, vs_s = symbols('v_1, v_2, v_s', positive=True)
subs_yl = {
    yl[1]: -(1/(sqrt(2)*vs_s))*mul[1],
    yl[2]: -(1/v2_s)*mul[2],
    yl[3]: -(1/(2*vs_s))*mul[3],
    yl[4]: -(1/(sqrt(2)*v2_s))*mul[4],
    yl[5]: -(1/(sqrt(2)*v2_s))*mul[5],
}
# subs_yl

# QY1WQ_s.applyfunc(lambda x:x.collect(yl.values(), factor)).subs(subs_yl).subs(subs_mul_abs)

# Y1W.subs(subs_yl).subs(subs_mul_abs).subs(sols_mu12_lamb).subs(exp(I*phil[2]), exp_phi2).applyfunc(lambda x: x.simplify())

# Ql_c1.subs(subs_gmutau_m)
# Ql_dagger_c1.subs(subs_gmutau_m)

yl15p = yl[1] + 3*yl[5]
yl15m = yl[5] - yl[1]
yl15p2 = yl15p.subs(subs_yl).subs(sols_mu12_lamb).simplify()

yl15m2 = yl15m.subs(subs_yl).subs(sols_mu12_lamb).simplify()

#
Y1W_m = Y1W.subs(subs_yl).subs(sols_mu12_lamb)
Y2W_m = Y2W.subs(subs_yl).subs(sols_mu12_lamb)
YSW_m = YSW.subs(subs_yl).subs(sols_mu12_lamb)

QY1Q = simplify(Ql_dagger_c1*Y1W_m*Ql_c1)
QY2Q = simplify(Ql_dagger_c1*Y2W_m*Ql_c1)
QYSQ = simplify(Ql_dagger_c1*YSW_m*Ql_c1)