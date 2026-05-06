from sympy import (
    symbols, Matrix, sqrt, sin, cos, exp, I, arg, Abs, Dummy,
    simplify, conjugate, S, trace, det, Eq, solve, factor, pi
)
from sympy.physics.quantum import Dagger

mul = {i: symbols(fr'\mu_{i}^\ell') for i in range(1, 9)}

Ml = Matrix([
    [mul[1] + mul[2], mul[6], mul[8]],
    [mul[6], mul[1] - mul[2], mul[5]],
    [mul[7], mul[4], mul[3]]
])

cond_min = {
    mul[6]: sqrt(3) * mul[2],
    mul[7]: sqrt(3) * mul[4],
    mul[8]: sqrt(3) * mul[5]
}

Yul = {i: symbols(fr'Y_{i}^l') for i in range(1, 6)}

th, phi = symbols(r'\theta, \phi', real=True)
v = symbols('v', nonnegative=True)
vs = v * cos(th)
v1 = v * sin(th) * cos(phi)
v2 = v * sin(th) * sin(phi)

mul_yuk = {
    mul[1]: -sqrt(2) * Yul[1] * vs,
    mul[4]: -sqrt(2) * Yul[4] * v2,
    mul[7]: -sqrt(2) * Yul[4] * v1,
    mul[2]: -Yul[2] * v2,
    mul[5]: -sqrt(2) * Yul[5] * v2,
    mul[8]: -sqrt(2) * Yul[5] * v1,
    mul[3]: -2 * Yul[3] * vs,
    mul[6]: -Yul[2] * v1
}

Ml_min = Ml.subs(cond_min)

me, mmu, mtau = symbols(r'm_e, m_\mu, m_\tau', positive=True)
Ml_diag = Matrix([
    [me, 0, 0],
    [0, mmu, 0],
    [0, 0, mtau]
])

# Dummy sign symbols: mmu - mtau < 0, mtau - mmu > 0
m_mu_tau = Dummy(negative=True)
m_tau_mu = Dummy(positive=True)

phil = {i: symbols(fr'\phi_{i}^l', real=True) for i in range(1, 6)}

dl12, dl52, dl34 = symbols(r'\delta_{12}, \delta_{52}, \delta_{34}', real=True)

Aa, Bb, Ff = symbols('A, B, F', real=True)
Ccc = symbols('C')

gmutau = symbols(r'g_{\mu\tau}', positive=True)
c1 = symbols('c_1', positive=True)
g45 = symbols('g_{45}', positive=True)

Cmutau = mmu**4 - 2*mmu**2*mtau**2 + mtau**4
fmutau = mmu**4 - 2*mmu**2*mtau**2 + mtau**4
g = -4*Ccc*conjugate(Ccc) + mmu**4 - 2*mmu**2*mtau**2 + mtau**4

v1_s, v2_s, vs_s = symbols('v_1, v_2, v_s', positive=True)
