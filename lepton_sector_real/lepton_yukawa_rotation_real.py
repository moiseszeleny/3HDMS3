from sympy import Matrix, sqrt, S, symbols

from lepton_sector.lepton_symbols import mul, me, mmu, mtau, v2_s, vs_s
from lepton_sector.lepton_mass_parametrization import sols_mu12_lamb
from .lepton_rotation_real import mu4_sol


# Yukawa coupling symbols (real; same naming as lepton_sector/lepton_yukawa_rotation.py)
yl = {i: symbols(rf'y_{i}^\ell', real=True) for i in range(1, 6)}

# --- Yukawa matrices in the weak eigenstate basis (S₃-constrained structure) ---

Y1W = Matrix([
    [0,                   S(1)/2 * yl[2],    (1/sqrt(2)) * yl[5]],
    [S(1)/2 * yl[2],      0,                 0                  ],
    [(1/sqrt(2)) * yl[4], 0,                 0                  ],
])

Y2W = Matrix([
    [S(1)/2 * yl[2],        0,                  0                  ],
    [0,                    -S(1)/2 * yl[2],      (1/sqrt(2)) * yl[5]],
    [0,                     (1/sqrt(2)) * yl[4], 0                  ],
])

YSW = Matrix([
    [(1/sqrt(2)) * yl[1], 0,                   0      ],
    [0,                   (1/sqrt(2)) * yl[5],  0      ],
    [0,                   0,                    yl[3]  ],
])

# --- Substitution: Yukawa couplings → μ parameters ---

subs_yl = {
    yl[1]: -(1/(sqrt(2)*vs_s)) * mul[1],
    yl[2]: -(1/v2_s) * mul[2],
    yl[3]: -(1/(2*vs_s)) * mul[3],
    yl[4]: -(1/(sqrt(2)*v2_s)) * mul[4],
    yl[5]: -(1/(sqrt(2)*v2_s)) * mul[5],
}

# --- Yukawa matrices in μ-parameter form (μ₁, μ₂ expressed via sols_mu12_lamb) ---

Y1W_m = Y1W.subs(subs_yl).subs(sols_mu12_lamb)
Y2W_m = Y2W.subs(subs_yl).subs(sols_mu12_lamb)
YSW_m = YSW.subs(subs_yl).subs(sols_mu12_lamb)

# --- Apply μ₅ = μ₄ constraint (real-orthogonal case, CP conservation) ---
# Free symbolic parameters remaining: mul[3] (in YSW), mul[4] (in Y1W, Y2W, YSW),
# masses me/mmu/mtau, VEVs v2_s/vs_s.

Y1W_m_real = Y1W_m.subs(mul[5], mul[4])
Y2W_m_real = Y2W_m.subs(mul[5], mul[4])
YSW_m_real = YSW_m.subs(mul[5], mul[4])

# --- Apply μ₄ = mu4_sol[1] (positive branch: μ₄² = −(μ₃−mμ)(μ₃−mτ)/4) ---
# After this substitution the only free lepton parameter is mul[3].

Y1W_mr = Y1W_m_real.subs(mul[4], mu4_sol[1])
Y2W_mr = Y2W_m_real.subs(mul[4], mu4_sol[1])
YSW_mr = YSW_m_real.subs(mul[4], mu4_sol[1])
