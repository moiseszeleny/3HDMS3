"""
lfv_higgs_decays_S3.py
======================
Lepton Flavor Violating (LFV) Higgs Decays in the Three-Higgs-Doublet Model (3HDM)
with S_3 discrete symmetry.

Physics overview
----------------
The 3HDM with S_3 symmetry has three SU(2)_L doublets (H_1, H_2) forming an S_3
doublet, and a third doublet H_S that is an S_3 singlet.  The charged-lepton Yukawa
Lagrangian in the weak-eigenstate basis reads

    L_Y = l_L^bar [ Y_1 H_1^0 + Y_2 H_2^0 + Y_S H_S^0 ] l_R  + h.c.

where Y_{1,2,S} are 3x3 complex matrices constrained by S_3.

After electroweak symmetry breaking (EWSB):
  - The lepton sector is rotated to the mass basis by a unitary matrix Q_l:
        ~Y_i = Q_l^dag Y_i Q_l,   i = 1, 2, S
  - The neutral CP-even Higgs fields rotate to physical mass eigenstates via an
    orthogonal matrix R_alpha (derived by diagonalizing the 3x3 CP-even mass matrix):
        (H_1^0, H_2^0, H_S^0)^T = R_alpha (H_1, h_0, H_2)^T
    where h_0 is the SM-like Higgs at ~125 GeV, and H_1, H_2 are heavier states.

The effective Yukawa coupling of the k-th physical Higgs to the lepton mass-basis
fields is then:

    Y_eff^(k) = sum_{a=1,2,S} (R_alpha)_{a,k} ~Y_a

The off-diagonal entries (i != j) of Y_eff^(k) are LFV couplings.

The combined LFV partial decay width (massless lepton approximation) is:

    Gamma(h_k -> l_i l_j) = m_{h_k} / (8 pi) * (|Y_ij^(k)|^2 + |Y_ji^(k)|^2)

References
----------
* S_3-symmetric 3HDM Yukawa sector: see yukawa.py / lepton_mass_matrix_3_doblets.py
* Neutral Higgs rotation: see 3HDM_S3/higgs_eigenstates.ipynb and
  potential_S3_symmetry.py
* LFV Higgs decays: Phys. Rev. D 93 (2016) 075007, and related literature.

Usage
-----
    python lfv_higgs_decays_S3.py

The script prints symbolic results for each physical Higgs (h_0, H_1, H_2) and
defines a numerical evaluation function `compute_lfv_branching_ratios`.

Dependencies: sympy, lepton_mass_matrix_3_doblets.py, potential_S3_symmetry.py,
              parameters.py  (all in the same repo)
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  Imports and path setup
# ─────────────────────────────────────────────────────────────────────────────
import sys
import os

# Make both the repo root and the 3HDM_S3 sub-package importable regardless of
# the directory from which this script is run.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_HDM_DIR  = os.path.join(_THIS_DIR, "3HDM_S3")
for _p in [_THIS_DIR, _HDM_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sympy import (
    symbols, Symbol, Matrix,
    sqrt, sin, cos, Rational, S,
    simplify, factor, trigsimp, solve,
    Abs, pi, pprint,
)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Lepton mass basis — import pre-computed Yukawa matrices
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("Step 1: Loading lepton-sector Yukawa matrices in the mass basis")
print("        (this triggers all computations in lepton_mass_matrix_3_doblets.py)")
print("=" * 70)

from lepton_mass_matrix_3_doblets import (
    Ql_c1,         # Q_l: unitary matrix diagonalising M_l M_l^dag
    Ql_dagger_c1,  # Q_l^dag
    QY1Q,          # ~Y_1 = Q_l^dag Y_1 Q_l  (H_1 Yukawa in lepton mass basis)
    QY2Q,          # ~Y_2 = Q_l^dag Y_2 Q_l  (H_2 Yukawa in lepton mass basis)
    QYSQ,          # ~Y_S = Q_l^dag Y_S Q_l  (H_S Yukawa in lepton mass basis)
    me, mmu, mtau, # physical charged-lepton masses (positive SymPy symbols)
    v2_s, vs_s,    # VEV symbols: v_2 (SU(2) doublet), v_s (S_3 singlet)
)

print("Imported: Ql_c1, QY1Q, QY2Q, QYSQ, me, mmu, mtau, v2_s, vs_s\n")

# ─────────────────────────────────────────────────────────────────────────────
# 2.  Neutral CP-even Higgs rotation matrix  R_alpha
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("Step 2: Constructing the neutral Higgs rotation matrix R_alpha")
print("=" * 70)

alpha = symbols(r'\alpha', real=True)

# R_alpha diagonalises the 3x3 CP-even neutral mass matrix M via
#     R_alpha^T  M  R_alpha = diag(m_H1^2, m_h0^2, m_H2^2)
#
# It is obtained from the general orthogonal matrix R(gamma, delta) that
# block-diagonalises the potential mass matrix, evaluated at the S_3-symmetric
# minimum condition v_1 = sqrt(3) v_2  (equivalently rho = pi/3) with
# delta = rho = pi/3  and  gamma = 3*pi/2 + alpha.
#
# Index convention (matches the potential computation):
#   rows    -> interaction eigenstates: 0 = H_1^0, 1 = H_2^0, 2 = H_S^0
#   columns -> physical mass eigenstates: 0 = H_1 (heavy), 1 = h_0 (SM-like),
#                                         2 = H_2 (heavy)
R_alpha = Matrix([
    [ sqrt(3)*sin(alpha)/2,  Rational(-1, 2),  -sqrt(3)*cos(alpha)/2 ],
    [ sin(alpha)/2,          sqrt(3)/2,         -cos(alpha)/2         ],
    [ cos(alpha),            S(0),               sin(alpha)            ],
])

print("R_alpha (rows = interaction basis, cols = physical mass eigenstates):")
pprint(R_alpha)

# Verify R_alpha is orthogonal: R^T R = I
ortho_check = simplify(R_alpha.T * R_alpha)
is_identity  = ortho_check == Matrix.eye(3)
print(f"\nOrthogonality check R_alpha^T R_alpha = I: {is_identity}\n")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  Verify the diagonalisation angle alpha from the neutral potential
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("Step 3: Verifying tan(2 alpha) from the neutral Higgs mass matrix")
print("=" * 70)

from potential_S3_symmetry import neutral_mass_matrix   # 3x3 CP-even mass matrix
from parameters import v2, v3                           # VEV symbols used in potential

# Rotate the neutral mass matrix to the physical basis
RMSR = (R_alpha.T * neutral_mass_matrix * R_alpha).applyfunc(
    lambda x: x.expand().trigsimp()
)

# The off-diagonal (H_1, H_2) element — index (0, 2) — must vanish for
# R_alpha to be the correct diagonalisation matrix.  Solving for sin(2 alpha):
sin2alpha_sol = solve(RMSR[0, 2], sin(2*alpha), dict=True)[0]

tan2alpha_expr = (sin(2*alpha) / cos(2*alpha)).subs(sin2alpha_sol).factor()
print("tan(2 alpha) in terms of potential parameters and VEVs:")
pprint(tan2alpha_expr)
print()

# Diagonalised mass matrix (physical Higgs mass-squares on the diagonal)
RMSR_diag = RMSR.subs(sin2alpha_sol).applyfunc(lambda x: x.factor().trigsimp())
print("Diagonalised neutral mass matrix (diagonal entries = physical masses^2):")
print("  M[0,0] = m_H1^2,  M[1,1] = m_h0^2,  M[2,2] = m_H2^2")
pprint(RMSR_diag)
print()

# ─────────────────────────────────────────────────────────────────────────────
# 4.  Build LFV effective Yukawa matrices
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("Step 4: Building effective LFV Yukawa matrices for each physical Higgs")
print("=" * 70)

def build_lfv_yukawa(k):
    """
    Return the effective 3x3 Yukawa matrix Y_eff^(k) for the k-th physical
    neutral CP-even Higgs boson in the charged-lepton mass basis.

    The coupling of the k-th physical Higgs h_k to a lepton bilinear
    l_i^bar l_j is given by (Y_eff^(k))_{ij}.  Off-diagonal entries (i != j)
    are LFV.

    Derivation
    ----------
    Starting from the gauge-basis Yukawa Lagrangian

        L_Y ⊃ l_L^bar [ Y_1 h_1 + Y_2 h_2 + Y_S h_S ] l_R + h.c.

    and substituting:
      (a) the lepton rotation   ~Y_a = Q_l^dag Y_a Q_l
      (b) the Higgs rotation    h_a^int = sum_k (R_alpha)_{a,k} H_k^phys

    one finds:

        L_Y ⊃ sum_k H_k^phys  l^bar [ sum_a (R_alpha)_{a,k} ~Y_a ] l  + h.c.

    Hence:
        Y_eff^(k) = sum_{a in {1,2,S}} (R_alpha)_{a,k} ~Y_a

    Parameters
    ----------
    k : int
        Physical Higgs index — 0: H_1 (heavy), 1: h_0 (SM-like), 2: H_2 (heavy).

    Returns
    -------
    sympy.Matrix  (3x3)
    """
    # (R_alpha)_{0,k} multiplies ~Y_1  (H_1^0 doublet contribution)
    # (R_alpha)_{1,k} multiplies ~Y_2  (H_2^0 doublet contribution)
    # (R_alpha)_{2,k} multiplies ~Y_S  (H_S^0 singlet contribution)
    return R_alpha[0, k]*QY1Q + R_alpha[1, k]*QY2Q + R_alpha[2, k]*QYSQ


print("Building Y_eff for H_1 (k=0), h_0 (k=1), H_2 (k=2) ... ", end="", flush=True)
Y_H1 = build_lfv_yukawa(0)  # heavy Higgs H_1
Y_h0 = build_lfv_yukawa(1)  # SM-like Higgs h_0
Y_H2 = build_lfv_yukawa(2)  # heavy Higgs H_2
print("done.\n")

print("Simplifying Y_eff matrices (may take a few minutes) ... ", end="", flush=True)
Y_H1_s = simplify(Y_H1)
Y_h0_s = simplify(Y_h0)
Y_H2_s = simplify(Y_H2)
print("done.\n")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  Display LFV couplings
# ─────────────────────────────────────────────────────────────────────────────
# Lepton flavor index mapping: 0 = e, 1 = mu, 2 = tau
_LEPTON_NAMES  = {0: "e", 1: "mu", 2: "tau"}
_LFV_PAIRS     = [(1, 2), (0, 2), (0, 1)]  # (mu,tau), (e,tau), (e,mu)

def print_lfv_couplings(Y_simplified, higgs_name):
    """Print all six off-diagonal LFV entries of a simplified Y_eff matrix."""
    print(f"--- LFV couplings for {higgs_name} ---")
    for (i, j) in _LFV_PAIRS:
        ni, nj = _LEPTON_NAMES[i], _LEPTON_NAMES[j]
        print(f"  Y_{{{ni}{nj}}} ({higgs_name} -> {ni} {nj}bar):")
        pprint(Y_simplified[i, j])
        print(f"  Y_{{{nj}{ni}}} ({higgs_name} -> {nj} {ni}bar):")
        pprint(Y_simplified[j, i])
    print()

print("=" * 70)
print("Step 5: LFV Yukawa couplings")
print("=" * 70)
print_lfv_couplings(Y_h0_s, "h_0")
print_lfv_couplings(Y_H1_s, "H_1")
print_lfv_couplings(Y_H2_s, "H_2")

# ─────────────────────────────────────────────────────────────────────────────
# 6.  LFV partial decay widths  (massless lepton approximation)
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("Step 6: LFV partial decay widths")
print("=" * 70)

# Symbolic Higgs mass parameters
mh0_sym = Symbol(r'm_{h_0}', positive=True)
mH1_sym = Symbol(r'm_{H_1}', positive=True)
mH2_sym = Symbol(r'm_{H_2}', positive=True)


def decay_width_lfv(Y_matrix, m_higgs, i, j):
    """
    Combined LFV partial width for h_k -> l_i^+ l_j^- + l_i^- l_j^+.

    In the massless lepton approximation (valid when m_higgs >> m_lepton), the
    two-body partial width for a scalar-mediated decay is

        Gamma(h -> l_i^+ l_j^-) = m_h / (8 pi) |Y_{ij}|^2

    Summing both charge-conjugate final states:

        Gamma(h_k -> l_i l_j) = m_{h_k} / (8 pi) * (|Y_{ij}|^2 + |Y_{ji}|^2)

    Parameters
    ----------
    Y_matrix : sympy.Matrix  Effective Yukawa matrix in the lepton mass basis.
    m_higgs  : sympy symbol  Physical Higgs mass.
    i, j     : int           Lepton flavor indices (0=e, 1=mu, 2=tau), i < j.

    Returns
    -------
    sympy expression for the partial width (units: [m_higgs], i.e. GeV if m_higgs in GeV)
    """
    return m_higgs / (8 * pi) * (Abs(Y_matrix[i, j])**2 + Abs(Y_matrix[j, i])**2)


# --- h_0 partial widths ---
Gamma_h0_mutau = decay_width_lfv(Y_h0_s, mh0_sym, 1, 2)
Gamma_h0_etau  = decay_width_lfv(Y_h0_s, mh0_sym, 0, 2)
Gamma_h0_emu   = decay_width_lfv(Y_h0_s, mh0_sym, 0, 1)

# --- H_1 partial widths ---
Gamma_H1_mutau = decay_width_lfv(Y_H1_s, mH1_sym, 1, 2)
Gamma_H1_etau  = decay_width_lfv(Y_H1_s, mH1_sym, 0, 2)
Gamma_H1_emu   = decay_width_lfv(Y_H1_s, mH1_sym, 0, 1)

# --- H_2 partial widths ---
Gamma_H2_mutau = decay_width_lfv(Y_H2_s, mH2_sym, 1, 2)
Gamma_H2_etau  = decay_width_lfv(Y_H2_s, mH2_sym, 0, 2)
Gamma_H2_emu   = decay_width_lfv(Y_H2_s, mH2_sym, 0, 1)

print("Symbolic decay widths defined (use .subs({...}) to obtain numerics).\n")
print("Example: Gamma(h_0 -> mu tau)  (symbolic form):")
pprint(Gamma_h0_mutau)
print()

# ─────────────────────────────────────────────────────────────────────────────
# 7.  Numerical evaluation and branching ratios
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("Step 7: Numerical evaluation of branching ratios")
print("=" * 70)

# Experimental upper limits at 95% CL (CMS Run 2)
_EXP_LIMITS = {
    ("h_0", "mu", "tau"): 1.5e-3,
    ("h_0", "e",  "tau"): 2.2e-3,
    ("h_0", "e",  "mu" ): 6.1e-5,
}

# SM total width of h_0 at 125 GeV (used as denominator for BR)
_GAMMA_SM_TOTAL_GEV = 4.07e-3   # GeV


def compute_lfv_branching_ratios(alpha_val, theta_val, mu4_val, mu5_val, phi_val=0.0,
                                  mh0_val=125.0, mH1_val=300.0, mH2_val=400.0):
    """
    Compute LFV branching ratios for h_0, H_1, H_2 given numerical model parameters.

    VEV parametrisation (S_3-symmetric minimum, v_1 = sqrt(3) v_2):
        v   = 174 GeV  (v^2 = v_1^2 + v_2^2 + v_S^2, Fermi normalisation)
        v_2 = v * sin(theta) / 2       (from constraint v_1 = sqrt(3) v_2)
        v_S = v * cos(theta)
    where theta is the "VEV mixing angle" between the doublet and singlet VEVs.

    Free lepton-sector parameters (beyond the three charged-lepton masses):
        |mu_4^l|, |mu_5^l|   -- off-diagonal entries of the S_3-doublet Yukawa
        phi_val               -- relative CP phase between mu_4^l and mu_5^l
    These appear in QY1Q / QY2Q / QYSQ via the diagonalisation in
    lepton_mass_matrix_3_doblets.py.

    Parameters
    ----------
    alpha_val  : float   Neutral Higgs mixing angle alpha (radians).
    theta_val  : float   VEV ratio angle theta (radians).
    mu4_val    : float   |mu_4^l| lepton Yukawa parameter (GeV).
    mu5_val    : float   |mu_5^l| lepton Yukawa parameter (GeV).
    phi_val    : float   CP phase phi (radians), default 0.
    mh0_val    : float   m_{h_0}  (GeV), default 125.
    mH1_val    : float   m_{H_1}  (GeV), default 300.
    mH2_val    : float   m_{H_2}  (GeV), default 400.

    Returns
    -------
    dict  with keys "h_0/mu_tau", "h_0/e_tau", "h_0/e_mu",
                    "H_1/mu_tau", etc.   (branching ratios, dimensionless)
    """
    from sympy import N as sym_N, exp, I
    from lepton_mass_matrix_3_doblets import mul  # Yukawa parameter symbols

    # Physical constants
    v_EW = 174.0   # GeV
    v2_num = v_EW * sin(theta_val) / 2
    vs_num = v_EW * cos(theta_val)

    # Substitution dictionary
    subs = {
        alpha           : alpha_val,
        mh0_sym         : mh0_val,
        mH1_sym         : mH1_val,
        mH2_sym         : mH2_val,
        me              : 0.511e-3,
        mmu             : 0.10566,
        mtau            : 1.77686,
        v2_s            : float(v2_num),
        vs_s            : float(vs_num),
        mul[4]          : mu4_val * exp(I * phi_val),   # mu_4^l in polar form
        mul[5]          : mu5_val,                       # mu_5^l (real by convention)
    }

    results = {}
    widths_h0 = {
        "mu_tau": Gamma_h0_mutau,
        "e_tau" : Gamma_h0_etau,
        "e_mu"  : Gamma_h0_emu,
    }
    widths_H1 = {
        "mu_tau": Gamma_H1_mutau,
        "e_tau" : Gamma_H1_etau,
        "e_mu"  : Gamma_H1_emu,
    }
    widths_H2 = {
        "mu_tau": Gamma_H2_mutau,
        "e_tau" : Gamma_H2_etau,
        "e_mu"  : Gamma_H2_emu,
    }

    for label, width_expr in widths_h0.items():
        gamma_num = float(sym_N(width_expr.subs(subs)))
        results[f"h_0/{label}"] = gamma_num / _GAMMA_SM_TOTAL_GEV

    # For H_1 and H_2 we use the LFV width itself as a fraction of the mass
    # (total H_1/H_2 widths are model-dependent; return raw partial widths here)
    for label, width_expr in widths_H1.items():
        results[f"H_1/{label}_width_GeV"] = float(sym_N(width_expr.subs(subs)))
    for label, width_expr in widths_H2.items():
        results[f"H_2/{label}_width_GeV"] = float(sym_N(width_expr.subs(subs)))

    return results


# ── Print experimental limits for reference ──────────────────────────────────
print("Experimental LFV upper limits (95% CL, CMS Run 2):")
for (h, li, lj), lim in _EXP_LIMITS.items():
    print(f"  BR({h} -> {li} {lj}) < {lim:.1e}")
print()

print("Example numerical call:")
print("  compute_lfv_branching_ratios(alpha_val=0.3, theta_val=0.5,")
print("                               mu4_val=0.05, mu5_val=0.05)")
print("Uncomment the block below to run it.\n")

# Uncomment to run a sample numerical evaluation:
# example_result = compute_lfv_branching_ratios(
#     alpha_val=0.3, theta_val=0.5, mu4_val=0.05, mu5_val=0.05
# )
# print("Sample branching ratios:")
# for k, v in example_result.items():
#     print(f"  {k}: {v:.3e}")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  Summary
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("Summary of computed objects")
print("=" * 70)
print("""
Symbolic objects available after import / run:
  R_alpha          : 3x3 orthogonal Higgs rotation matrix (SymPy Matrix)
  Y_H1, Y_H1_s    : unsimplified / simplified Y_eff^(k=0) for H_1
  Y_h0, Y_h0_s    : unsimplified / simplified Y_eff^(k=1) for h_0
  Y_H2, Y_H2_s    : unsimplified / simplified Y_eff^(k=2) for H_2
  Gamma_h0_mutau  : symbolic partial width h_0 -> mu tau (+ c.c.)
  Gamma_h0_etau   : symbolic partial width h_0 -> e  tau (+ c.c.)
  Gamma_h0_emu    : symbolic partial width h_0 -> e  mu  (+ c.c.)
  Gamma_H1_*      : same for H_1
  Gamma_H2_*      : same for H_2

Numerical function:
  compute_lfv_branching_ratios(alpha_val, theta_val, mu4_val, mu5_val, ...)
    -> dict of BR(h_0 -> l_i l_j) and partial widths for H_1, H_2

Free model parameters controlling LFV rates:
  alpha            Neutral Higgs mixing angle  (from tan(2 alpha) formula)
  theta            VEV ratio angle  (v_2 / v_S = sin(theta)/2 / cos(theta))
  |mu_4^l|         Lepton-sector Yukawa coupling (off-diagonal, doublet)
  |mu_5^l|         Lepton-sector Yukawa coupling (off-diagonal, doublet)
  phi              Relative CP phase between mu_4^l and mu_5^l

Next steps:
  - Parameter scan over (alpha, theta, mu_4, mu_5, phi) to find regions
    consistent with BR(h_0 -> mu tau) < 1.5e-3 and BR(h_0 -> e tau) < 2.2e-3.
  - Include soft S_3-breaking effects (see higgs_eigenstates_soft_breaking.ipynb).
""")
