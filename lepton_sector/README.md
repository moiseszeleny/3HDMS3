# lepton_sector

Symbolic computation of the **lepton mass matrix diagonalization** in the Three Higgs Doublet Model (3HDM) with $S_3$ symmetry. Starting from the $\mu$-parameter Lagrangian, this package derives the unitary rotation matrix $Q_\ell$ that brings the lepton mass matrix to diagonal form, and applies it to the Yukawa coupling matrices for each neutral doublet.

All computations use SymPy for exact symbolic algebra.

## Package Structure

```
lepton_sector/
├── __init__.py                   # Re-exports key results
├── lepton_symbols.py             # All SymPy symbol/expression definitions
├── lepton_mass_parametrization.py # Solve μ params, phase factorization, Kl matrix
├── lepton_mass_squared.py        # Build MlMlD, U1 rotation, 2×2 block diagonalization
├── lepton_rotation_matrix.py     # Full 3×3 Ql, apply sol_c1 simplification
└── lepton_yukawa_rotation.py     # Yukawa matrices Y1W/Y2W/YSW, rotated to mass basis
```

### Dependency order

```
lepton_symbols.py
  └── lepton_mass_parametrization.py
        └── lepton_mass_squared.py
              └── lepton_rotation_matrix.py
                    └── lepton_yukawa_rotation.py
```

External dependencies (project root):
- `diagonalization_hermitian2x2.py` — symbolic 2×2 Hermitian diagonalization
- `matrix_tools/tools.py` — matrix sparsity utilities

## Usage

### As a package

```python
from lepton_sector import QY1Q, QY2Q, QYSQ, Ql_c1

# Rotated Yukawa for doublet 1 in the lepton mass basis
print(QY1Q)
```

### Running the end-to-end script

```bash
# from the project root
python run_lepton_diagonalization.py --verbose
```

### Importing individual modules

```python
from lepton_sector.lepton_symbols import mul, me, mmu, mtau
from lepton_sector.lepton_mass_parametrization import Ml_min_mls, sols_mu12_lamb, Kl
from lepton_sector.lepton_rotation_matrix import Ql_c1, Ql_dagger_c1, sol_c1
from lepton_sector.lepton_yukawa_rotation import QY1Q, QY2Q, QYSQ
```

## Key exported names

| Name | Source module | Description |
|---|---|---|
| `Ml_min_mls` | `lepton_mass_parametrization` | Mass matrix in lepton mass basis ($m_e, m_\mu, m_\tau$) |
| `sols_mu12_lamb` | `lepton_mass_parametrization` | Solutions for $\mu_1, \mu_2$ in terms of lepton masses |
| `sol_mu45` | `lepton_mass_parametrization` | Solution for $\mu_4 \mu_5$ from eigenvalue equation |
| `sol_mu3` | `lepton_mass_parametrization` | Two solutions for $\mu_3$ (special case $\mu_5 = 0$) |
| `Kl` | `lepton_mass_parametrization` | Phase matrix $K_\ell$ |
| `subs_mul_abs` | `lepton_mass_parametrization` | Substitution $\mu_i \to \|\mu_i\| e^{i\phi_i}$ |
| `Ql_c1` | `lepton_rotation_matrix` | Final unitary rotation matrix $Q_\ell$ |
| `Ql_dagger_c1` | `lepton_rotation_matrix` | $Q_\ell^\dagger$ |
| `sol_c1` | `lepton_rotation_matrix` | Solution for $c_1^2$ in terms of $g_{\mu\tau}$ |
| `subs_gmutau_m` | `lepton_rotation_matrix` | Substitution for $g_{\mu\tau}$ product factors |
| `QY1Q` | `lepton_yukawa_rotation` | $Q_\ell^\dagger Y_1 Q_\ell$ in lepton mass basis |
| `QY2Q` | `lepton_yukawa_rotation` | $Q_\ell^\dagger Y_2 Q_\ell$ |
| `QYSQ` | `lepton_yukawa_rotation` | $Q_\ell^\dagger Y_S Q_\ell$ |
| `Y1W_m`, `Y2W_m`, `YSW_m` | `lepton_yukawa_rotation` | Yukawa matrices with $\mu$-parameter substitution |
| `xi` | `lepton_mass_parametrization` | Quadratic invariant $\xi(M) = \frac{1}{2}[\text{Tr}(M^2) - (\text{Tr}\, M)^2]$ |
| `simplify_matrix2` | `lepton_yukawa_rotation` | Element-wise simplification helper for 3×3 matrices |

## Physics Overview

The computation follows this pipeline:

1. **Symbol definitions** (`lepton_symbols.py`): $\mu_i^\ell$ parameters, lepton masses $m_e, m_\mu, m_\tau$, phase symbols $\phi_i^\ell$, auxiliary symbols $g_{\mu\tau}$, $c_1$.

2. **Mass matrix parametrization** (`lepton_mass_parametrization.py`): The lepton mass matrix $M_\ell$ is written under the $S_3$ minimum condition. Its eigenvalues fix $\mu_1, \mu_2$ in terms of the physical masses. The matrix is rewritten in polar form with a phase matrix $K_\ell$ factored out to produce $\tilde{M}_\ell = K_\ell^{-1} M_\ell$.

3. **$M_\ell M_\ell^\dagger$ analysis** (`lepton_mass_squared.py`): The Hermitian matrix $M_\ell M_\ell^\dagger$ is rotated by a fixed $U_1$ (30°-60°-90°) matrix to reveal block-diagonal structure. The 2×2 block is diagonalized using the method of [arXiv:2009.03990](https://arxiv.org/abs/2009.03990v3), giving rotation matrices $P$ and $P^\dagger$.

4. **Full rotation matrix** (`lepton_rotation_matrix.py`): The complete unitary rotation $Q_\ell = K_\ell U_1 P$ is assembled and simplified by substituting the solution for $c_1^2$ and the $g_{\mu\tau}$ factorization. The final $Q_\ell^{c_1}$ satisfies $(Q_\ell^{c_1})^\dagger M_\ell M_\ell^\dagger Q_\ell^{c_1} = \text{diag}(m_e^2, m_\mu^2, m_\tau^2)$.

5. **Yukawa rotation** (`lepton_yukawa_rotation.py`): The three neutral Yukawa matrices $Y_1^W$, $Y_2^W$, $Y_S^W$ (in the weak basis) are rotated to the lepton mass basis via $\hat{Y}_i = (Q_\ell^{c_1})^\dagger Y_i^W Q_\ell^{c_1}$.

## Note on computation time

All module-level code runs at import time (heavy symbolic algebra). Importing the full package — especially `lepton_rotation_matrix` and `lepton_yukawa_rotation` — takes several minutes due to SymPy simplifications. Import `lepton_symbols` alone if you only need symbol definitions.
