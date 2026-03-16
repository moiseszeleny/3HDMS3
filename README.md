# 3HDM-S3

Symbolic computation toolkit for the **Three Higgs Doublet Model (3HDM) with S3 symmetry**. The project provides analytical tools for constructing scalar potentials, Yukawa sectors, and mass matrices within this beyond-Standard-Model framework, using SymPy for exact symbolic algebra.

## Project Structure

```
3HDMS3/
├── 3HDM_S3/                          # Core model package
│   ├── parameters.py                 # Model parameters (mu, v, y couplings, ...)
│   ├── particles.py                  # Field definitions
│   ├── potential_S3_symmetry.py      # Scalar potential with exact S3 symmetry
│   ├── potential_S3_symmetry_soft_breaking.py  # Potential with soft S3 breaking
│   ├── yukawa.py                     # Yukawa sector
│   ├── symbolic_tools.py             # Matrix algebra and diagonalization helpers
│   ├── diagonalize_mass_matrix_S3.py # Mass matrix diagonalization workflow
│   ├── test_s3_tensor_products.py    # S3 tensor product validation script
│   └── verify_singlet.py             # Singlet sector verification
├── matrix_tools/                     # Standalone matrix utilities
│   └── tools.py
├── diagonalization_hermitian2x2.py   # Symbolic 2×2 Hermitian diagonalization
├── eigenvectors3x3_general.py        # General 3×3 eigenvector computation
├── lepton_mass_matrix_3_doblets.py   # Lepton mass matrix with 3 doublets
├── Caso_3Dobletes_clear.ipynb        # 3-doublet case derivations
├── Caso_3Dobletes_clear2.ipynb
├── Caso_4Dobletes.ipynb              # 4-doublet case derivations
└── Rotating into mass basis.ipynb    # Basis rotation to mass eigenstates
```

## Requirements

- Python 3
- [SymPy](https://www.sympy.org/) — symbolic mathematics
- [Jupyter](https://jupyter.org/) — notebook workflows

Install dependencies:

```bash
pip install sympy jupyter
```

## Usage

### Running scripts

```bash
# Root-level utilities
python eigenvectors3x3_general.py
python lepton_mass_matrix_3_doblets.py

# Core model scripts (run from within 3HDM_S3/)
cd 3HDM_S3
python diagonalize_mass_matrix_S3.py --verbose
python test_s3_tensor_products.py
python verify_singlet.py
```

### Notebooks

```bash
jupyter lab
```

Key notebooks:
- `Caso_3Dobletes_clear.ipynb` — main 3-doublet case derivations
- `Rotating into mass basis.ipynb` — Higgs basis rotation
- `3HDM_S3/Yukawa_S3.ipynb` — Yukawa sector with S3
- `3HDM_S3/S3_symmetry_tutorial.ipynb` — S3 group theory primer

## Physics Overview

The model extends the Standard Model scalar sector to three Higgs doublets $(\Phi_1, \Phi_2, \Phi_3)$ transforming under the discrete symmetry group $S_3$ (the permutation group of three objects). The codebase covers:

- **Scalar potential**: construction under exact and softly broken $S_3$
- **Yukawa couplings**: lepton and quark mass matrices consistent with $S_3$ tensor products
- **Mass matrix diagonalization**: symbolic computation of mass eigenstates and mixing matrices
- **S3 tensor products**: verification of representation decompositions $(1, 1', 2)$
