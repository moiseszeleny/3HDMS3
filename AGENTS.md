# Project Guidelines

## Code Style
- Use Python 3 and keep symbolic math code SymPy-first, matching existing modules.
- Preserve physics-oriented naming (for example: mu1, v1, y_u1, UMMU) unless a rename is required for correctness.
- Prefer small, explicit helper functions for matrix operations; follow patterns in 3HDM_S3/symbolic_tools.py.
- Avoid adding heavyweight computations at import time in new modules; place expensive work under functions or script entry points.

## Architecture
- Primary model code lives in 3HDM_S3:
  - parameters/fields: parameters.py, particles.py
  - potentials: potential_S3_symmetry.py, potential_S3_symmetry_soft_breaking.py
  - Yukawa sector: yukawa.py
  - symbolic helpers and diagonalization flow: symbolic_tools.py, diagonalize_mass_matrix_S3.py
- Root-level Python files are mostly standalone symbolic experiments/utilities.
- Notebooks are first-class artifacts for derivations and verification; keep script and notebook math conventions aligned.

## Build and Test
- Environment: Python 3 with SymPy; Jupyter is required for notebook workflows.
- Common script runs:
  - python eigenvectors3x3_general.py
  - python lepton_mass_matrix_3_doblets.py
- 3HDM_S3 scripts rely on local absolute imports, so run from that folder unless imports are refactored:
  - cd 3HDM_S3 && python diagonalize_mass_matrix_S3.py --verbose
  - cd 3HDM_S3 && python test_s3_tensor_products.py
  - cd 3HDM_S3 && python verify_singlet.py
- Notebook workflow:
  - jupyter lab
- There is no configured pytest/unittest suite or CI task in this workspace; validation is mainly script/notebook driven.

## Conventions
- Treat test_s3_tensor_products.py as a validation script (print/diagnostic style), not a pytest file.
- Be careful with import-path assumptions when moving files between root and 3HDM_S3.
- For changes in symbolic formulas, verify both algebraic outputs and derived mass-matrix behavior before finalizing.
- Keep generated or backup artifacts out of core module paths; place exploratory work in notebooks or dedicated experiment files.
