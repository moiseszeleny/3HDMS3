"""
diagonalize_mass_matrix_S3.py

Diagonalizes the up-quark mass matrix in an S3-symmetric 3HDM model using symbolic computation.
"""

# Imports
import logging
from sympy import sqrt, Matrix, S, factor, symbols, solve
from parameters import v1, v2, y_u1, y_u2, y_u4, y_u5, m_u1, m_u2, m_u3
from yukawa import up_quark_mass_matrix, down_quark_mass_matrix, lepton_mass_matrix

# Configure logging (default to WARNING, can be set to INFO by verbose param)
logging.basicConfig(level=logging.WARNING, format='%(levelname)s:%(message)s')
logger = logging.getLogger(__name__)

# --- S3 rotation matrix ---
X = Matrix(
    [
        [S(1)/2, -sqrt(3)/2, 0],
        [sqrt(3)/2, S(1)/2, 0],
        [0, 0, 1]
    ]
)

def transform_mass_matrix(M, v1_val, x_val, verbose=False):
    """Apply S3 rotation and substitute v1 = x, as an example, 
    in the case of exact S3 symmetry, v1=sqrt(3)*v2."""
    if verbose:
        logger.setLevel(logging.INFO)
        logger.info("Transforming mass matrix with S3 rotation and substituting v1.")
    else:
        logger.setLevel(logging.WARNING)
    M_trans = X * M * X.T
    return M_trans.subs(v1_val, x_val).applyfunc(factor)

# --- Main symbolic diagonalization ---
def diagonalize_fermion_mass_matrix(mass_matrix, masses, yukawas, verbose=False):
    if verbose:
        logger.setLevel(logging.INFO)
    else:
        logger.setLevel(logging.WARNING)
    logger.info("Starting diagonalization of mass matrix.")
    M = transform_mass_matrix(mass_matrix, v1, sqrt(3)*v2, verbose=verbose)
    logger.info(f"Transformed mass matrix (M):\n{M}")
    M2x2 = M[1:, 1:]
    logger.info(f"Extracted 2x2 submatrix (M2x2):\n{M2x2}")

    # Solve for Yukawa couplings
    m = masses
    y1, y2, y4, y5 = yukawas
    try:
        logger.info("Solving for y1.")
        y1sol = solve(M[0,0] - m[0], y1, dict=True)[0]
        logger.info(f"y1 solution: {y1sol}")
        logger.info("Solving for y2.")
        y2sol = solve(M2x2.subs(y1sol).applyfunc(factor).trace() - (m[1] + m[2]), y2, dict=True)[0]
        logger.info(f"y2 solution: {y2sol}")
        logger.info("Solving for y4.")
        y4sol = solve(M2x2.subs(y1sol).subs(y2sol).applyfunc(factor).det() - m[1]*m[2], y4, dict=True)[0]
        logger.info(f"y4 solution: {y4sol}")
    except Exception as e:
        logger.error(f"Error solving for Yukawa couplings: {e}")
        return None

    M2x2_mi = M2x2.subs(y1sol).subs(y2sol).subs(y4sol).applyfunc(factor)
    logger.info(f"M2x2 after substitutions (M2x2_mi):\n{M2x2_mi}")
    M2x2_mi_M2x2_mi_T = M2x2_mi * M2x2_mi.T
    logger.info(f"M2x2_mi * M2x2_mi.T (M2x2_mi_M2x2_mi_T):\n{M2x2_mi_M2x2_mi_T}")

    try:
        logger.info("Solving for y5 squared.")
        y5sol = solve(M2x2_mi_M2x2_mi_T.trace() - (m[1]**2 + m[2]**2), y5**2, dict=True)[0]
        logger.info(f"y5^2 solution: {y5sol}")
        logger.info("Solving for y5.")
        y5sol = solve(M2x2_mi_M2x2_mi_T.trace() - (m[1]**2 + m[2]**2), y5, dict=True)[0]
        y5sol[y5] = y5sol[y5].factor(deep=True)
        y5sol = {**y5sol, **y5sol}
        logger.info(f"y5 solution: {y5sol}")
    except Exception as e:
        logger.error(f"Error solving for y5: {e}")
        return None

    M_mi = (X.T * M.subs(y1sol).subs(y2sol).subs(y4sol).subs(y5sol) * X).applyfunc(factor)
    logger.info(f"Final mass matrix after all substitutions (M_mi):\n{M_mi}")
    try:
        logger.info("Diagonalizing the final mass matrix.")
        Pu, Du = M_mi.diagonalize()
        logger.info(f"Diagonalization matrices:\nP = {Pu}\nD = {Du}")
    except Exception as e:
        logger.error(f"Error diagonalizing mass matrix: {e}")
        return None

    return {
        'Yukawa solutions': (y1sol, y2sol, y4sol, y5sol),
        'M_mi': M_mi,
        'Diagonalization': (Pu, Du)
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Diagonalize up-quark mass matrix with optional verbose logging.")
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging output')
    args = parser.parse_args()
    results = diagonalize_fermion_mass_matrix(up_quark_mass_matrix, (m_u1, m_u2, m_u3), (y_u1, y_u2, y_u4, y_u5), verbose=args.verbose)
    if results:
        print("Diagonalized mass matrix (M_mi):\n", results['M_mi'])
        print("\nDiagonalization matrices (P, D):\n", results['Diagonalization'])
        print("\nYukawa solutions:")
        for sol in results['Yukawa solutions']:
            print(sol)