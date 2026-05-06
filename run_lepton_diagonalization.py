"""
run_lepton_diagonalization.py

End-to-end runner for lepton mass matrix diagonalization in the 3-doublet model.

Usage:
    python run_lepton_diagonalization.py [--verbose]
"""

import argparse
import sys
import os

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from lepton_sector import (
    Ml_min_mls, Kl, Mltilde_mls,
    Ql_c1, Ql_dagger_c1, sol_c1, subs_gmutau_m,
    QY1Q, QY2Q, QYSQ,
)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Lepton mass matrix diagonalization')
    parser.add_argument('--verbose', action='store_true', help='Print key results')
    args = parser.parse_args()

    if args.verbose:
        from sympy import pprint
        print('\n=== Lepton mass matrix (lepton mass parametrization) ===')
        pprint(Ml_min_mls)
        print('\n=== Lepton mass rotation matrix Ql ===')
        pprint(Ql_c1)
        print('\n=== Rotated Yukawa Y1W ===')
        pprint(QY1Q)
        print('\n=== Rotated Yukawa Y2W ===')
        pprint(QY2Q)
        print('\n=== Rotated Yukawa YSW ===')
        pprint(QYSQ)
    else:
        print('Lepton diagonalization complete. Run with --verbose to print results.')
