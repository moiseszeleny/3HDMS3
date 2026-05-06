"""
test_special_cases.py

Verify that Ql_mu and Ql_tau correctly diagonalize their associated
lepton mass matrices (μ₅ = 0 special cases).

Two checks per matrix:
  1. Unitarity:      Ql_dagger * Ql  ==  I₃
  2. Diagonalization: Ql_dagger * MlMlD * Ql  is diagonal
                      (off-diagonal elements vanish)

Run from the project root:
    python -m lepton_sector.test_special_cases
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sympy import simplify, eye, zeros

from lepton_sector.lepton_rotation_matrix import (
    Ql_mu, Ql_dagger_mu, MlMlD_mu,
    Ql_tau, Ql_dagger_tau, MlMlD_tau,
)


def check_unitarity(name, Ql, Ql_dag):
    print(f"\n--- Unitarity check: {name} ---")
    QQ = simplify(Ql_dag * Ql)
    diff = simplify(QQ - eye(3))
    if diff == zeros(3):
        print(f"  PASS: {name}† · {name} = I")
    else:
        print(f"  FAIL: {name}† · {name} ≠ I — non-zero elements:")
        for i in range(3):
            for j in range(3):
                val = simplify(diff[i, j])
                if val != 0:
                    print(f"    [{i},{j}] = {val}")
    return diff


def check_diagonalization(name, Ql_dag, MlMlD, Ql):
    print(f"\n--- Diagonalization check: {name}† · MlMlD · {name} ---")
    QMQ = simplify(Ql_dag * MlMlD * Ql)
    off_diag_zero = True
    for i in range(3):
        for j in range(3):
            if i != j:
                val = simplify(QMQ[i, j])
                if val != 0:
                    off_diag_zero = False
                    print(f"  FAIL: off-diagonal [{i},{j}] = {val}")
    if off_diag_zero:
        print("  PASS: all off-diagonal elements vanish")
        print("  Diagonal (eigenvalues):")
        for i in range(3):
            print(f"    [{i},{i}] = {simplify(QMQ[i, i])}")
    return QMQ


if __name__ == "__main__":
    print("=" * 60)
    print("Testing μ solution (sol_mu3[0], μ₅ = 0)")
    print("=" * 60)
    check_unitarity("Ql_mu", Ql_mu, Ql_dagger_mu)
    check_diagonalization("Ql_mu", Ql_dagger_mu, MlMlD_mu, Ql_mu)

    print("\n" + "=" * 60)
    print("Testing τ solution (sol_mu3[1], μ₅ = 0)")
    print("=" * 60)
    check_unitarity("Ql_tau", Ql_tau, Ql_dagger_tau)
    check_diagonalization("Ql_tau", Ql_dagger_tau, MlMlD_tau, Ql_tau)
