# Quick verification using sympy directly in a simpler way
import sympy as sp
from sympy import symbols, Matrix, sqrt, simplify, Rational as R

# S3 generators
rho_a = Matrix([[-R(1,2), sqrt(3)/2], [-sqrt(3)/2, -R(1,2)]])
rho_b = Matrix([[R(1,2), sqrt(3)/2], [sqrt(3)/2, -R(1,2)]])

# Generic doublets
psi1, psi2, phi1, phi2 = symbols('psi_1 psi_2 phi_1 phi_2')
psi_vec = Matrix([psi1, psi2])
phi_vec = Matrix([phi1, phi2])

print("Testing both candidates for singlet 1:\n")

# Candidate A: psi1*phi1 + psi2*phi2
print("="*60)
print("Candidate A: ψ₁φ₁ + ψ₂φ₂")
print("="*60)
cand_A = psi1*phi1 + psi2*phi2
psi_a = rho_a * psi_vec
phi_a = rho_a * phi_vec
cand_A_trans = psi_a[0]*phi_a[0] + psi_a[1]*phi_a[1]
cand_A_trans_simp = simplify(cand_A_trans)
print(f"Original:     {cand_A}")
print(f"Transformed:  {cand_A_trans_simp}")
print(f"Equal? {simplify(cand_A_trans_simp - cand_A) == 0}")

# Candidate B: psi1*phi2 + psi2*phi1  
print("\n" + "="*60)
print("Candidate B: ψ₁φ₂ + ψ₂φ₁")
print("="*60)
cand_B = psi1*phi2 + psi2*phi1
cand_B_trans = psi_a[0]*phi_a[1] + psi_a[1]*phi_a[0]
cand_B_trans_simp = simplify(cand_B_trans)
print(f"Original:     {cand_B}")
print(f"Transformed:  {cand_B_trans_simp}")
print(f"Equal? {simplify(cand_B_trans_simp - cand_B) == 0}")

# Expand the transformed versions to see what's happening
print("\n" + "="*60)
print("Detailed expansion:")
print("="*60)
print("\nFor Candidate A (ψ₁φ₁ + ψ₂φ₂):")
print(f"  ψ → ρ(a)ψ = {psi_a}")
print(f"  φ → ρ(a)φ = {phi_a}")
print(f"  Product expansion:")
expanded_A = sp.expand(cand_A_trans)
print(f"  {expanded_A}")
print(f"  Simplified: {cand_A_trans_simp}")

print("\nFor Candidate B (ψ₁φ₂ + ψ₂φ₁):")
expanded_B = sp.expand(cand_B_trans)
print(f"  Product expansion:")
print(f"  {expanded_B}")
print(f"  Simplified: {cand_B_trans_simp}")
