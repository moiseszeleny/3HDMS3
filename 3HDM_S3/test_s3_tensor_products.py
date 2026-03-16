"""
Test script to verify the correct S3 tensor product decomposition
"""
from sympy import symbols, Matrix, sqrt, simplify, Rational as R

# Define the generator matrices for S3 doublet representation
rho_a = Matrix([
    [-R(1,2),  sqrt(3)/2],
    [-sqrt(3)/2, -R(1,2)]
])

rho_b = Matrix([
    [R(1,2),  sqrt(3)/2],
    [sqrt(3)/2, -R(1,2)]
])

# Define two generic doublets
psi1, psi2 = symbols('psi_1 psi_2')
phi1, phi2 = symbols('phi_1 phi_2')

psi = Matrix([psi1, psi2])
phi = Matrix([phi1, phi2])

print("="*70)
print("Testing S3 Tensor Product Decomposition 2 ⊗ 2")
print("="*70)

# Test candidate 1: psi1*phi2 + psi2*phi1 (what's in the notebook)
print("\nCandidate 1: ψ₁φ₂ + ψ₂φ₁")
singlet_candidate1 = psi1*phi2 + psi2*phi1

# Transform under 'a'
psi_a = rho_a * psi
phi_a = rho_a * phi
singlet1_transformed = psi_a[0]*phi_a[1] + psi_a[1]*phi_a[0]
singlet1_transformed_simplified = simplify(singlet1_transformed)

print(f"Original: {singlet_candidate1}")
print(f"After ρ(a): {singlet1_transformed_simplified}")
print(f"Ratio: {simplify(singlet1_transformed_simplified / singlet_candidate1)}")
is_invariant_1 = simplify(singlet1_transformed_simplified - singlet_candidate1) == 0
print(f"Invariant under a? {is_invariant_1}")

# Test candidate 2: psi1*phi1 + psi2*phi2 (your suggestion)
print("\n" + "="*70)
print("Candidate 2: ψ₁φ₁ + ψ₂φ₂")
singlet_candidate2 = psi1*phi1 + psi2*phi2

singlet2_transformed = psi_a[0]*phi_a[0] + psi_a[1]*phi_a[1]
singlet2_transformed_simplified = simplify(singlet2_transformed)

print(f"Original: {singlet_candidate2}")
print(f"After ρ(a): {singlet2_transformed_simplified}")
print(f"Ratio: {simplify(singlet2_transformed_simplified / singlet_candidate2)}")
is_invariant_2 = simplify(singlet2_transformed_simplified - singlet_candidate2) == 0
print(f"Invariant under a? {is_invariant_2}")

# Test under reflection 'b' as well
print("\n" + "="*70)
print("Testing under reflection b:")
print("="*70)

psi_b = rho_b * psi
phi_b = rho_b * phi

# Candidate 1 under b
singlet1_b = psi_b[0]*phi_b[1] + psi_b[1]*phi_b[0]
singlet1_b_simplified = simplify(singlet1_b)
print(f"\nCandidate 1 (ψ₁φ₂ + ψ₂φ₁) under b:")
print(f"Result: {singlet1_b_simplified}")
print(f"Invariant? {simplify(singlet1_b_simplified - singlet_candidate1) == 0}")

# Candidate 2 under b
singlet2_b = psi_b[0]*phi_b[0] + psi_b[1]*phi_b[1]
singlet2_b_simplified = simplify(singlet2_b)
print(f"\nCandidate 2 (ψ₁φ₁ + ψ₂φ₂) under b:")
print(f"Result: {singlet2_b_simplified}")
print(f"Invariant? {simplify(singlet2_b_simplified - singlet_candidate2) == 0}")

print("\n" + "="*70)
print("CONCLUSION:")
print("="*70)
if is_invariant_1:
    print("✓ ψ₁φ₂ + ψ₂φ₁ is S3-invariant (singlet 1)")
if is_invariant_2:
    print("✓ ψ₁φ₁ + ψ₂φ₂ is S3-invariant (singlet 1)")
if not is_invariant_1 and not is_invariant_2:
    print("❌ Neither candidate is invariant! Something is wrong.")
