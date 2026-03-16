# Correction to S3 Tensor Product Formulas

## Issue Identified

The original notebook had **INCORRECT** tensor product formulas for the singlet representations.

## Incorrect Formulas (OLD)

```
Singlet 1:  (ψ ⊗ φ)₁ = ψ₁φ₂ + ψ₂φ₁  ❌ WRONG
Singlet 1': (ψ ⊗ φ)₁' = ψ₁φ₁ - ψ₂φ₂  ❌ WRONG
```

## Correct Formulas (NEW)

```
Singlet 1:  (ψ ⊗ φ)₁ = ψ₁φ₁ + ψ₂φ₂  ✓ CORRECT
Singlet 1': (ψ ⊗ φ)₁' = ψ₁φ₂ - ψ₂φ₁  ✓ CORRECT
```

## Verification

The correct formulas can be verified by checking the transformation under S3 generators:

### For ρ(a) (rotation by 120°):
```
ρ(a) = [[-1/2,  √3/2],
        [-√3/2, -1/2]]
```

If ψ → ρ(a)ψ and φ → ρ(a)φ, then:

**Singlet 1 (ψ₁φ₁ + ψ₂φ₂):**
```
ψ₁'φ₁' + ψ₂'φ₂' = (1/4 + 3/4)ψ₁φ₁ + (3/4 + 1/4)ψ₂φ₂ + (cross terms that cancel)
                 = ψ₁φ₁ + ψ₂φ₂  ✓ INVARIANT
```

**Singlet 1' (ψ₁φ₂ - ψ₂φ₁):**
Under rotation 'a', this transforms with character +1 (invariant)
Under reflection 'b', this transforms with character -1 (sign flip)
This is the defining property of the 1' representation.

## Key Insight

- **Singlet 1** is the **diagonal product**: components with matching indices (ψ₁φ₁ + ψ₂φ₂)
- **Singlet 1'** is the **antisymmetric off-diagonal**: (ψ₁φ₂ - ψ₂φ₁)

## Impact on Your Model

Looking at your `yukawa.py` file, the Yukawa couplings use combinations like:
```python
(Dagger(Q1)*H1tilde + Dagger(Q2)*H2tilde)*tR    # This is Q₁Φ₁ + Q₂Φ₂ (singlet 1) ✓
(Dagger(Q1)*H2tilde + Dagger(Q2)*H1tilde)*uR    # This is Q₁Φ₂ + Q₂Φ₁ (doublet component)
(Dagger(Q1)*H1tilde - Dagger(Q2)*H2tilde)*cR    # This is Q₁Φ₁ - Q₂Φ₂ (doublet component)
```

So your actual implementation appears to be using the CORRECT combinations! The error was only in the tutorial notebook's explanation, not in your working code.

## Corrections Made

All instances of the incorrect formulas in the tutorial notebook have been corrected:
1. Section 3.2 markdown cell - formula definitions
2. Cell #VSC-ac24e501 - Python code defining singlets
3. Cell #VSC-749d98e1 - Verification of singlet 1
4. Cell #VSC-a065524b - Verification of singlet 1'
5. Cell #VSC-8617df7f - Doublet transformation
6. Cell #VSC-9afd452f - Visualization labels
7. Cell #VSC-2eab7e05 - Exercise 1
8. Cell #VSC-f76f7149 - Exercises 2 & 3

## References

The correct formulas are consistent with standard group theory references for S3 representations, including:
- Ishimori et al., "Non-Abelian Discrete Symmetries in Particle Physics"
- Luhn, "Spontaneous breaking of SU(3) to finite family symmetries"
