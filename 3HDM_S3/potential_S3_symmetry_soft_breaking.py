# This script is used to calculate the tadpole equation
# and the mass matrix for the Scalar potential in the three
# Higgs doublet model (3HDM) with S3 symmetry with a soft breaking term.

from sympy import symbols, Matrix, simplify, I, sqrt, solve, factor

from sympy.physics.quantum import Dagger
from particles import H1, H2, Hs, phi

# The Higgs potential is given by

# Define the parameters
from parameters import mu1s, v1, v2, v3, mu0, mu1, Delta
from potential_S3_symmetry import V as V_S3, H1, Hs, vev_substitutions

# Define the potential with soft breaking term
V = V_S3 +  mu1s**2*(Dagger(H1)*Hs + Dagger(Hs)*H1)

# Substitute the vev into the potential
V_vev = V.subs(vev_substitutions)

# Calculate tadpole equation
tadpole1 = V_vev.diff(v1)[0]
tadpole2 = V_vev.diff(v2)[0]
tadpole_s = V_vev.diff(v3)[0]

# solve tadpoles with the condition v1 = sqrt(3) v2 + Delta
tadpole1 = tadpole1#.subs(v1, sqrt(3)*v2 + Delta)
tadpole2 = tadpole2#.subs(v1, sqrt(3)*v2 + Delta)
tadpole_s = tadpole_s#.subs(v1, sqrt(3)*v2 + Delta)
# Solve the tadpole equations for mu1^2 and mu0^2
mu01s_sol = solve(
    [tadpole1, tadpole2, tadpole_s],
    [mu1**2, mu0**2, mu1s**2], dict=True
)[0]

# Factor the solutions
minimum_conditions = {}
minimum_conditions[mu0**2] = mu01s_sol[mu1**2].collect(Delta, factor)
minimum_conditions[mu1**2] = mu01s_sol[mu0**2].collect(Delta, factor)
minimum_conditions[mu1s**2] = mu01s_sol[mu1s**2].factor()

# Substitute the solutions back into the potential
V_minimum = V.subs(minimum_conditions)[0]

# Calctlate mass matrices

from symbolic_tools import build_mass_matrix
from particles import field_charged, field_neutral, field_pseudo

# Build the mass matrix for the charged Higgs fields
charged_mass_matrix = build_mass_matrix(
    V_minimum,
    fields1=[field_charged[0], field_charged[2], field_charged[4]],
    fields2=[field_charged[0], field_charged[2], field_charged[4]]
).subs(vev_substitutions)#.subs(v1, sqrt(3)*v2 + Delta)

# Build the mass matrix for pseudo-scalar Higgs fields
pseudo_mass_matrix = build_mass_matrix(
    V_minimum,
    fields1=field_pseudo,
    fields2=field_pseudo
).subs(vev_substitutions)#.subs(v1, sqrt(3)*v2 + Delta)

# Build the mass matrix for neutral Higgs fields
neutral_mass_matrix = build_mass_matrix(
    V_minimum,
    fields1=field_neutral,
    fields2=field_neutral
).subs(vev_substitutions)#.subs(v1, sqrt(3)*v2 + Delta)
