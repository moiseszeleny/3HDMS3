# This script is used to calculate the tadpoole equation
# and the mass matrix for the Scalar potential in the Three }
# Higgs doublet model (3HDM) with S3 symmetry

from sympy import symbols, Matrix, simplify, I, sqrt, solve, factor

from sympy.physics.quantum import Dagger
from particles import H1, H2, Hs, phi

# The Higgs potential is given by
# \begin{aligned}
# V= & \mu_1^2\left(H_1^{\dagger} H_1+H_2^{\dagger} H_2\right)+\mu_0^2\left(H_s^{\dagger} H_s\right)+\frac{a}{2}\left(H_s^{\dagger} H_s\right)^2+b\left(H_s^{\dagger} H_s\right)\left(H_1^{\dagger} H_1+H_2^{\dagger} H_2\right) \\
# & +\frac{c}{2}\left(H_1^{\dagger} H_1+H_2^{\dagger} H_2\right)^2+\frac{d}{2}\left(H_1^{\dagger} H_2-H_2^{\dagger} H_1\right)^2+e \sum_{i,j,j = 1}^{2} f_{i j k}\left(\left(H_s^{\dagger} H_i\right)\left(H_j^{\dagger} H_k\right)+h . c .\right) \\
# & +f\left\{\left(H_s^{\dagger} H_1\right)\left(H_1^{\dagger} H_s\right)+\left(H_s^{\dagger} H_2\right)\left(H_2^{\dagger} H_s\right)\right\}+\frac{g}{2}\left\{\left(H_1^{\dagger} H_1-H_2^{\dagger} H_2\right)^2+\left(H_1^{\dagger} H_2+H_2^{\dagger} H_1\right)^2\right\} \\
# & +\frac{h}{2}\left\{\left(H_s^{\dagger} H_1\right)\left(H_s^{\dagger} H_1\right)+\left(H_s^{\dagger} H_2\right)\left(H_s^{\dagger} H_2\right)+\left(H_1^{\dagger} H_s\right)\left(H_1^{\dagger} H_s\right)+\left(H_2^{\dagger} H_s\right)\left(H_2^{\dagger} H_s\right)\right\} ;
# \end{aligned}
# where $f_{112} = f_{121} = f_{211} = -f_{222} = 1$

# Define the parameters
from parameters import mu1, mu0, a, b, c, d, e, f, g, h

V = (
    mu1**2 * (Dagger(H1)*H1 + Dagger(H2)*H2)
    + mu0**2 * (Dagger(Hs)*Hs)
    + a/2 * (Dagger(Hs)*Hs)**2
    + b * (Dagger(Hs)*Hs) * (Dagger(H1)*H1 + Dagger(H2)*H2)
    + c/2 * (Dagger(H1)*H1 + Dagger(H2)*H2)**2
    + d/2 * (Dagger(H1)*H2 - Dagger(H2)*H1)**2
    + e * (
        Dagger(Hs)*H1 * Dagger(H1)*H2
        + Dagger(Hs)*H1 * Dagger(H2)*H1
        + Dagger(Hs)*H2 * Dagger(H1)*H1
        - Dagger(Hs)*H2 * Dagger(H2)*H2
        + Dagger(H2)*H1 * Dagger(H1)*Hs
        + Dagger(H1)*H2 * Dagger(H1)*Hs
        + Dagger(H1)*H1 * Dagger(H2)*Hs
        - Dagger(H2)*H2 * Dagger(H2)*Hs
    )
    + f * (
        Dagger(Hs)*H1 * Dagger(H1)*Hs
        + Dagger(Hs)*H2 * Dagger(H2)*Hs
    )
    + g/2 * (
        (Dagger(H1)*H1 - Dagger(H2)*H2)**2
        + (Dagger(H1)*H2 + Dagger(H2)*H1)**2
    )
    + h/2 * (
        (Dagger(Hs)*H1)**2 + (Dagger(Hs)*H2)**2 + (Dagger(H1)*Hs)**2 + (Dagger(H2)*Hs)**2
    )
)

# vev for the doublets
from parameters import v1, v2, v3
# Substitute the vev into the potential
vev_substitutions = {phi[0]:0, phi[1]:0, phi[2]:0, phi[3]:0, phi[4]:0, phi[5]:0, phi[6]:v1, phi[7]:v2, phi[8]:v3, phi[9]:0, phi[10]:0, phi[11]:0}
V_vev = V.subs(vev_substitutions)

# Calculate tadpole equation
tadpole1 = V_vev.diff(v1)[0]
tadpole2 = V_vev.diff(v2)[0]
tadpole_s = V_vev.diff(v3)[0]

# solve tadpoles with the condition v1 = sqrt(3) v2, (what other option could I chose?)
tadpole1 = tadpole1.subs(v1, sqrt(3)*v2)
tadpole2 = tadpole2.subs(v1, sqrt(3)*v2)
tadpole_s = tadpole_s.subs(v1, sqrt(3)*v2)
# Solve the tadpole equations for mu1^2 and mu0^2
mu01_sol = solve(
    [tadpole1, tadpole_s],
    [mu1**2, mu0**2],
    dict=True
)[0]

# Factor the solutions
minimum_conditions = {}
minimum_conditions[mu1**2] = mu01_sol[mu1**2].collect([v1, v2, v3], factor).simplify()
minimum_conditions[mu0**2] = mu01_sol[mu0**2].collect([v1, v2, v3], factor).simplify()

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
).subs(vev_substitutions).subs(v1, sqrt(3)*v2)

# Build the mass matrix for pseudo-scalar Higgs fields
pseudo_mass_matrix = build_mass_matrix(
    V_minimum,
    fields1=field_pseudo,
    fields2=field_pseudo
).subs(vev_substitutions).subs(v1, sqrt(3)*v2)

# Build the mass matrix for neutral Higgs fields
neutral_mass_matrix = build_mass_matrix(
    V_minimum,
    fields1=field_neutral,
    fields2=field_neutral
).subs(vev_substitutions).subs(v1, sqrt(3)*v2)
