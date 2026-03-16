from sympy import sqrt
from sympy.physics.quantum import Dagger

from parameters import y_u1, y_u2, y_u3, y_u4, y_u5
from parameters import y_d1, y_d2, y_d3, y_d4, y_d5
from parameters import y_l1, y_l2, y_l3, y_l4, y_l5


from particles import Q1, Q2, Q3 
from particles import L1, L2, L3
from particles import uR, cR, tR
from particles import uL, cL, tL
from particles import dR, sR, bR
from particles import dL, sL, bL
from particles import eR, muR, tauR
from particles import eL, muL, tauL

from particles import H1, H2, Hs, H1tilde, H2tilde, Hstilde 

from potential_S3_symmetry import vev_substitutions

from symbolic_tools import fermion_mass_matrix

# Yukawa couplings in the 3HDM with S3 symmetry

# Up quark Yukawa couplings
# \begin{aligned}
#\mathscr{L}_Y^{(u)}= & -y_1^u\left(\bar{Q}_1 \widetilde{\phi}_3 u_{1 R}+\bar{Q}_2 \widetilde{\phi}_3 u_{2 R}\right) \\
#& -y_2^u\left\{\left(\bar{Q}_1 \widetilde{\phi}_2+\bar{Q}_2 \widetilde{\phi}_1\right) u_{1 R}+\left(\bar{Q}_1 \widetilde{\phi}_1-\bar{Q}_2 \widetilde{\phi}_2\right) u_{2 R}\right\} \\
#& -y_3^u \bar{Q}_3 \widetilde{\phi}_3 u_{3 R}-y_4^u \bar{Q}_3\left(\widetilde{\phi}_1 u_{1 R}+\widetilde{\phi}_2 u_{2 R}\right) \\
#& -y_5^u\left(\bar{Q}_1 \widetilde{\phi}_1+\bar{Q}_2 \widetilde{\phi}_2\right) u_{3 R}+\text { h.c. }
#\end{aligned}

Lyu = -(
    -y_u1 * (Dagger(Q1)*Hstilde*uR + Dagger(Q2)*Hstilde*cR) \
    - y_u2 * ((Dagger(Q1)*H2tilde + Dagger(Q2)*H1tilde)*uR +
                (Dagger(Q1)*H1tilde - Dagger(Q2)*H2tilde)*cR) \
    - y_u3 * Dagger(Q3)*Hstilde*tR \
    - y_u4 * Dagger(Q3)*(H1tilde*uR + H2tilde*cR) \
    - y_u5 * (Dagger(Q1)*H1tilde + Dagger(Q2)*H2tilde)*tR 
)[0]

# Down quark Yukawa couplings
# \begin{aligned}
#\mathscr{L}_Y^{(d)}= & -y_1^d\left(\bar{Q}_1 \phi_3 d_{1 R}+\bar{Q}_2 \phi_3 d_{2 R}\right) \\
#& -y_2^d\left\{\left(\bar{Q}_1 \phi_2+\bar{Q}_2 \phi_1\right) d_{1 R}+\left(\bar{Q}_1 \phi_1-\bar{Q}_2 \phi_2\right) d_{2 R}\right\} \\
#& -y_3^d \bar{Q}_3 \phi_3 d_{3 R}-y_4^d \bar{Q}_3\left(\phi_1 d_{1 R}+\phi_2 d_{2 R}\right) \\
#& -y_5^d\left(\bar{Q}_1 \phi_1+\bar{Q}_2 \phi_2\right) d_{3 R}+\text { h.c. }

Lyd = -(
    -y_d1 * (Dagger(Q1)*Hs*dR + Dagger(Q2)*Hs*sR) \
    - y_d2 * ((Dagger(Q1)*H2 + Dagger(Q2)*H1)*dR +
                (Dagger(Q1)*H1 - Dagger(Q2)*H2)*sR) \
    - y_d3 * Dagger(Q3)*Hs*bR \
    - y_d4 * Dagger(Q3)*(H1*dR + H2*sR) \
    - y_d5 * (Dagger(Q1)*H1 + Dagger(Q2)*H2)*bR
)[0]

# Lepton Yukawa couplings
# \begin{aligned}
#\mathscr{L}_Y^{(l)}= & -y_1^l\left(\bar{L}_1 \phi_3 e_{1 R}+\bar{L}_2 \phi_3 e_{2 R}\right) \\
#& -y_2^l\left\{\left(\bar{L}_1 \phi_2+\bar{L}_2 \phi_1\right) e_{1 R}+\left(\bar{L}_1 \phi_1-\bar{L}_2 \phi_2\right) e_{2 R}\right\} \\
#& -y_3^l \bar{L}_3 \phi_3 e_{3 R}-y_4^l \bar{L}_3\left(\phi_1 e_{1 R}+\phi_2 e_{2 R}\right) \\
#& -y_5^l\left(\bar{L}_1 \phi_1+\bar{L}_2 \phi_2\right) e_{3 R}+\text { h.c. }

Lyl = -(
    -y_l1 *(Dagger(L1)*Hs*eR + Dagger(L2)*Hs*muR) \
    - y_l2 * ((Dagger(L1)*H2 + Dagger(L2)*H1)*eR +
                (Dagger(L1)*H1 - Dagger(L2)*H2)*muR) \
    - y_l3 * Dagger(L3)*Hs*tauR \
    - y_l4 * Dagger(L3)*(H1*eR + H2*muR) \
    - y_l5 * (Dagger(L1)*H1 + Dagger(L2)*H2)*tauR
)[0]

# Substitute the vev values into the Yukawa Lagrangians
Lyu_vev = Lyu.subs(vev_substitutions)
Lyd_vev = Lyd.subs(vev_substitutions)
Lyl_vev = Lyl.subs(vev_substitutions)

# Calculate the fermion mass matrices
up_quark_mass_matrix = fermion_mass_matrix(Lyu_vev, [uL, cL, tL], [uR, cR, tR])*sqrt(2)  # Up quark mass matrix
down_quark_mass_matrix = fermion_mass_matrix(Lyd_vev, [dL, sL, bL], [dR, sR, bR])*sqrt(2)  # Down quark mass matrix
lepton_mass_matrix = fermion_mass_matrix(Lyl_vev, [eL, muL, tauL], [eR, muR, tauR])*sqrt(2)  # Lepton mass matrix