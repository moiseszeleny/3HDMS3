from sympy import symbols, Matrix, sqrt, I, conjugate
from sympy.physics.matrices import msigma


# Define real scalar fields
phi = symbols('phi_1:13', real=True)
# Define doublets
sqrt2 = sqrt(2)
H1 = Matrix(
    [
        [phi[0] + I*phi[3]],
        [phi[6] + I*phi[9]]
    ]
)/sqrt2
H2 = Matrix(
    [
        [phi[1] + I*phi[4]],
        [phi[7] + I*phi[10]]
    ]
)/sqrt2
Hs = Matrix(
    [
        [phi[2] + I*phi[5]],
        [phi[8] + I*phi[11]]
    ]
)/sqrt2

# Define the adjoint of the doublets
H1tilde = I*msigma(2)*conjugate(H1)
H2tilde = I*msigma(2)*conjugate(H2)
Hstilde = I*msigma(2)*conjugate(Hs)

# fields associate to charged scalars
field_charged = [
    phi[0], phi[3], phi[1], phi[4], phi[2], phi[5]
]
# fields associate wit pseudoscalars
field_pseudo = [
    phi[9], phi[10], phi[11]
]
# fields associate to neutral scalars
field_neutral = [
    phi[6], phi[7], phi[8]
]

# Intermediate Higgs fields in the Higgs basis
Gp = symbols('{{G^+}}')
Gm = symbols('{{G^-}}')
G0 = symbols('G_0', real=True)
H1p = symbols('{{H_1^+}}')
H1m = symbols('{{H_1^-}}')
H2p = symbols('{{H_2^+}}')
H2m = symbols('{{H_2^-}}')
Htilde = symbols(r'\tilde{H}', real=True)
Hatilde = symbols(r'\tilde{H_a}', real=True)
Hbtilde = symbols(r'\tilde{H_b}', real=True)
A1 = symbols('A_1', real=True)
A2 = symbols('A_2', real=True)

# define quark and lepton chiral fields
uL, uR = symbols('u_L, u_R')
cL, cR = symbols('c_L, c_R')
tL, tR = symbols('t_L, t_R')
dL, dR = symbols('d_L, d_R')
sL, sR = symbols('s_L, s_R')
bL, bR = symbols('b_L, b_R')
eL, eR = symbols('e_L, e_R')
muL, muR = symbols('mu_L, mu_R')
tauL, tauR = symbols('tau_L, tau_R')
nu_e, nu_mu, nu_tau = symbols(r'\nu_e, \nu_\mu, \nu_\tau')

# Define left-handed quark doublets
Q1 = Matrix([uL, dL])
Q2 = Matrix([cL, sL])
Q3 = Matrix([tL, bL])

# Define left-handed lepton doublets
L1 = Matrix([nu_e, eL])
L2 = Matrix([nu_mu, muL])
L3 = Matrix([nu_tau, tauL])
