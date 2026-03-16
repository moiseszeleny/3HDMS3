# In this notebook we collect all the parameters of the 3HDM with S3

from sympy import symbols, sin, cos
# Parameters for scalar potential in 3HDM with S3 symmetry
mu1, mu0, a, b, c, d, e, f, g, h = symbols(r'\mu_1 \mu_0 a b c d e f g h', real=True)

# Soft breaking S3 parameter
mu1s = symbols(r'\mu_{1s}', real=True)
Delta = symbols(r'\Delta', positive=True)
# Vacuum expectation values (vev) for the doublets
v1, v2, v3 = symbols('v_1, v_2, v_3', positive=True)

# parameters to write vev in spheric coordinates
th, rho = symbols('theta rho', real=True)
v = symbols('v', positive=True)
v1_spherical = v*cos(rho)*sin(th)
v2_spherical = v*sin(rho)*sin(th)
v3_spherical = v*cos(th)

# mass for charged scalar H_1^\pm and H_2^\pm
mH1pm, mH2pm = symbols('{{m_{H_1}^\pm}}, {{m_{H_2}^\pm}}', positive=True)

# mass for pseudo scalars A_1 and A_2
mA1, mA2 = symbols('m_{A_1}, m_{A_2}', positive=True)

# mass for neutral scalars h_0, H_1 and H_2
mh0, mH1, mH2 = symbols('m_{h_0}, m_{H_1}, m_{H_2}', positive=True)

# up quark yukawa parameters
y_u1, y_u2, y_u3, y_u4, y_u5 = symbols('y_{u_1}, y_{u_2}, y_{u_3}, y_{u_4}, y_{u_5}', real=True)

# down quark yukawa parameters
y_d1, y_d2, y_d3, y_d4, y_d5 = symbols('y_{d_1}, y_{d_2}, y_{d_3}, y_{d_4}, y_{d_5}', real=True)

# lepton yukawa parameters
y_l1, y_l2, y_l3, y_l4, y_l5 = symbols('y_{l_1}, y_{l_2}, y_{l_3}, y_{l_4}, y_{l_5}', real=True)

# mass for up quarks
m_u1, m_u2, m_u3 = symbols('m_{u_1}, m_{u_2}, m_{u_3}', positive=True)

# mass for down quarks
m_d1, m_d2, m_d3 = symbols('m_{d_1}, m_{d_2}, m_{d_3}', positive=True)

# mass for charged leptons
m_l1, m_l2, m_l3 = symbols('m_{l_1}, m_{l_2}, m_{l_3}', positive=True)


