from sympy import Matrix, symbols, trace, solve, sqrt

class Matrix3x3(Matrix):
    """A class for 3x3 matrices."""
    def Xi(self):
        M = self
        return (trace(M**2) - trace(M)**2)/2

    def poly_char(self, var_eigenvals):
        tr = trace(self)
        det = self.det()
        xi = self.Xi()
        l = var_eigenvals
        charpoly = l**3 - tr*l**2 - xi*l - det
        return charpoly

    def eigenvals_dict(self, var_eigenvals):
        l1, l2, l3 = symbols(r'\lambda_1, \lambda_2, \lambda_3')
        charpoly = self.poly_char(var_eigenvals)
        sols = solve(charpoly, var_eigenvals)
        d = {l1:sols[0], l2:sols[1], l3:sols[2]}
        return d

    def eigenvector_form(self, eigenval):
        lk = eigenval
        m = self
        rk = Matrix(
            [
                [(lk - m[1,1])*m[0,2] + m[0,1]*m[1,2]],
                [(lk - m[0,0])*m[1,2] + m[1,0]*m[0,2]],
                [(lk - m[0,0])*(lk - m[1,2]) - m[0,1]*m[1,0]]
            ]
        )

        Nk = sqrt((rk.T*rk)[0])

        vk = rk/Nk
        return vk
    
    def eigenvectors_dict(self, var_eigenvals):
        eigenvals = self.eigenvals_dict(var_eigenvals)
        l1, l2, l3 = eigenvals.keys()
        V1 = self.eigenvector_form(l1)
        V2 = self.eigenvector_form(l2)
        V3 = self.eigenvector_form(l3)
        d = {l1: V1, l2:V2, l3:V3}
        return d
    
    def rotation_diagonalization(self, var_eigenvals):
        v1,v2,v3 = self.eigenvectors_dict(var_eigenvals).values()
        R = Matrix(
            [
                [v1[0], v2[0], v3[0]],
                [v1[1], v2[1], v3[1]],
                [v1[2], v2[2], v3[2]]
            ]
        )
        return R

if __name__ == '__main__':
    from sympy import init_printing, pprint
    init_printing()
    # Example usage of the Matrix3x3 class
    m11 = symbols('m_{11}')
    m12 = symbols('m_{12}')
    m13 = symbols('m_{13}')
    m21 = symbols('m_{21}')
    m22 = symbols('m_{22}')
    m23 = symbols('m_{23}')
    m31 = symbols('m_{31}')
    m32 = symbols('m_{32}')
    m33 = symbols('m_{33}')
    
    A = Matrix3x3(
        [
            [m11, m12, m13],
            [m21, m22, m23],
            [m31, m32, m33]
            ]
        )
    print("Example matrix:\n", A)
    l = symbols('lambda')
    eigvals = A.eigenvals_dict(l)
    # print("\neigenvalues are:")
    # for k in eigvals.keys():
    #     pprint("%s : %s"%(k, eigvals[k]))
    eigvecs = A.eigenvectors_dict(l)
    # print("\neigenvectors are (as dictionaries):\n")
    # for key in eigvecs.keys():
    #     v = eigvecs[key]
    #     print("%s : \n%s"%(key,v))
    R = A.rotation_diagonalization(l)
    print("\nafter rotation diagonalization, the matrix is:\n", R)
    RAR = (R.T*A*R).subs(eigvals)
    print(RAR[0,0])