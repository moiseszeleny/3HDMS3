

from sympy import derive_by_array, Matrix, diff, symbols, factor, conjugate
from sympy import Matrix, Abs, sqrt, exp, I, Mul, sin, cos, solve, fraction

def build_mass_matrix(potential, fields1, fields2):
    """
    Build the mass matrix for a given potential and fields.
    The mass matrix is derived by taking the second derivative of the potential
    with respect to the fields.
    """
    # Initialize the mass matrix
    Matrix_elements = derive_by_array(derive_by_array(potential, fields1), fields2)/2

    return Matrix_elements.tomatrix()

def fermion_mass_matrix(Lagrangian, left_fields, right_fields):
    """
    Compute the fermion mass matrix from the Lagrangian by taking second derivatives
    with respect to the conjugate of left-handed fields and right-handed fields.

    Args:
        Lagrangian: sympy expression for the Lagrangian
        left_fields: list of left-handed fermion symbols (e.g., [uL, cL, tL])
        right_fields: list of right-handed fermion symbols (e.g., [uR, cR, tR])

    Returns:
        sympy Matrix: mass matrix M_ij = ∂²L/∂(conjugate(left_fields[i]))∂(right_fields[j])
    """
    conjugate_left_fields = {conjugate(lf):symbols(rf'{str(lf)}') for lf in left_fields}
    conjugate_right_fields = {conjugate(rf):symbols(rf'{str(rf)}') for rf in right_fields}
    Lagrangian = Lagrangian.subs(conjugate_left_fields)
    n = len(left_fields)
    m = len(right_fields)
    M = Matrix.zeros(n, m)
    for i, lf in enumerate(left_fields):
        for j, rf in enumerate(right_fields):
            M[i, j] = diff(diff(Lagrangian, conjugate_left_fields[conjugate(lf)]), rf)
    M = M.applyfunc(factor)
    return M


# we follow the result of section 3 of "A tale of three diagonalizations"
# in the following link http://arxiv.org/abs/2009.03990v3

class HermitianMatrix2x2(Matrix):
    """A class for 2x2 Hermitian matrices."""
    
    def unitary_transformation(self):
        """Return the unitary matrix U that diagonalize H, then Dagge(U)*H*U = Hdiag,
        where H_diag is a diagonal matrix."""
        a = self[0,0]
        b = self[1, 1]
        c = self[0,1]
        if isinstance(c, Mul):
            args = c.args
            if  args[0].func == exp:
                exp_fase = args[0]
            else:
                exp_fase = args[1]
        fase = exp_fase.args[0]*(-I)
        # tan2th = (2*Abs(c))/(b -a)
        co_2th = 2*Abs(c) 
        ca_2th = b - a
        h_2th = sqrt(co_2th**2 + ca_2th**2)
        sin_2th = (co_2th)/h_2th
        cos_2th = (ca_2th)/h_2th
        # tan_th = (1 - cos_2th)/sin_2th
        co_th = 1 - cos_2th
        ca_th = sin_2th
        h_th = sqrt(co_th**2 + ca_th**2)
        sin_th = co_th/h_th
        cos_th = ca_th/h_th
        # Constructing the unitary transformation matrix U
        U11 = cos_th
        U12 = sin_th*(exp(I*fase))
        U21 = sin_th*(-exp(-I*fase))
        U22 = cos_th
        U = Matrix([[U11, U12], [U21, U22]])
        DU12 = sin_th*(-exp(I*fase))
        DU21 = sin_th*(exp(-I*fase))
        Dagger_U = Matrix([[U11, DU12], [DU21, U22]])
        return U, Dagger_U
    
    def diagonalize(self):
        """Diagonalize the Hermitian matrix."""
        U, Dagger_U = self.unitary_transformation()
        H_diag = Dagger_U * self * U
        return H_diag, U, Dagger_U


def Rotation2x2(th):
    return Matrix(
    [
        [cos(th), sin(th)],
        [-sin(th), cos(th)]
    ]
)

def calculate_sin_cos_from_tan(tanth):
    """Calculate sin(th) and cos(th) from tan(th)."""
    tanth = tanth.factor()
    coth, cath = fraction(tanth)
    ht = sqrt(coth**2 + cath**2).factor()
    sinth = (coth / ht).factor()
    costh = (cath / ht).factor()
    return sinth, costh

class RealSymmetricMatrix2x2(Matrix):
    """
    A class for 2x2 real symmetric matrices.

    Ensures the matrix is 2x2 and symmetric upon initialization.
    Provides methods for symbolic diagonalization and orthogonal transformation.
    """
    def __new__(cls, *args, **kwargs):
        obj = Matrix.__new__(cls, *args, **kwargs)
        # Input validation: must be 2x2
        if obj.shape != (2, 2):
            raise ValueError("Matrix must be 2x2.")
        # Input validation: must be symmetric
        if not (obj[0, 1] == obj[1, 0]):
            raise ValueError("Matrix must be symmetric.")
        return obj

    def tan2th(self):
        """
        Return the tan(2*theta) that diagonalizes the symmetric matrix.
        Raises:
            ValueError: If the equation for tan(2*theta) cannot be solved.
        """
        th = symbols('theta', real=True)
        R = Rotation2x2(th)
        M_rotated = R * self * R.T
        try:
            sin2th_sol = solve(M_rotated[0, 1].expand().trigsimp(), sin(2*th), dict=True)[0]
        except Exception as e:
            raise ValueError(f"Failed to solve for tan(2*theta): {e}")
        return ((sin(2*th)/cos(2*th)).subs(sin2th_sol)).factor()

    def orthogonal_transformation(self):
        """
        Return the orthogonal matrix O that diagonalizes the matrix, so that O^T * H * O = H_diag.
        Raises:
            ValueError: If the orthogonal transformation cannot be constructed.
        """
        try:
            tan2th = self.tan2th()
            sin2th, cos2th = calculate_sin_cos_from_tan(tan2th)
            tanth = (1 - cos2th)/sin2th
            sinth, costh = calculate_sin_cos_from_tan(tanth)
            O = Matrix([[costh, sinth], [-sinth, costh]])
        except Exception as e:
            raise ValueError(f"Failed to construct orthogonal transformation: {e}")
        return O

    def diagonalize(self):
        """
        Diagonalize the symmetric matrix.
        Returns:
            H_diag: Diagonalized matrix
            O: Orthogonal transformation matrix
        Raises:
            ValueError: If diagonalization fails.
        """
        try:
            O = self.orthogonal_transformation()
            H_diag = O.T * self * O
        except Exception as e:
            raise ValueError(f"Failed to diagonalize matrix: {e}")
        return H_diag, O

def separate_terms_by_symbol(terms, symbol):
    """
    Separates terms in a list of sympy expressions into two lists:
    - One with terms proportional to `symbol`
    - One with the remaining terms

    Args:
        terms (list): List of sympy expressions.
        symbol (Symbol): The sympy symbol to separate by.

    Returns:
        tuple: (terms_with_symbol, terms_without_symbol)
    """
    terms_with_symbol = []
    terms_without_symbol = []
    
    for term in terms:
        if term.has(symbol):
            terms_with_symbol.append(term)
        else:
            terms_without_symbol.append(term)
    
    return terms_with_symbol, terms_without_symbol

def separate_expression_by_symbol(expr, symbol):
    """
    Separates a sympy expression into two expressions:
    - One with terms proportional to `symbol`
    - One with the remaining terms

    Args:
        expr (sympy expression): A sympy expression.
        symbol (Symbol): The sympy symbol to separate by.

    Returns:
        tuple: (expr_with_symbol, expr_without_symbol)
    """
    if expr.has(symbol):
        expr = expr.expand()
        # If the expression is an Add, we separate the terms
        if expr.is_Add:
            terms_with_symbol, terms_without_symbol = separate_terms_by_symbol(expr.args, symbol)
            expr_with_symbol = sum(terms_with_symbol)
            expr_without_symbol = sum(terms_without_symbol)
        else:
            expr_with_symbol = expr
            expr_without_symbol = 0
    else:
        expr_with_symbol = 0
        expr_without_symbol = expr
    return expr_with_symbol, expr_without_symbol

def separate_matrix_by_symbol(mat, symbol):
    """
    Separates a sympy Matrix into two matrices:
    - One with terms proportional to `symbol`
    - One with the remaining terms

    Args:
        mat (Matrix): The input sympy Matrix.
        symbol (Symbol): The sympy symbol to separate by.

    Returns:
        tuple: (matrix_with_symbol, matrix_without_symbol)
    """
    mat_with_symbol = mat.applyfunc(lambda x: separate_expression_by_symbol(x, symbol)[0])
    mat_without_symbol = mat.applyfunc(lambda x: separate_expression_by_symbol(x, symbol)[1])
    return mat_with_symbol, mat_without_symbol