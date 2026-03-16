from sympy import shape, ImmutableDenseMatrix, Matrix

def structure_of_matrix(M):
    """
    This function takes a matrix M as input and returns a new matrix with the same structure as M,
    but with 1s and 0s instead of the original elements.
    
    Parameters:
    M (ImmutableDenseMatrix): The input matrix.
    
    Returns:
    Matrix: The new matrix with the same structure as M, but with 1s and 0s instead of the original elements.
    
    Raises:
    ValueError: If M is not an instance of sympy Matrix.
    """
    
    # Check if the input matrix is an instance of ImmutableDenseMatrix
    if isinstance(M, ImmutableDenseMatrix):
        
        # Get the number of rows and columns in the input matrix
        nrow, ncol = shape(M)
        
        # Initialize an empty list to store the rows of the new matrix
        rows = []
        
        # Iterate over each row in the input matrix
        for i in range(nrow):
            
            # Initialize an empty list to store the elements of the current row
            row = []
            
            # Iterate over each column in the input matrix
            for j in range(ncol):
                
                # If the element at position (j, i) in the input matrix is not 0,
                # add 1 to the current row
                if M[j, i] != 0:
                    row.append(1)
                
                # Otherwise, add 0 to the current row
                else:
                    row.append(0)
            
            # Add the current row to the list of rows of the new matrix
            rows.append(row)
        
        # Return the new matrix with the same structure as M, but with 1s and 0s instead of the original elements
        return Matrix(rows)
    
    # If the input matrix is not an instance of ImmutableDenseMatrix, raise a ValueError
    else:
        raise ValueError('M must be an instance of sympy Matrix')