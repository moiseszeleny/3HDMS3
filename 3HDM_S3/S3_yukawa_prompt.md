I have a $3 \times 3$ mass matrix $M$, its eigenvalues represent fermion masses, which is given as follows:

$$
M = \begin{pmatrix}
v_{2} y_{u_2} + v_{3} y_{u_1} & v_{1} y_{u_2} & v_{1} y_{u_5} \\
v_{1} y_{u_2} & - v_{2} y_{u_2} + v_{3} y_{u_1} & v_{2} y_{u_5} \\
v_{1} y_{u_4} & v_{2} y_{u_4} & v_{3} y_{u_3}
\end{pmatrix}
$$

where $v_{1, 2, 3}$ are vacuum expectation values of three Higgs doublet scalar, and the $y_{ui}$ with $i=1,2,3,4,5$ are yukawa coupligs which are assumed to be real. 

With the condition $v_1 = \sqrt{3} v_2$, the mass matrix is given by

$$
M_1 = \begin{pmatrix}
v_{2} y_{u_2} + v_{3} y_{u_1} & \sqrt{3} v_{2} y_{u_2} & \sqrt{3} v_{2} y_{u_5}\\\sqrt{3} v_{2} y_{u_2} & - v_{2} y_{u_2} + v_{3} y_{u_1} & v_{2} y_{u_5}\\\sqrt{3} v_{2} y_{u_4} & v_{2} y_{u_4} & v_{3} y_{u_3}
\end{pmatrix}
$$

In this case, we know the biunitary transformation to diagonalize the matrix $M_1$, which is given by 

$$
\hat{M_1} = U_L^\dagger M_1 U_R
$$

where $U_{L,R} = X^\dagger O_{L,R}$,

$$
X = 
\begin{pmatrix}
\frac{1}{2} & -\frac{\sqrt{3}}{2} & 0 \\
\frac{\sqrt{3}}{2} & \frac{1}{2} & 0 \\
0 & 0 & 1
\end{pmatrix}
$$
and
$$
O_{L,R} = 
\begin{pmatrix}
1 & 0 & 0 \\
0 & \cos(\theta_{L,R}) & \sin(\theta_{L,R}) \\
0 & -\sin(\theta_{L,R}) & \cos(\theta_{L,R})
\end{pmatrix}.
$$

However, this biunitary transformation, in particular the form of $U_L$ does not allow to reproduce the CKM matrix in the quark sector. 

As a second option, we consider a perturbate condition with $v_1 = \sqrt{3} v_2 + \Delta$ with $\Delta \ll v_2$. In this case, the mass matrix is given by $M_2 = M_1 + M_\Delta$ where $M_\Delta$ is given by

$$
M_\Delta = 
\Delta \begin{pmatrix}
0 & y_{u_2} & y_{u_5}\\
y_{u_2} & 0 & 0\\
y_{u_4} & 0 & 0
\end{pmatrix}
$$

For diagonalize $M_2$, we propose use the same biunitary transformation and a extra matrix $Q$ unitary and close to the identity matrix, for example considering $Q = \mathbb{I} + \Delta P$. Then, we have
$$
\hat{M_2} = Q^\dagger U_L^\dagger M_2 U_R Q
$$
How could I found the matrix $Q$?