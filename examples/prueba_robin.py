import numpy as np
from minipde.linear_solvers import thomas

lower = [-8, -8, -8]            # diagonal de abajo
diag  = [16, 16, 16, 18]        # diagonal principal
upper = [-8, -8, -8]            # diagonal de arriba
b     = [260, 100, 100, 230]    # lado derecho

u_thomas = thomas(lower, diag, upper, b)

# Comparación con NumPy
A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
u_numpy = np.linalg.solve(A, b)

print("Thomas:    ", u_thomas)
print("NumPy:     ", u_numpy)
print("Diferencia:", np.linalg.norm(u_thomas - u_numpy))
print("Residuo:   ", np.linalg.norm(A @ u_thomas - b))