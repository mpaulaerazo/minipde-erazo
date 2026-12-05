import numpy as np

from minipde.models.diffusion_stationary import assemble_diffusion, solve_diffusion


def k(x):
    return 2.3 - 0.8 * x


def q(x):
    return 400.0 * np.ones_like(x)


x = np.linspace(0.0, 1.0, 5)  # 5 nodos, como a mano
A, b = assemble_diffusion(x, k, q, u0=20.0, h=10.0, u_inf=18.0)
print("A =\n", A.toarray())
print("b =", b)

for method in ["thomas", "sparse_direct"]:
    r = solve_diffusion(x, k, q, u0=20.0, h=10.0, u_inf=18.0, method=method)
    print(f"\n--- {method} ---")
    print("u =", r["u"])
    print("residuo =", r["residual"])
    print("generado =", r["generated"])
    print("sale izquierda =", r["out_left"])
    print("sale derecha =", r["out_right"])
    print("defecto de balance =", r["balance_defect"])