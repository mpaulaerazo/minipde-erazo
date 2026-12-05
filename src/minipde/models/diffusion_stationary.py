"""Difusión estacionaria 1D:  -(k u')' = q  en 0 < x < L.

Dirichlet en x = 0 y Robin en x = L. Diferencias finitas conservativas.
"""

import numpy as np
from scipy import sparse

from minipde.boundary_conditions import apply_dirichlet_left, apply_robin_right
from minipde.linear_solvers import solve_linear_system


def interface_conductivity(k_nodes, mean="arithmetic"):
    """Conductividad en los puntos medios entre nodos vecinos."""
    left, right = k_nodes[:-1], k_nodes[1:]
    if mean == "arithmetic":
        return 0.5 * (left + right)
    if mean == "harmonic":
        return 2.0 * left * right / (left + right)
    raise ValueError(f"media desconocida: {mean}")


def _validate(x, k_nodes, q_nodes, h):
    if x.ndim != 1 or x.size < 3:
        raise ValueError("se necesitan al menos 3 nodos en una malla 1D")
    steps = np.diff(x)
    if np.any(steps <= 0):
        raise ValueError("los nodos deben estar en orden creciente")
    if not np.allclose(steps, steps[0]):
        raise ValueError("la malla debe ser uniforme")
    if k_nodes.shape != x.shape or q_nodes.shape != x.shape:
        raise ValueError("k y q deben dar un valor por nodo")
    if np.any(k_nodes <= 0):
        raise ValueError("la conductividad debe ser positiva")
    if h < 0:
        raise ValueError("h no puede ser negativo")


def assemble_diffusion(x, k, q, u0, h, u_inf, mean="arithmetic"):
    """Ensambla el sistema tridiagonal A u = b.

    x: nodos (incluye ambos extremos); k, q: funciones de x.
    Las incógnitas son u en x[1:]; u en x[0] es conocido.
    """
    x = np.asarray(x, float)
    k_nodes = np.asarray(k(x), float) * np.ones_like(x)
    q_nodes = np.asarray(q(x), float) * np.ones_like(x)
    _validate(x, k_nodes, q_nodes, h)

    dx = x[1] - x[0]
    a = interface_conductivity(k_nodes, mean) / dx  # a[i]: entre nodos i e i+1

    # Nodos interiores y último nodo (que solo tiene vecino izquierdo)
    diag = a.copy()
    diag[:-1] += a[1:]
    off = -a[1:]

    # Calor generado en cada celda (la última es media celda)
    b = q_nodes[1:] * dx
    b[-1] *= 0.5

    apply_dirichlet_left(b, a[0], u0)
    apply_robin_right(diag, b, h, u_inf)

    A = sparse.diags([off, diag, off], [-1, 0, 1], format="csr")
    return A, b


def solve_diffusion(x, k, q, u0, h, u_inf, mean="arithmetic", method="thomas"):
    """Resuelve el problema y devuelve la solución y las verificaciones."""
    x = np.asarray(x, float)
    A, b = assemble_diffusion(x, k, q, u0, h, u_inf, mean)
    result = solve_linear_system(A, b, method=method)
    u = np.concatenate(([u0], result.x))
    return {
        "x": x,
        "u": u,
        "residual": float(np.linalg.norm(A @ result.x - b)),
        **energy_balance(x, u, k, q, h, u_inf, mean),
    }


def energy_balance(x, u, k, q, h, u_inf, mean="arithmetic"):
    """Balance global: generado = salida izquierda + salida derecha."""
    dx = x[1] - x[0]
    k_nodes = np.asarray(k(x), float) * np.ones_like(x)
    q_nodes = np.asarray(q(x), float) * np.ones_like(x)
    k_half = interface_conductivity(k_nodes, mean)

    weights = np.full(x.size, dx)
    weights[[0, -1]] = 0.5 * dx
    generated = float(np.sum(weights * q_nodes))
    out_left = float(k_half[0] * (u[1] - u[0]) / dx + q_nodes[0] * 0.5 * dx)
    out_right = float(h * (u[-1] - u_inf))
    return {
        "generated": generated,
        "out_left": out_left,
        "out_right": out_right,
        "balance_defect": generated - out_left - out_right,
    }