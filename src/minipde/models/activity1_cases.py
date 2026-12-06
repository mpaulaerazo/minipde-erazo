"""Datos de los casos de la Actividad 1 (L en m, u en °C, q en W/m^3)."""

import numpy as np

L = 1.0
U0 = 20.0
H = 10.0  # coeficiente de convección, W/(m^2 K)


def k(x):
    """Conductividad variable, W/(m K)."""
    return 2.3 - 0.8 * x


# --- Caso manufacturado ---
def u_exact(x):
    return 20.0 + 10.0 * np.sin(np.pi * x)


def q_manufactured(x):
    """q = -(k u')' deducida a partir de u_exact."""
    return 8.0 * np.pi * np.cos(np.pi * x) + np.pi**2 * (23.0 - 8.0 * x) * np.sin(np.pi * x)


# Robin: -k(L) u'(L) = H (u(L) - u_inf)
U_INF_MANUFACTURED = 20.0 - 1.5 * 10.0 * np.pi / H


# --- Caso físico: zapata de concreto (valores supuestos) ---
U_INF_PHYSICAL = 18.0  # aire, °C


def q_physical(x):
    """Calor de hidratación idealizado como uniforme, W/m^3."""
    return 400.0 * np.ones_like(x)