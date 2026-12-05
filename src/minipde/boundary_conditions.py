"""Condiciones de contorno para la difusión estacionaria 1D."""


def apply_dirichlet_left(b, a_first, u0):
    """Impone u(0) = u0.

    u0 es conocido, así que su término pasa al lado derecho de la
    ecuación del primer nodo desconocido. a_first = k_{1/2} / dx.
    """
    b[0] += a_first * u0


def apply_robin_right(diag, b, h, u_inf):
    """Impone -k u'(L) = h [u(L) - u_inf] en la media celda del último nodo."""
    diag[-1] += h
    b[-1] += h * u_inf