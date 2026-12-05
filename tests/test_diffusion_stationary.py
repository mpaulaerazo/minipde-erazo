import numpy as np
import pytest

from minipde.models import activity1_cases as case
from minipde.models.diffusion_stationary import assemble_diffusion, solve_diffusion


def constant_source(x):
    return 400.0 * np.ones_like(x)


def no_source(x):
    return np.zeros_like(x)


def test_assembly():
    """A y b coinciden con la matriz armada a mano (5 nodos)."""
    x = np.linspace(0.0, 1.0, 5)
    A, b = assemble_diffusion(x, case.k, constant_source, 20.0, 10.0, 18.0)
    expected_A = [[16.8, -8.0, 0.0, 0.0],
                  [-8.0, 15.2, -7.2, 0.0],
                  [0.0, -7.2, 13.6, -6.4],
                  [0.0, 0.0, -6.4, 16.4]]
    assert np.allclose(A.toarray(), expected_A)
    assert np.allclose(b, [276.0, 100.0, 100.0, 230.0])


def test_boundary_conditions():
    """Dirichlet en x = 0 y balance de la media celda con Robin en x = L."""
    x = np.linspace(0.0, 1.0, 5)
    u = solve_diffusion(x, case.k, constant_source, 20.0, 10.0, 18.0)["u"]
    out_to_air = 10.0 * (u[-1] - 18.0)
    flux_from_left = -6.4 * (u[-1] - u[-2])  # k = 1.6 en el último tramo, dx = 0.25
    assert u[0] == 20.0
    assert out_to_air - flux_from_left == pytest.approx(400.0 * 0.125)


def test_reference_uniform_temperature():
    """Sin fuente y con u_inf = u0, la temperatura es u0 en todas partes."""
    x = np.linspace(0.0, 1.0, 21)
    u = solve_diffusion(x, case.k, no_source, 20.0, 10.0, 20.0)["u"]
    assert np.allclose(u, 20.0)


def test_second_order_convergence():
    errors = []
    for n in (21, 41, 81, 161):
        x = np.linspace(0.0, case.L, n)
        u = solve_diffusion(
            x, case.k, case.q_manufactured, case.U0, case.H, case.U_INF_MANUFACTURED
        )["u"]
        errors.append(np.max(np.abs(u - case.u_exact(x))))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.allclose(orders, 2.0, atol=0.05)


def test_thomas_matches_scipy_and_conserves_energy():
    x = np.linspace(0.0, 1.0, 81)
    args = (x, case.k, constant_source, 20.0, 10.0, 18.0)
    own = solve_diffusion(*args, method="thomas")
    reference = solve_diffusion(*args, method="sparse_direct")
    assert np.allclose(own["u"], reference["u"])
    assert own["residual"] < 1e-8
    assert abs(own["balance_defect"]) < 1e-8


def test_rejects_unordered_nodes():
    x = np.array([0.0, 0.5, 0.25, 1.0])
    with pytest.raises(ValueError):
        assemble_diffusion(x, case.k, constant_source, 20.0, 10.0, 18.0)