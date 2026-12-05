"""Actividad 1: estudio de convergencia con solución manufacturada."""

import numpy as np

from minipde.models import activity1_cases as case
from minipde.models.diffusion_stationary import solve_diffusion


def convergence_study(node_counts=(21, 41, 81, 161)):
    rows = []
    for n in node_counts:
        x = np.linspace(0.0, case.L, n)
        r = solve_diffusion(
            x, case.k, case.q_manufactured, case.U0, case.H, case.U_INF_MANUFACTURED
        )
        dx = x[1] - x[0]
        error = r["u"] - case.u_exact(x)
        e_inf = np.max(np.abs(error))
        e_l2 = np.sqrt(dx * np.sum(error**2))
        row = {"N": n, "dx": dx, "e_inf": e_inf, "e_l2": e_l2,
               "p_inf": np.nan, "p_l2": np.nan,
               "residual": r["residual"], "balance": r["balance_defect"]}
        if rows:
            prev = rows[-1]
            refinement = np.log(prev["dx"] / dx)
            row["p_inf"] = np.log(prev["e_inf"] / e_inf) / refinement
            row["p_l2"] = np.log(prev["e_l2"] / e_l2) / refinement
        rows.append(row)
    return rows


def main():
    print(f"{'N':>4} {'dx':>9} {'Linf':>11} {'L2':>11} {'p_inf':>6} {'p_L2':>6} "
          f"{'residuo':>10} {'balance':>10}")
    for r in convergence_study():
        print(f"{r['N']:>4} {r['dx']:>9.5f} {r['e_inf']:>11.4e} {r['e_l2']:>11.4e} "
              f"{r['p_inf']:>6.3f} {r['p_l2']:>6.3f} "
              f"{r['residual']:>10.2e} {r['balance']:>10.2e}")


if __name__ == "__main__":
    main()