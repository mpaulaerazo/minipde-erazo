"""Actividad 1: convergencia, caso físico (zapata), figuras y tablas."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # guarda las figuras sin abrir ventanas

import matplotlib.pyplot as plt
import numpy as np

from minipde.models import activity1_cases as case
from minipde.models.diffusion_stationary import solve_diffusion

FIGURES = Path(__file__).resolve().parents[1] / "figures"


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


def solve_manufactured(n):
    x = np.linspace(0.0, case.L, n)
    return solve_diffusion(
        x, case.k, case.q_manufactured, case.U0, case.H, case.U_INF_MANUFACTURED
    )


def solve_footing(n=81, method="thomas"):
    x = np.linspace(0.0, case.L, n)
    return solve_diffusion(
        x, case.k, case.q_physical, case.U0, case.H, case.U_INF_PHYSICAL, method=method
    )


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=200)
    plt.close(fig)


def plot_manufactured(n=21):
    r = solve_manufactured(n)
    fine = np.linspace(0.0, case.L, 400)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(fine, case.u_exact(fine), "-", label="Solución exacta")
    ax.plot(r["x"], r["u"], "o", label=f"Solución numérica (N = {n})")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("u (°C)")
    ax.set_title("Caso manufacturado")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save_figure(fig, "fig1_manufacturada.png")


def plot_convergence(rows):
    dx = np.array([r["dx"] for r in rows])
    e_inf = np.array([r["e_inf"] for r in rows])
    e_l2 = np.array([r["e_l2"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.loglog(dx, e_inf, "o-", label="Error L∞")
    ax.loglog(dx, e_l2, "s-", label="Error L2 discreto")
    ax.loglog(dx, 2.0 * e_inf[0] * (dx / dx[0]) ** 2, "k--", label="Referencia Δx²")
    ax.set_xlabel("Δx (m)")
    ax.set_ylabel("Error (°C)")
    ax.set_title("Estudio de convergencia")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    save_figure(fig, "fig2_convergencia.png")


def plot_footing(r):
    i = np.argmax(r["u"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(r["x"], r["u"], "-", label="Temperatura estacionaria")
    ax.plot(r["x"][i], r["u"][i], "o",
            label=f"Máximo: {r['u'][i]:.1f} °C en x = {r['x'][i]:.2f} m")
    ax.set_xlabel("x (m), desde el fondo hasta la cara superior")
    ax.set_ylabel("u (°C)")
    ax.set_title("Zapata de concreto")
    ax.set_ylim(top=r["u"][i] + 10)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower center")
    save_figure(fig, "fig3_zapata.png")


def save_table(rows):
    with open(FIGURES / "tabla_convergencia.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    FIGURES.mkdir(exist_ok=True)

    rows = convergence_study()
    print("ESTUDIO DE CONVERGENCIA (solución manufacturada)")
    print(f"{'N':>4} {'dx':>9} {'Linf':>11} {'L2':>11} {'p_inf':>6} {'p_L2':>6} "
          f"{'residuo':>10} {'balance':>10}")
    for r in rows:
        print(f"{r['N']:>4} {r['dx']:>9.5f} {r['e_inf']:>11.4e} {r['e_l2']:>11.4e} "
              f"{r['p_inf']:>6.3f} {r['p_l2']:>6.3f} "
              f"{r['residual']:>10.2e} {r['balance']:>10.2e}")

    footing = solve_footing()
    reference = solve_footing(method="sparse_direct")
    i = np.argmax(footing["u"])
    print("\nCASO FÍSICO: ZAPATA (N = 81)")
    print(f"Temperatura máxima:        {footing['u'][i]:.2f} °C en x = {footing['x'][i]:.3f} m")
    print(f"Temperatura cara superior: {footing['u'][-1]:.2f} °C")
    print(f"Calor generado:            {footing['generated']:.2f} W/m^2")
    print(f"Sale por el fondo:         {footing['out_left']:.2f} W/m^2")
    print(f"Sale por la cara superior: {footing['out_right']:.2f} W/m^2")
    print(f"Residuo:                   {footing['residual']:.2e}")
    print(f"Defecto de balance:        {footing['balance_defect']:.2e}")
    print(f"Máx. |Thomas - SciPy|:     {np.max(np.abs(footing['u'] - reference['u'])):.2e}")

    save_table(rows)
    plot_manufactured()
    plot_convergence(rows)
    plot_footing(footing)
    print("\nFiguras y tabla guardadas en la carpeta figures/")


if __name__ == "__main__":
    main()