import numpy as np

from minipde import max_error, solve_poisson_1d, uniform_grid


def source(x):
    return np.ones_like(x)


def exact_solution(x):
    return x * (3.0 - x) / 2.0


sizes = (21, 41, 81, 161)

print("N,h,error_maximo")

for n in sizes:
    x = uniform_grid(0.0, 1.0, n)
    h = x[1] - x[0]

    numerical = solve_poisson_1d(
        x,
        source,
        left=0.0,
        right=1.0,
    )

    error = max_error(numerical, exact_solution(x))
    print(f"{n},{h:.8e},{error:.8e}")