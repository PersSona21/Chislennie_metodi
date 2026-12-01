import json
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt


def load_problem(filename):
    with open(filename, "r", encoding="utf-8") as file:
        data = json.load(file)

    initial = np.asarray(data["initial"], dtype=float)

    if initial.ndim != 1 or initial.size == 0: raise ValueError("некоректные начальные условия")

    x = sp.Symbol("x")
    # создаём сколько то математических переменных u0, u1 ...
    symbols = sp.symbols(f"u0:{len(initial)}")

    if not isinstance(symbols, tuple):
        symbols = (symbols,)

    local_symbols = {"x": x}
    # заносим u0 u1 ... в словарь
    for i, symbol in enumerate(symbols):
        local_symbols[f"u{i}"] = symbol

    if len(data["rhs"]) != len(initial):
        raise ValueError(
            "Количество уравнений должно совпадать "
            "с количеством начальных значений"
        )

    # Получаем математические выражения
    expressions = [
        sp.sympify(expression, locals=local_symbols)
        for expression in data["rhs"]
    ]
    
    # Получаем функции из математических выражений
    functions = [
        # аргументы функции, сама функция (мат выражение), для выполнения использовать numpy
        sp.lambdify((x, *symbols), expression, modules="numpy")
        for expression in expressions
    ]

    # получаем точное решение
    exact_expression = sp.sympify(data["exact"], locals={"x": x})
    exact = sp.lambdify(x, exact_expression, modules="numpy")

    def rhs(x_value, state):
        return np.asarray(
            [func(x_value, *state) for func in functions],
            dtype=float
        )

    return {
        "x0": float(data["x0"]),
        "x_end": float(data["x_end"]),
        "h": float(data["h"]),
        "initial": initial,
        "rhs": rhs,
        "exact": exact
    }


def make_grid(x0, x_end, h):
    if h <= 0: raise ValueError("h должен быть больше 0")
    if x0 > x_end: raise ValueError("x0 должен быть меньше x_end")

    n = round((x_end - x0) / h)
    x = x0 + h * np.arange(n + 1)
    x[-1] = x_end

    return x


def calculate_derivative(f, x, u):
    derivative = np.asarray(f(x, u), dtype=float)

    if derivative.shape != u.shape:
        raise ValueError("Размерности не совпадают")

    if not np.all(np.isfinite(derivative)):
        raise ValueError("Получены некорректные значения производных")

    return derivative

# U(k+1) = U(k) + h * F(x(k), U(k))
def euler(f, initial, x0, x_end, h):
    x = make_grid(x0, x_end, h)

    initial = np.asarray(initial, dtype=float)
    u = np.empty((len(x), len(initial)), dtype=float)

    u[0] = initial

    # U(k+1) = U(k) + h * F(x(k), U(k))
    for i in range(len(x) - 1):
        derivative = calculate_derivative(f, x[i], u[i])
        u[i + 1] = u[i] + h * derivative

    return x, u


def rk4_step(f, x, u, h):
    k1 = calculate_derivative(f, x, u)

    k2 = calculate_derivative(
        f,
        x + h / 2,
        u + h * k1 / 2
    )

    k3 = calculate_derivative(
        f,
        x + h / 2,
        u + h * k2 / 2
    )

    k4 = calculate_derivative(
        f,
        x + h,
        u + h * k3
    )

    return u + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def runge_kutta(f, initial, x0, x_end, h):
    x = make_grid(x0, x_end, h)

    initial = np.asarray(initial, dtype=float)
    u = np.empty((len(x), len(initial)), dtype=float)

    u[0] = initial

    for i in range(len(x) - 1):
        u[i + 1] = rk4_step(f, x[i], u[i], h)

    return x, u


def adams(f, initial, x0, x_end, h):
    x = make_grid(x0, x_end, h)

    initial = np.asarray(initial, dtype=float)
    u = np.empty((len(x), len(initial)), dtype=float)

    u[0] = initial

    for i in range(min(3, len(x) - 1)):
        u[i + 1] = rk4_step(f, x[i], u[i], h)

    for i in range(3, len(x) - 1):
        f0 = calculate_derivative(f, x[i], u[i])
        f1 = calculate_derivative(f, x[i - 1], u[i - 1])
        f2 = calculate_derivative(f, x[i - 2], u[i - 2])
        f3 = calculate_derivative(f, x[i - 3], u[i - 3])

        u[i + 1] = u[i] + h / 24 * (
            55 * f0 - 59 * f1 + 37 * f2 - 9 * f3
        )

    return x, u


def runge_romberg(u_h, u_h2, p):
   return np.abs(u_h - u_h2[::2]) / (2**p - 1)


def plot_solution(x, solutions, exact, x0, x_end, h):
    x_exact = np.linspace(x0, x_end, 500)
    y_exact = np.asarray(exact(x_exact), dtype=float)

    plt.figure(figsize=(10, 6))

    plt.plot(
        x,
        solutions["euler"][:, 0],
        marker="o",
        linestyle="-",
        label=f"Эйлер, h = {h}"
    )

    plt.plot(
        x,
        solutions["rk4"][:, 0],
        marker="o",
        linestyle="-",
        label=f"Рунге-Кутта 4-го порядка, h = {h}"
    )

    plt.plot(
        x,
        solutions["adams"][:, 0],
        marker="o",
        linestyle="-",
        label=f"Адамс 4-го порядка, h = {h}"
    )

    plt.plot(
        x_exact,
        y_exact,
        color="red",
        label="Точное решение"
    )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Сравнение численных методов")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("solution_plot.png", dpi=300)
    plt.show()


def print_results(x, solutions, exact_values, rr_errors):
    print("\nМаксимальные погрешности при шаге h:")

    for name, values in solutions.items():
        error = np.abs(values[:, 0] - exact_values)
        print(f"{name}: {np.max(error):.10e}")

    print("\nОценка погрешности Рунге-Ромберга:")

    for name, errors in rr_errors.items():
        print(f"{name}: {np.max(errors[:, 0]):.10e}")



if __name__ == "__main__":
    data = load_problem("problem.json")

    f = data["rhs"]
    initial = data["initial"]
    x0 = data["x0"]
    x_end = data["x_end"]
    h = data["h"]
    exact = data["exact"]

    x, euler_solution = euler(f, initial, x0, x_end, h)
    _, rk4_solution = runge_kutta(f, initial, x0, x_end, h)
    _, adams_solution = adams(f, initial, x0, x_end, h)

    _, euler_half = euler(f, initial, x0, x_end, h / 2)
    _, rk4_half = runge_kutta(f, initial, x0, x_end, h / 2)
    _, adams_half = adams(f, initial, x0, x_end, h / 2)

    solutions = {
        "euler": euler_solution,
        "rk4": rk4_solution,
        "adams": adams_solution
    }

    rr_errors = {
        "euler": runge_romberg(euler_solution, euler_half, 1),
        "rk4": runge_romberg(rk4_solution, rk4_half, 4),
        "adams": runge_romberg(adams_solution, adams_half, 4)
    }

    exact_values = np.asarray(exact(x), dtype=float)

    print_results(x, solutions, exact_values, rr_errors)

    plot_solution(x, solutions, exact, x0, x_end, h)