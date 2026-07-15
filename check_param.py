import numpy as np

from action_estimator_1d import ActionEstimator1D


def check_free_particle():
    estimator = ActionEstimator1D(0, 1, 1, 2, system="free")
    t, path, grid_action, _ = estimator.find_best_grid_path(
        n_t=100, n_x=100, x_min=1, x_max=2
    )
    exact_action = estimator.analytic_action()
    path_error = np.max(np.abs(path - estimator.classical_path(t)))

    assert np.isclose(grid_action, exact_action, atol=1e-12)
    assert path_error < 1e-12
    print("Свободная частица: OK")
    print("  точное действие:", exact_action)
    print("  действие найденного пути:", grid_action)


def check_harmonic_oscillator():
    estimator = ActionEstimator1D(
        0, 1, 1, 2, system="harmonic", omega=0.8
    )
    t, path, grid_action, _ = estimator.find_best_grid_path(
        n_t=100, n_x=400, x_min=1, x_max=2
    )
    exact_action = estimator.analytic_action()
    path_error = np.max(np.abs(path - estimator.classical_path(t)))
    action_error = abs(grid_action - exact_action) / abs(exact_action)

    # Здесь есть погрешности временной и координатной дискретизации.
    assert action_error < 3e-2
    assert path_error < 1e-2
    print("Гармонический осциллятор: OK")
    print("  точное действие:", exact_action)
    print("  действие найденного пути:", grid_action)
    print("  относительная ошибка действия:", f"{100 * action_error:.3f}%")
    print("  максимальная ошибка траектории:", path_error)


def run_checks():
    check_free_particle()
    check_harmonic_oscillator()
    print("Проверки свободной частицы и осциллятора успешно пройдены")


if __name__ == "__main__":
    run_checks()
