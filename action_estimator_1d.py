import numpy as np


class ActionEstimator1D:
    def __init__(self, ta, tb, xa, xb, m=1.0, system="free", omega=None):
        self.ta = ta
        self.tb = tb
        self.xa = xa
        self.xb = xb
        self.m = m
        self.system = system
        self.omega = omega

        if self.tb <= self.ta:
            raise ValueError("Нужно, чтобы tb > ta")

        if self.system not in ["free", "harmonic"]:
            raise ValueError("system должен быть 'free' или 'harmonic'")
        if self.system == "harmonic" and (omega is None or omega <= 0):
            raise ValueError("Для осциллятора нужно задать omega > 0")

    def make_time_grid(self, n_t=100):
        """
        Создает равномерную сетку времени:
        t = [ta, ..., tb]
        """
        if n_t < 2:
            raise ValueError("В сетке времени должно быть хотя бы 2 точки")

        return np.linspace(self.ta, self.tb, n_t)

    def make_position_grid(self, n_x=100, x_min=None, x_max=None):
        """
        Создает равномерную сетку координат x.

        По умолчанию берем отрезок между xa и xb. Для свободной частицы это
        дает сетку, на которой прямая траектория хорошо разрешена.
        """
        if n_x < 2:
            raise ValueError("В сетке координат должно быть хотя бы 2 точки")

        if x_min is None:
            x_min = min(self.xa, self.xb)
        if x_max is None:
            x_max = max(self.xa, self.xb)
        if x_max <= x_min:
            raise ValueError("Нужно, чтобы x_max > x_min")

        return np.linspace(x_min, x_max, n_x)

    def classical_path_free(self, t):
        """
        Аналитическая классическая траектория свободной частицы.
        Для свободной частицы это прямая.
        """
        return self.xa + (self.xb - self.xa) * (t - self.ta) / (self.tb - self.ta)

    def classical_path_harmonic(self, t):
        """Классическая траектория гармонического осциллятора."""
        duration = self.tb - self.ta
        denominator = np.sin(self.omega * duration)
        if np.isclose(denominator, 0.0):
            raise ValueError("Вырожденная краевая задача: sin(omega * (tb-ta)) = 0")
        return (
            self.xa * np.sin(self.omega * (self.tb - t))
            + self.xb * np.sin(self.omega * (t - self.ta))
        ) / denominator

    def classical_path(self, t):
        if self.system == "free":
            return self.classical_path_free(t)
        return self.classical_path_harmonic(t)

    def discrete_action_free(self, x, t):
        """
        Дискретное действие свободной частицы:

        S = integral m/2 * x_dot^2 dt

        Приближенно:

        S ~= m/2 * sum((x[i+1] - x[i])^2 / (t[i+1] - t[i]))
        """
        dt = np.diff(t)
        dx = np.diff(x)

        if np.any(dt <= 0):
            raise ValueError("Времена должны строго возрастать")

        return 0.5 * self.m * np.sum(dx ** 2 / dt)

    def discrete_action_harmonic(self, x, t):
        """Дискретное действие гармонического осциллятора."""
        dt = np.diff(t)

        if np.any(dt <= 0):
            raise ValueError("Времена должны строго возрастать")

        kinetic = 0.5 * self.m * np.sum(np.diff(x) ** 2 / dt)
        potential = 0.5 * self.m * self.omega ** 2 * np.sum(x[:-1] ** 2 * dt)
        return kinetic - potential

    def discrete_action(self, x, t):
        """
        Общий метод для дискретного действия.
        Выбирает формулу в зависимости от системы.
        """
        if self.system == "free":
            return self.discrete_action_free(x, t)
        return self.discrete_action_harmonic(x, t)

    def analytic_action_free(self):
        """
        Аналитическое действие свободной частицы:

        S = m/2 * (xb - xa)^2 / (tb - ta)
        """
        return 0.5 * self.m * (self.xb - self.xa) ** 2 / (self.tb - self.ta)

    def analytic_action_harmonic(self):
        """Аналитическое действие гармонического осциллятора."""
        duration = self.tb - self.ta
        sine = np.sin(self.omega * duration)

        if np.isclose(sine, 0.0):
            raise ValueError(
                "Вырожденная краевая задача: sin(omega * (tb-ta)) = 0"
            )

        return self.m * self.omega / (2 * sine) * (
            (self.xa ** 2 + self.xb ** 2) * np.cos(self.omega * duration)
            - 2 * self.xa * self.xb
        )

    def analytic_action(self):
        """
        Общий метод для аналитического действия.
        """
        if self.system == "free":
            return self.analytic_action_free()
        return self.analytic_action_harmonic()

    def transition_action(self, previous_x, current_x, dt):
        """Действие одного дискретного шага; массивы NumPy допустимы."""
        value = 0.5 * self.m * (current_x - previous_x) ** 2 / dt
        if self.system == "harmonic":
            value -= 0.5 * self.m * self.omega ** 2 * previous_x ** 2 * dt
        return value

    def find_best_grid_path(self, n_t=100, n_x=100, x_min=None, x_max=None):
        """
        Ищет лучшую траекторию на сетке n_t x n_x.

        На каждом внутреннем значении времени разрешены только n_x значений x.
        Полный перебор всех траекторий был бы n_x ** (n_t - 2), поэтому здесь
        используется динамическое программирование: для каждой точки сетки
        храним минимальное действие пути, который приходит в эту точку.
        """
        t = self.make_time_grid(n_t)
        x_grid = self.make_position_grid(n_x, x_min=x_min, x_max=x_max)

        dt = np.diff(t)
        n_layers = len(t)

        costs = np.full((n_layers, n_x), np.inf)
        parents = np.full((n_layers, n_x), -1, dtype=int)

        # Начальная и конечная точки фиксированы, даже если они не лежат точно
        # на x_grid. Внутренние точки выбираются только из x_grid.
        prev_x = np.array([self.xa])
        prev_cost = np.array([0.0])

        for layer in range(1, n_layers):
            current_x = np.array([self.xb]) if layer == n_layers - 1 else x_grid
            current_cost = np.full(len(current_x), np.inf)
            current_parent = np.full(len(current_x), -1, dtype=int)

            transition_costs = prev_cost[:, None] + self.transition_action(
                prev_x[:, None], current_x[None, :], dt[layer - 1]
            )

            best_parents = np.argmin(transition_costs, axis=0)
            current_cost = transition_costs[best_parents, np.arange(len(current_x))]
            current_parent = best_parents

            if layer < n_layers - 1:
                costs[layer] = current_cost
                parents[layer] = current_parent

            prev_x = current_x
            prev_cost = current_cost
            last_parent = current_parent

        best_S = float(prev_cost[0])

        best_x = np.empty(n_layers)
        best_x[0] = self.xa
        best_x[-1] = self.xb

        parent_index = int(last_parent[0])
        for layer in range(n_layers - 2, 0, -1):
            best_x[layer] = x_grid[parent_index]
            parent_index = parents[layer, parent_index]

        return t, best_x, best_S, x_grid


