"""
梯度下降法参数反演器
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .base import ParameterVector, SimulatorWrapper
from .objective_function import ObjectiveFunction


@dataclass
class GradientDescentInverter:
    simulator: SimulatorWrapper
    objective: ObjectiveFunction
    initial_parameters: ParameterVector
    learning_rate: float = 0.01
    max_iterations: int = 50
    tolerance: float = 1e-6
    finite_difference_step: float = 1e-3
    parameter_history: List[np.ndarray] = field(default_factory=list)
    error_history: List[float] = field(default_factory=list)
    best_parameters: Optional[ParameterVector] = None
    best_error: float = float("inf")

    def run(self, callback: Optional[Callable] = None) -> ParameterVector:
        current_params = self.initial_parameters.copy()
        self.parameter_history = []
        self.error_history = []
        self.best_error = float("inf")

        for iteration in range(self.max_iterations):
            sim_oil, sim_water = self.simulator.run_and_get_production(current_params)
            error = self.objective.compute(
                sim_oil, sim_water,
                parameters=current_params.to_vector(),
                prior_parameters=self.initial_parameters.to_vector(),
            )

            self.parameter_history.append(current_params.to_vector())
            self.error_history.append(error)

            if error < self.best_error:
                self.best_error = error
                self.best_parameters = current_params.copy()

            if len(self.error_history) > 1:
                error_change = abs(self.error_history[-2] - self.error_history[-1])
                if error_change < self.tolerance:
                    break

            gradient = self._compute_gradient(current_params)
            param_vec = current_params.to_vector()
            step_size = self.learning_rate / (np.linalg.norm(gradient) + 1e-12)
            new_vec = param_vec - step_size * gradient
            current_params.from_vector(new_vec)
            current_params.apply_to_grid()

            if callback is not None:
                callback(iteration, current_params, error, gradient)

        if self.best_parameters is not None:
            self.best_parameters.apply_to_grid()
            return self.best_parameters
        return current_params

    def _compute_gradient(self, params: ParameterVector) -> np.ndarray:
        param_vec = params.to_vector()
        n_params = len(param_vec)
        gradient = np.zeros(n_params, dtype=np.float64)

        base_oil, base_water = self.simulator.run_and_get_production(params)
        base_error = self.objective.compute(base_oil, base_water)

        for i in range(n_params):
            params_plus = params.copy()
            vec_plus = param_vec.copy()
            h = max(abs(vec_plus[i]) * self.finite_difference_step, self.finite_difference_step)
            vec_plus[i] += h
            params_plus.from_vector(vec_plus)
            oil_plus, water_plus = self.simulator.run_and_get_production(params_plus)
            error_plus = self.objective.compute(oil_plus, water_plus)

            params_minus = params.copy()
            vec_minus = param_vec.copy()
            vec_minus[i] -= h
            params_minus.from_vector(vec_minus)
            oil_minus, water_minus = self.simulator.run_and_get_production(params_minus)
            error_minus = self.objective.compute(oil_minus, water_minus)

            gradient[i] = (error_plus - error_minus) / (2.0 * h + 1e-20)

        return gradient
