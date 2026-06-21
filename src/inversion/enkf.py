"""
集合卡尔曼滤波（Ensemble Kalman Filter, EnKF）参数反演器
适合油藏历史拟合这种高维非线性参数反演问题
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .base import ParameterVector, SimulatorWrapper
from .objective_function import ObjectiveFunction


@dataclass
class EnsembleKalmanFilter:
    simulator: SimulatorWrapper
    objective: ObjectiveFunction
    initial_parameters: ParameterVector
    ensemble_size: int = 50
    max_iterations: int = 20
    prior_std_porosity: float = 0.05
    prior_std_permeability: float = 100.0
    observation_noise_std: float = 0.05
    ensemble: List[ParameterVector] = field(default_factory=list)
    error_history: List[float] = field(default_factory=list)
    mean_history: List[np.ndarray] = field(default_factory=list)
    best_member: Optional[ParameterVector] = None
    best_error: float = float("inf")

    def initialize_ensemble(self) -> None:
        self.ensemble = []
        base_vec = self.initial_parameters.to_vector()
        n_params = len(base_vec)
        n_cells = self.initial_parameters.grid.num_cells
        std = np.zeros(n_params, dtype=np.float64)
        idx = 0
        if self.initial_parameters.porosity is not None:
            std[idx:idx + n_cells] = self.prior_std_porosity
            idx += n_cells
        if self.initial_parameters.permeability is not None:
            std[idx:idx + n_cells] = self.prior_std_permeability
        rng = np.random.RandomState(42)
        for _ in range(self.ensemble_size):
            member = self.initial_parameters.copy()
            noise = rng.randn(n_params) * std
            perturbed = base_vec + noise
            member.from_vector(perturbed)
            member.apply_to_grid()
            self.ensemble.append(member)

    def run(self, callback: Optional[Callable] = None) -> ParameterVector:
        if not self.ensemble:
            self.initialize_ensemble()
        self.error_history = []
        self.mean_history = []
        self.best_error = float("inf")

        for iteration in range(self.max_iterations):
            all_oil = []
            all_water = []
            all_errors = []
            all_obs_vectors = []

            for member in self.ensemble:
                oil, water = self.simulator.run_and_get_production(member)
                all_oil.append(oil)
                all_water.append(water)
                err = self.objective.compute(oil, water)
                all_errors.append(err)
                obs_vec = self._pack_observations(oil, water)
                all_obs_vectors.append(obs_vec)

            mean_error = float(np.mean(all_errors))
            self.error_history.append(mean_error)

            best_idx = int(np.argmin(all_errors))
            if all_errors[best_idx] < self.best_error:
                self.best_error = all_errors[best_idx]
                self.best_member = self.ensemble[best_idx].copy()

            param_matrix = np.array([m.to_vector() for m in self.ensemble]).T
            obs_matrix = np.array(all_obs_vectors).T
            self.mean_history.append(np.mean(param_matrix, axis=1))

            self._analysis_step(param_matrix, obs_matrix)

            if callback is not None:
                callback(iteration, self._get_mean_params(), mean_error)

        return self._get_mean_params() if self.best_member is None else self.best_member

    def _analysis_step(self, param_matrix: np.ndarray, obs_matrix: np.ndarray) -> None:
        n_params, n_ens = param_matrix.shape
        n_obs = obs_matrix.shape[0]

        param_mean = np.mean(param_matrix, axis=1, keepdims=True)
        obs_mean = np.mean(obs_matrix, axis=1, keepdims=True)

        param_pert = param_matrix - param_mean
        obs_pert = obs_matrix - obs_mean

        cov_py = param_pert @ obs_pert.T / (n_ens - 1)
        cov_yy = obs_pert @ obs_pert.T / (n_ens - 1)

        obs_noise = (self.observation_noise_std ** 2) * np.eye(n_obs)
        cov_yy_reg = cov_yy + obs_noise

        try:
            kalman_gain = cov_py @ np.linalg.inv(cov_yy_reg)
        except np.linalg.LinAlgError:
            kalman_gain = cov_py @ np.linalg.pinv(cov_yy_reg)

        real_obs = self.objective.get_observation_vector()
        rng = np.random.RandomState(None)

        for i in range(n_ens):
            perturbed_obs = real_obs + rng.randn(n_obs) * self.observation_noise_std
            innovation = perturbed_obs - obs_matrix[:, i]
            param_update = kalman_gain @ innovation
            new_vec = param_matrix[:, i] + param_update
            self.ensemble[i].from_vector(new_vec)
            self.ensemble[i].apply_to_grid()

    def _pack_observations(
        self,
        simulated_oil: Dict[str, Tuple[np.ndarray, np.ndarray]],
        simulated_water: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        packed = []
        obs_times = self.objective.get_observation_times()
        for well_name in self.objective.history_data.well_names:
            if well_name in simulated_oil:
                t, rates = simulated_oil[well_name]
                obs_t = self.objective.history_data.get_times(well_name)
                packed.extend(np.interp(obs_t, t, rates).tolist())
            if well_name in simulated_water:
                t, rates = simulated_water[well_name]
                obs_t = self.objective.history_data.get_times(well_name)
                packed.extend(np.interp(obs_t, t, rates).tolist())
        return np.array(packed, dtype=np.float64)

    def _get_mean_params(self) -> ParameterVector:
        if not self.ensemble:
            return self.initial_parameters.copy()
        mean_vec = np.mean([m.to_vector() for m in self.ensemble], axis=0)
        result = self.initial_parameters.copy()
        result.from_vector(mean_vec)
        result.apply_to_grid()
        return result

    def get_parameter_std(self) -> np.ndarray:
        if not self.ensemble:
            return np.zeros_like(self.initial_parameters.to_vector())
        return np.std(np.array([m.to_vector() for m in self.ensemble]), axis=0)
