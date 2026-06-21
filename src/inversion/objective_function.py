"""
目标函数计算模块
计算模拟产量与实际历史数据的误差
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..grid_parser import CornerPointGrid
from .history_data import HistoryData


@dataclass
class ObjectiveFunction:
    history_data: HistoryData
    oil_weight: float = 1.0
    water_weight: float = 1.0
    pressure_weight: float = 0.0
    regularization_weight: float = 1.0e-6
    error_history: List[float] = field(default_factory=list)
    oil_error_history: List[float] = field(default_factory=list)
    water_error_history: List[float] = field(default_factory=list)
    simulated_production: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)

    def compute(
        self,
        simulated_oil_rates: Dict[str, Tuple[np.ndarray, np.ndarray]],
        simulated_water_rates: Dict[str, Tuple[np.ndarray, np.ndarray]],
        simulated_pressures: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
        parameters: Optional[np.ndarray] = None,
        prior_parameters: Optional[np.ndarray] = None,
    ) -> float:
        total_error = 0.0
        oil_error = 0.0
        water_error = 0.0

        for well_name in self.history_data.well_names:
            obs_oil = self.history_data.get_oil_rates(well_name)
            obs_times = self.history_data.get_times(well_name)

            if well_name in simulated_oil_rates:
                sim_times, sim_rates = simulated_oil_rates[well_name]
                interp_oil = np.interp(obs_times, sim_times, sim_rates)
                if np.max(np.abs(obs_oil)) > 0:
                    oil_error += np.sum(((obs_oil - interp_oil) / np.max(np.abs(obs_oil))) ** 2)
                else:
                    oil_error += np.sum((obs_oil - interp_oil) ** 2)

            if well_name in simulated_water_rates:
                obs_water = self.history_data.get_water_rates(well_name)
                sim_times_w, sim_rates_w = simulated_water_rates[well_name]
                interp_water = np.interp(obs_times, sim_times_w, sim_rates_w)
                if np.max(np.abs(obs_water)) > 0:
                    water_error += np.sum(((obs_water - interp_water) / np.max(np.abs(obs_water))) ** 2)
                else:
                    water_error += np.sum((obs_water - interp_water) ** 2)

        total_error = self.oil_weight * oil_error + self.water_weight * water_error

        if simulated_pressures is not None and self.pressure_weight > 0:
            pressure_error = 0.0
            for well_name in self.history_data.well_names:
                obs_pressures = self.history_data.get_pressures(well_name)
                obs_times = self.history_data.get_times(well_name)
                if well_name in simulated_pressures:
                    sim_times_p, sim_p = simulated_pressures[well_name]
                    interp_p = np.interp(obs_times, sim_times_p, sim_p)
                    if np.max(np.abs(obs_pressures)) > 0:
                        pressure_error += np.sum(((obs_pressures - interp_p) / np.max(np.abs(obs_pressures))) ** 2)
            total_error += self.pressure_weight * pressure_error

        if parameters is not None and prior_parameters is not None and self.regularization_weight > 0:
            param_scale = np.abs(prior_parameters) + 1e-12
            reg_term = np.sum(((parameters - prior_parameters) / param_scale) ** 2)
            total_error += self.regularization_weight * reg_term

        self.error_history.append(float(total_error))
        self.oil_error_history.append(float(oil_error))
        self.water_error_history.append(float(water_error))

        return float(total_error)

    def reset_history(self) -> None:
        self.error_history = []
        self.oil_error_history = []
        self.water_error_history = []

    def get_observation_vector(self) -> np.ndarray:
        obs = []
        for well_name in self.history_data.well_names:
            obs.extend(self.history_data.get_oil_rates(well_name).tolist())
            obs.extend(self.history_data.get_water_rates(well_name).tolist())
        return np.array(obs, dtype=np.float64)

    def get_observation_times(self) -> np.ndarray:
        times = []
        for well_name in self.history_data.well_names:
            t = self.history_data.get_times(well_name)
            times.extend(t.tolist())
            times.extend(t.tolist())
        return np.array(times, dtype=np.float64)
