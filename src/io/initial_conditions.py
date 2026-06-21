"""
初始条件模块，支持均匀初始饱和度和从文件读取的非均匀初始条件
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..grid_parser import CornerPointGrid


class InitialCondition:
    def __init__(self, grid: CornerPointGrid):
        self.grid = grid
        self.pressure: Optional[np.ndarray] = None
        self.water_saturation: Optional[np.ndarray] = None

    def set_uniform(self, pressure: float = 1.0e7, water_saturation: float = 0.2) -> None:
        self.pressure = np.full(self.grid.num_cells, pressure, dtype=np.float64)
        self.water_saturation = np.full(
            self.grid.num_cells, water_saturation, dtype=np.float64
        )

    def load_from_file(self, filepath: str) -> None:
        data = np.loadtxt(filepath, skiprows=1)
        if data.ndim == 1:
            raise ValueError("Initial condition file must have at least 2 columns")
        if data.shape[1] < 2:
            raise ValueError("Initial condition file must have pressure and water_saturation columns")
        if data.shape[0] != self.grid.num_cells:
            raise ValueError(
                f"Initial condition file has {data.shape[0]} rows, expected {self.grid.num_cells}"
            )
        self.pressure = data[:, 0].astype(np.float64)
        self.water_saturation = data[:, 1].astype(np.float64)

    def save_to_file(self, filepath: str) -> None:
        if self.pressure is None or self.water_saturation is None:
            raise ValueError("Initial conditions are not set")
        header = "pressure water_saturation"
        data = np.column_stack([self.pressure, self.water_saturation])
        np.savetxt(filepath, data, header=header, fmt="%.6e")

    def get_pressure(self) -> np.ndarray:
        if self.pressure is None:
            raise ValueError("Pressure initial condition not set")
        return self.pressure.copy()

    def get_water_saturation(self) -> np.ndarray:
        if self.water_saturation is None:
            raise ValueError("Water saturation initial condition not set")
        return self.water_saturation.copy()
