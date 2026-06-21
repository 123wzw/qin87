"""
敏感区域定位分析
反演后标出参数调整最大的网格块，对应地质不确定性最大的区域
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..grid_parser import CornerPointGrid
from .base import ParameterVector


@dataclass
class SensitivityAnalyzer:
    grid: CornerPointGrid
    initial_params: ParameterVector
    inverted_params: ParameterVector
    parameter_std: Optional[np.ndarray] = None
    porosity_change: np.ndarray = field(init=False)
    permeability_change: np.ndarray = field(init=False)
    sensitivity_score: np.ndarray = field(init=False)
    top_sensitive_cells: List[int] = field(default_factory=list)

    def __post_init__(self):
        self.compute_sensitivity()

    def compute_sensitivity(self) -> None:
        self.porosity_change = (
            self.inverted_params.porosity - self.initial_params.porosity
        )

        init_k = self.initial_params.permeability[:, 0]
        inv_k = self.inverted_params.permeability[:, 0]
        self.permeability_change = inv_k - init_k

        poro_scale = np.abs(self.initial_params.porosity) + 1e-6
        perm_scale = np.abs(init_k) + 1e-6

        poro_sens = np.abs(self.porosity_change) / poro_scale
        perm_sens = np.abs(self.permeability_change) / perm_scale

        self.sensitivity_score = 0.5 * (poro_sens + perm_sens)

        if self.parameter_std is not None:
            n = self.grid.num_cells
            std_poro = self.parameter_std[:n]
            std_perm = self.parameter_std[n:2 * n] if len(self.parameter_std) > n else np.zeros(n)
            self.sensitivity_score = (
                self.sensitivity_score
                + 0.3 * std_poro / (poro_scale + 1e-6)
                + 0.3 * std_perm / (perm_scale + 1e-6)
            )

        sorted_indices = np.argsort(-self.sensitivity_score)
        self.top_sensitive_cells = sorted_indices.tolist()

    def get_top_sensitive_cells(self, n: int = 10) -> List[Tuple[int, float]]:
        results = []
        for idx in self.top_sensitive_cells[:n]:
            i = idx % self.grid.nx
            j = (idx // self.grid.nx) % self.grid.ny
            k = idx // (self.grid.nx * self.grid.ny)
            score = float(self.sensitivity_score[idx])
            results.append((idx, score))
        return results

    def get_sensitivity_heatmap(self) -> np.ndarray:
        return self.sensitivity_score.copy()

    def get_porosity_change_field(self) -> np.ndarray:
        return self.porosity_change.copy()

    def get_permeability_change_field(self) -> np.ndarray:
        return self.permeability_change.copy()

    def get_cell_ijk(self, cell_idx: int) -> Tuple[int, int, int]:
        i = cell_idx % self.grid.nx
        j = (cell_idx // self.grid.nx) % self.grid.ny
        k = cell_idx // (self.grid.nx * self.grid.ny)
        return i, j, k

    def classify_sensitivity_zones(self, threshold: float = 0.1) -> np.ndarray:
        zones = np.zeros(self.grid.num_cells, dtype=np.int32)
        zones[self.sensitivity_score >= threshold] = 1
        return zones

    def export_sensitivity_report(self, filepath: str, top_n: int = 20) -> None:
        with open(filepath, "w") as f:
            f.write("Sensitivity Analysis Report\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Total cells: {self.grid.num_cells}\n")
            f.write(f"Mean sensitivity score: {np.mean(self.sensitivity_score):.6f}\n")
            f.write(f"Max sensitivity score:  {np.max(self.sensitivity_score):.6f}\n")
            f.write(f"Min sensitivity score:  {np.min(self.sensitivity_score):.6f}\n\n")
            f.write(f"Top {top_n} most sensitive cells:\n")
            f.write(f"{'Index':>8} {'(i,j,k)':>12} {'Score':>12} {'Δφ':>12} {'Δk(mD)':>12}\n")
            f.write("-" * 60 + "\n")
            for idx, score in self.get_top_sensitive_cells(top_n):
                i, j, k = self.get_cell_ijk(idx)
                dphi = self.porosity_change[idx]
                dk = self.permeability_change[idx]
                f.write(f"{idx:>8d} ({i:>2},{j:>2},{k:>2}) {score:>12.6f} {dphi:>12.6f} {dk:>12.3f}\n")
