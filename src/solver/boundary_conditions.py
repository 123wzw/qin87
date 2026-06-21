"""
边界条件定义：Dirichlet（定压）和 Neumann（定流量）
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from ..grid_parser import CornerPointGrid


class BoundaryCondition(ABC):
    @abstractmethod
    def apply(self, grid: CornerPointGrid) -> Tuple[np.ndarray, np.ndarray]:
        pass


@dataclass
class DirichletBC(BoundaryCondition):
    value: float
    region: Callable[[np.ndarray], bool]
    variable: str = "pressure"

    def apply(self, grid: CornerPointGrid) -> Tuple[np.ndarray, np.ndarray]:
        centroids = grid.get_cell_centroids()
        dofs = []
        values = []
        for k in range(grid.nz):
            for j in range(grid.ny):
                for i in range(grid.nx):
                    idx = i + j * grid.nx + k * grid.nx * grid.ny
                    if not grid.is_active(i, j, k):
                        continue
                    if self.region(centroids[idx]):
                        dofs.append(idx)
                        values.append(self.value)
        return np.array(dofs, dtype=np.int64), np.array(values, dtype=np.float64)


@dataclass
class NeumannBC(BoundaryCondition):
    value: float
    region: Callable[[np.ndarray], bool]
    variable: str = "pressure"

    def apply(self, grid: CornerPointGrid) -> Tuple[np.ndarray, np.ndarray]:
        centroids = grid.get_cell_centroids()
        dofs = []
        values = []
        for k in range(grid.nz):
            for j in range(grid.ny):
                for i in range(grid.nx):
                    idx = i + j * grid.nx + k * grid.nx * grid.ny
                    if not grid.is_active(i, j, k):
                        continue
                    if self.region(centroids[idx]):
                        dofs.append(idx)
                        values.append(self.value)
        return np.array(dofs, dtype=np.int64), np.array(values, dtype=np.float64)


@dataclass
class BoundaryConditionSet:
    dirichlet_bcs: List[DirichletBC] = field(default_factory=list)
    neumann_bcs: List[NeumannBC] = field(default_factory=list)

    def add_dirichlet(
        self, value: float, region: Callable[[np.ndarray], bool], variable: str = "pressure"
    ) -> None:
        self.dirichlet_bcs.append(DirichletBC(value=value, region=region, variable=variable))

    def add_neumann(
        self, value: float, region: Callable[[np.ndarray], bool], variable: str = "pressure"
    ) -> None:
        self.neumann_bcs.append(NeumannBC(value=value, region=region, variable=variable))

    def get_dirichlet_dofs_values(
        self, grid: CornerPointGrid, variable: str = "pressure"
    ) -> Tuple[np.ndarray, np.ndarray]:
        all_dofs = []
        all_values = []
        for bc in self.dirichlet_bcs:
            if bc.variable != variable:
                continue
            dofs, values = bc.apply(grid)
            all_dofs.extend(dofs)
            all_values.extend(values)
        return np.array(all_dofs, dtype=np.int64), np.array(all_values, dtype=np.float64)

    def get_neumann_terms(
        self, grid: CornerPointGrid, variable: str = "pressure"
    ) -> Tuple[np.ndarray, np.ndarray]:
        all_dofs = []
        all_values = []
        for bc in self.neumann_bcs:
            if bc.variable != variable:
                continue
            dofs, values = bc.apply(grid)
            all_dofs.extend(dofs)
            all_values.extend(values)
        return np.array(all_dofs, dtype=np.int64), np.array(all_values, dtype=np.float64)


def left_boundary(coord: np.ndarray, x_min: float, tol: float = 1e-6) -> bool:
    return abs(coord[0] - x_min) < tol


def right_boundary(coord: np.ndarray, x_max: float, tol: float = 1e-6) -> bool:
    return abs(coord[0] - x_max) < tol


def bottom_boundary(coord: np.ndarray, z_min: float, tol: float = 1e-6) -> bool:
    return abs(coord[2] - z_min) < tol


def top_boundary(coord: np.ndarray, z_max: float, tol: float = 1e-6) -> bool:
    return abs(coord[2] - z_max) < tol
