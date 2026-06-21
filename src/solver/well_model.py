"""
井模型模块，包含 Peaceman 井指数计算
针对 Corner Point Grid 非规则六面体，使用精确的体积加权形心计算
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

from ..grid_parser import CornerPointGrid


class WellType(Enum):
    INJECTOR = "injector"
    PRODUCER = "producer"


class WellControl(Enum):
    RATE = "rate"
    BHP = "bhp"


@dataclass
class Well:
    name: str
    ijk_indices: List[Tuple[int, int, int]]
    well_type: WellType
    control_mode: WellControl
    target_value: float
    wellbore_radius: float = 0.1
    skin_factor: float = 0.0
    _well_indices: np.ndarray = field(init=False)
    _cell_centroids: np.ndarray = field(init=False)

    def __post_init__(self):
        self._well_indices = np.zeros(len(self.ijk_indices), dtype=np.float64)
        self._cell_centroids = np.zeros((len(self.ijk_indices), 3), dtype=np.float64)

    def get_cell_indices(self, grid: CornerPointGrid) -> List[int]:
        cell_ids = []
        for i, j, k in self.ijk_indices:
            idx = i + j * grid.nx + k * grid.nx * grid.ny
            cell_ids.append(idx)
        return cell_ids


@dataclass
class PeacemanWellModel:
    grid: CornerPointGrid
    wells: List[Well] = field(default_factory=list)
    _gravity: float = 9.81

    def add_well(
        self,
        name: str,
        ijk_indices: List[Tuple[int, int, int]],
        well_type: WellType,
        control_mode: WellControl,
        target_value: float,
        wellbore_radius: float = 0.1,
        skin_factor: float = 0.0,
    ) -> Well:
        well = Well(
            name=name,
            ijk_indices=ijk_indices,
            well_type=well_type,
            control_mode=control_mode,
            target_value=target_value,
            wellbore_radius=wellbore_radius,
            skin_factor=skin_factor,
        )
        self.wells.append(well)
        self._compute_well_index(well)
        return well

    def _compute_well_index(self, well: Well) -> None:
        for well_layer, (i, j, k) in enumerate(well.ijk_indices):
            idx = i + j * self.grid.nx + k * self.grid.nx * self.grid.ny
            wi = self.compute_index(i, j, k, well.wellbore_radius, well.skin_factor)
            well._well_indices[well_layer] = wi
            well._cell_centroids[well_layer] = self._compute_cell_centroid(i, j, k)

    def compute_index(
        self,
        i: int,
        j: int,
        k: int,
        wellbore_radius: float,
        skin_factor: float = 0.0,
    ) -> float:
        idx = i + j * self.grid.nx + k * self.grid.nx * self.grid.ny

        if not self.grid.is_active(i, j, k):
            return 0.0

        if self.grid.permeability is None:
            kx = ky = 100.0
        else:
            kx = self.grid.permeability[idx, 0]
            ky = self.grid.permeability[idx, 1]

        kx = max(kx, 1e-12)
        ky = max(ky, 1e-12)

        dx, dy = self._compute_grid_block_size(i, j, k)
        dx = max(dx, 1e-12)
        dy = max(dy, 1e-12)

        h = self._compute_block_thickness(i, j, k)
        h = max(h, 1e-12)

        k_eq = np.sqrt(kx * ky)

        r0 = 0.28 * np.sqrt(
            (np.sqrt(ky / kx) * dx**2) + (np.sqrt(kx / ky) * dy**2)
        ) / (
            (ky / kx) ** (1.0 / 4.0) + (kx / ky) ** (1.0 / 4.0)
        )
        r0 = max(r0, 1e-12)
        rw = max(wellbore_radius, 1e-12)

        perm_conversion = 9.869233e-16

        wi = (
            2.0 * np.pi * k_eq * perm_conversion * h
        ) / (
            np.log(r0 / rw) + skin_factor
        )

        return max(wi, 0.0)

    def _compute_cell_centroid(self, i: int, j: int, k: int) -> np.ndarray:
        idx = i + j * self.grid.nx + k * self.grid.nx * self.grid.ny
        corners = self.grid.get_cell_corners(i, j, k)
        return self._hexahedron_centroid(corners)

    @staticmethod
    def _hexahedron_centroid(corners: np.ndarray) -> np.ndarray:
        centroid = np.zeros(3, dtype=np.float64)
        total_volume = 0.0

        tetrahedra = [
            [0, 2, 1, 5],
            [0, 2, 5, 6],
            [0, 6, 5, 4],
            [0, 6, 4, 7],
            [0, 3, 2, 6],
            [0, 3, 6, 7],
        ]

        for tet in tetrahedra:
            p0 = corners[tet[0]]
            p1 = corners[tet[1]]
            p2 = corners[tet[2]]
            p3 = corners[tet[3]]

            volume = abs(np.dot(p1 - p0, np.cross(p2 - p0, p3 - p0))) / 6.0
            if volume > 1e-20:
                centroid += volume * (p0 + p1 + p2 + p3) / 4.0
                total_volume += volume

        if total_volume > 1e-20:
            centroid /= total_volume
        else:
            centroid = np.mean(corners, axis=0)

        return centroid

    def _compute_grid_block_size(self, i: int, j: int, k: int) -> Tuple[float, float]:
        corners = self.grid.get_cell_corners(i, j, k)

        x_coords = corners[:, 0]
        y_coords = corners[:, 1]

        x_min = np.min(x_coords)
        x_max = np.max(x_coords)
        y_min = np.min(y_coords)
        y_max = np.max(y_coords)

        dx = x_max - x_min
        dy = y_max - y_min

        return dx, dy

    def _compute_block_thickness(self, i: int, j: int, k: int) -> float:
        corners = self.grid.get_cell_corners(i, j, k)
        z_coords = corners[:, 2]
        z_min = np.min(z_coords)
        z_max = np.max(z_coords)
        return z_max - z_min

    def compute_well_source_terms(
        self,
        pressure: np.ndarray,
        mobility: np.ndarray,
        density: np.ndarray,
    ) -> np.ndarray:
        num_cells = self.grid.num_cells
        source = np.zeros(num_cells, dtype=np.float64)

        for well in self.wells:
            cell_ids = well.get_cell_indices(self.grid)
            well_indices = well._well_indices

            if well.control_mode == WellControl.RATE:
                total_wi = np.sum(well_indices)
                if total_wi < 1e-20:
                    continue

                for cell_id, wi in zip(cell_ids, well_indices):
                    if self.grid.actnum is not None and not self.grid.actnum[cell_id]:
                        continue
                    mob = max(mobility[cell_id], 1e-20)
                    well_rate = well.target_value * wi / total_wi
                    source[cell_id] += well_rate

            elif well.control_mode == WellControl.BHP:
                for cell_id, wi, centroid in zip(
                    cell_ids, well_indices, well._cell_centroids
                ):
                    if self.grid.actnum is not None and not self.grid.actnum[cell_id]:
                        continue
                    mob = max(mobility[cell_id], 1e-20)
                    rho = density[cell_id]

                    dp = well.target_value - pressure[cell_id]

                    well_rate = wi * mob * dp

                    if well.well_type == WellType.PRODUCER:
                        well_rate = -abs(well_rate)
                    else:
                        well_rate = abs(well_rate)

                    source[cell_id] += well_rate

        return source

    def apply_well_lower_bound(self, pressure: np.ndarray, p_min: float = 100000.0) -> np.ndarray:
        pressure_new = pressure.copy()
        for well in self.wells:
            if well.well_type == WellType.PRODUCER and well.control_mode == WellControl.BHP:
                cell_ids = well.get_cell_indices(self.grid)
                for cell_id in cell_ids:
                    if self.grid.actnum is not None and not self.grid.actnum[cell_id]:
                        continue
                    pressure_new[cell_id] = max(pressure_new[cell_id], p_min)
        return np.maximum(pressure_new, p_min)
