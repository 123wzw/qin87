"""
简化的 Galerkin 有限元求解器
针对三维六面体网格，使用单元中心有限体积法（有限体积法在油藏模拟中更常用，
这里提供类似有限元的离散化方案）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ..grid_parser import CornerPointGrid


@dataclass
class FEMSolver:
    grid: CornerPointGrid
    _stiffness_matrix: Optional[sparse.csr_matrix] = None
    _neighbors: dict = field(default_factory=dict)
    _face_areas: dict = field(default_factory=dict)
    _transmissibility: dict = field(default_factory=dict)

    def __post_init__(self):
        self._compute_connectivity()

    def _compute_connectivity(self) -> None:
        directions = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        for k in range(self.grid.nz):
            for j in range(self.grid.ny):
                for i in range(self.grid.nx):
                    idx = i + j * self.grid.nx + k * self.grid.nx * self.grid.ny
                    if not self.grid.is_active(i, j, k):
                        continue
                    self._neighbors[idx] = []
                    self._face_areas[idx] = []
                    for di, dj, dk in directions:
                        ni, nj, nk = i + di, j + dj, k + dk
                        if (
                            0 <= ni < self.grid.nx
                            and 0 <= nj < self.grid.ny
                            and 0 <= nk < self.grid.nz
                            and self.grid.is_active(ni, nj, nk)
                        ):
                            nidx = ni + nj * self.grid.nx + nk * self.grid.nx * self.grid.ny
                            self._neighbors[idx].append(nidx)
                            area = self._approximate_face_area(i, j, k, di, dj, dk)
                            self._face_areas[idx].append(area)

    def _approximate_face_area(self, i: int, j: int, k: int, di: int, dj: int, dk: int) -> float:
        if di != 0:
            dx = self._estimate_cell_size(i, j, k, 0)
            dy = self._estimate_cell_size(i, j, k, 1)
            dz = self._estimate_cell_size(i, j, k, 2)
            return dy * dz
        elif dj != 0:
            dx = self._estimate_cell_size(i, j, k, 0)
            dy = self._estimate_cell_size(i, j, k, 1)
            dz = self._estimate_cell_size(i, j, k, 2)
            return dx * dz
        else:
            dx = self._estimate_cell_size(i, j, k, 0)
            dy = self._estimate_cell_size(i, j, k, 1)
            dz = self._estimate_cell_size(i, j, k, 2)
            return dx * dy

    def _estimate_cell_size(self, i: int, j: int, k: int, axis: int) -> float:
        idx = i + j * self.grid.nx + k * self.grid.nx * self.grid.ny
        corners = self.grid.get_cell_corners(i, j, k)
        if axis == 0:
            return np.linalg.norm(corners[1] - corners[0])
        elif axis == 1:
            return np.linalg.norm(corners[2] - corners[0])
        else:
            return np.linalg.norm(corners[4] - corners[0])

    def assemble_stiffness_matrix(
        self, mobility: np.ndarray
    ) -> sparse.csr_matrix:
        num_cells = self.grid.num_cells
        rows = []
        cols = []
        data = []
        volumes = self.grid.get_cell_volumes()

        for cell_id, neighbors in self._neighbors.items():
            if not neighbors:
                continue
            diag_val = 0.0
            for neighbor_id, area in zip(neighbors, self._face_areas[cell_id]):
                dist = self._compute_cell_distance(cell_id, neighbor_id)
                if dist <= 0:
                    continue
                if self.grid.permeability is not None:
                    k_avg = 0.5 * (
                        self.grid.permeability[cell_id, 0]
                        + self.grid.permeability[neighbor_id, 0]
                    )
                else:
                    k_avg = 1.0
                mob_avg = 0.5 * (mobility[cell_id] + mobility[neighbor_id])
                t = k_avg * mob_avg * area / dist
                diag_val += t
                rows.append(cell_id)
                cols.append(neighbor_id)
                data.append(-t)
            rows.append(cell_id)
            cols.append(cell_id)
            data.append(diag_val)

        self._stiffness_matrix = sparse.csr_matrix(
            (data, (rows, cols)), shape=(num_cells, num_cells)
        )
        return self._stiffness_matrix

    def _compute_cell_distance(self, idx1: int, idx2: int) -> float:
        centroids = self.grid.get_cell_centroids()
        return np.linalg.norm(centroids[idx1] - centroids[idx2])

    def assemble_mass_matrix(self, porosity: np.ndarray, compressibility: float) -> sparse.csr_matrix:
        num_cells = self.grid.num_cells
        volumes = self.grid.get_cell_volumes()
        diag = porosity * volumes * compressibility
        return sparse.diags(diag, shape=(num_cells, num_cells), format="csr")

    def apply_dirichlet_bc(
        self,
        A: sparse.csr_matrix,
        b: np.ndarray,
        bc_dofs: np.ndarray,
        bc_values: np.ndarray,
    ) -> tuple:
        A = A.tolil()
        b = b.copy()
        for dof, val in zip(bc_dofs, bc_values):
            if dof >= A.shape[0]:
                continue
            A.rows[dof] = [dof]
            A.data[dof] = [1.0]
            b[dof] = val
            for j in range(A.shape[0]):
                if dof in A.rows[j] and j != dof:
                    col_idx = A.rows[j].index(dof)
                    coeff = A.data[j][col_idx]
                    b[j] -= coeff * val
                    del A.rows[j][col_idx]
                    del A.data[j][col_idx]
        return A.tocsr(), b

    def apply_neumann_bc(self, b: np.ndarray, bc_dofs: np.ndarray, bc_values: np.ndarray) -> np.ndarray:
        b = b.copy()
        for dof, val in zip(bc_dofs, bc_values):
            if dof < len(b):
                b[dof] += val
        return b

    def solve_linear_system(
        self,
        A: sparse.csr_matrix,
        b: np.ndarray,
        x0: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        return spsolve(A, b)
