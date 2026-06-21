"""
Corner Point Grid 数据结构定义
Corner Point Grid 是油藏行业标准的网格格式
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class CornerPointGrid:
    nx: int
    ny: int
    nz: int
    coord: np.ndarray
    zcorn: np.ndarray
    porosity: Optional[np.ndarray] = None
    permeability: Optional[np.ndarray] = None
    actnum: Optional[np.ndarray] = None

    @property
    def num_cells(self) -> int:
        return self.nx * self.ny * self.nz

    @property
    def num_pillars(self) -> int:
        return (self.nx + 1) * (self.ny + 1)

    def get_cell_corners(self, i: int, j: int, k: int) -> np.ndarray:
        idx = i + j * self.nx + k * self.nx * self.ny
        return self._extract_cell_corners(i, j, k, idx)

    def _extract_cell_corners(self, i: int, j: int, k: int, idx: int) -> np.ndarray:
        corners = np.zeros((8, 3), dtype=np.float64)
        pillar_indices = [
            (i, j),
            (i + 1, j),
            (i, j + 1),
            (i + 1, j + 1),
        ]
        zcorn_base = idx * 8
        z_indices = [0, 4, 1, 5, 2, 6, 3, 7]

        for corner_id in range(8):
            pillar_ij = pillar_indices[corner_id // 2]
            z_layer = corner_id % 2
            pidx = pillar_ij[0] + pillar_ij[1] * (self.nx + 1)
            z = self.zcorn[zcorn_base + z_indices[corner_id]]
            if z_layer == 0:
                x0, y0, z0 = self.coord[pidx * 6:pidx * 6 + 3]
                x1, y1, z1 = self.coord[pidx * 6 + 3:pidx * 6 + 6]
            else:
                x0, y0, z0 = self.coord[pidx * 6 + 3:pidx * 6 + 6]
                x1, y1, z1 = self.coord[pidx * 6:pidx * 6 + 3]
            if z1 != z0:
                t = (z - z0) / (z1 - z0)
                x = x0 + t * (x1 - x0)
                y = y0 + t * (y1 - y0)
            else:
                x = x0
                y = y0
            corners[corner_id] = [x, y, z]
        return corners

    def get_cell_centroids(self) -> np.ndarray:
        centroids = np.zeros((self.num_cells, 3), dtype=np.float64)
        for k in range(self.nz):
            for j in range(self.ny):
                for i in range(self.nx):
                    idx = i + j * self.nx + k * self.nx * self.ny
                    corners = self._extract_cell_corners(i, j, k, idx)
                    centroids[idx] = np.mean(corners, axis=0)
        return centroids

    def get_cell_volumes(self) -> np.ndarray:
        volumes = np.zeros(self.num_cells, dtype=np.float64)
        for k in range(self.nz):
            for j in range(self.ny):
                for i in range(self.nx):
                    idx = i + j * self.nx + k * self.nx * self.ny
                    volumes[idx] = self._compute_cell_volume(i, j, k, idx)
        return volumes

    def _compute_cell_volume(self, i: int, j: int, k: int, idx: int) -> float:
        corners = self._extract_cell_corners(i, j, k, idx)
        return self._hexahedron_volume(corners)

    @staticmethod
    def _hexahedron_volume(corners: np.ndarray) -> float:
        v0 = corners[0]
        v1 = corners[1] - v0
        v2 = corners[2] - v0
        v3 = corners[4] - v0
        return abs(np.dot(v1, np.cross(v2, v3)))

    def is_active(self, i: int, j: int, k: int) -> bool:
        if self.actnum is None:
            return True
        idx = i + j * self.nx + k * self.nx * self.ny
        return bool(self.actnum[idx])


class GrdeclParser:
    def __init__(self):
        self.grid: Optional[CornerPointGrid] = None
        self._keywords: dict = {}

    def parse(self, filepath: str) -> CornerPointGrid:
        with open(filepath, "r") as f:
            content = f.read()
        self._parse_content(content)
        self._build_grid()
        return self.grid

    def _parse_content(self, content: str) -> None:
        lines = content.split("\n")
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("--"):
                i += 1
                continue
            if line.startswith("SPECGRID"):
                i, values = self._parse_keyword_body(lines, i + 1)
                self._keywords["SPECGRID"] = values
            elif line.startswith("COORD"):
                i, values = self._parse_keyword_body(lines, i + 1, numeric=True)
                self._keywords["COORD"] = values
            elif line.startswith("ZCORN"):
                i, values = self._parse_keyword_body(lines, i + 1, numeric=True)
                self._keywords["ZCORN"] = values
            elif line.startswith("PORO"):
                i, values = self._parse_keyword_body(lines, i + 1, numeric=True)
                self._keywords["PORO"] = values
            elif line.startswith("PERMX"):
                i, values = self._parse_keyword_body(lines, i + 1, numeric=True)
                self._keywords["PERMX"] = values
            elif line.startswith("PERMY"):
                i, values = self._parse_keyword_body(lines, i + 1, numeric=True)
                self._keywords["PERMY"] = values
            elif line.startswith("PERMZ"):
                i, values = self._parse_keyword_body(lines, i + 1, numeric=True)
                self._keywords["PERMZ"] = values
            elif line.startswith("ACTNUM"):
                i, values = self._parse_keyword_body(lines, i + 1, numeric=True)
                self._keywords["ACTNUM"] = values
            else:
                i += 1

    def _parse_keyword_body(
        self, lines: list, start_line: int, numeric: bool = False
    ) -> tuple:
        values = []
        i = start_line
        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("--"):
                i += 1
                continue
            if line.startswith("/"):
                i += 1
                break
            tokens = line.replace("*", " ").split()
            for token in tokens:
                if token == "/":
                    return i + 1, values
                if numeric:
                    try:
                        if "*" in token:
                            parts = token.split("*")
                            count = int(parts[0])
                            val = float(parts[1])
                            values.extend([val] * count)
                        else:
                            values.append(float(token))
                    except (ValueError, IndexError):
                        continue
                else:
                    values.append(token)
            i += 1
        return i, values

    def _build_grid(self) -> None:
        spec = self._keywords.get("SPECGRID", [])
        if len(spec) >= 3:
            nx = int(float(spec[0]))
            ny = int(float(spec[1]))
            nz = int(float(spec[2]))
        else:
            nx = ny = nz = 1

        coord = np.array(self._keywords.get("COORD", []), dtype=np.float64)
        zcorn = np.array(self._keywords.get("ZCORN", []), dtype=np.float64)
        porosity = None
        if "PORO" in self._keywords:
            porosity = np.array(self._keywords["PORO"], dtype=np.float64)

        permeability = None
        if "PERMX" in self._keywords:
            permx = np.array(self._keywords["PERMX"], dtype=np.float64)
            permy = np.array(
                self._keywords.get("PERMY", self._keywords["PERMX"]), dtype=np.float64
            )
            permz = np.array(
                self._keywords.get("PERMZ", self._keywords["PERMX"]), dtype=np.float64
            )
            permeability = np.column_stack([permx, permy, permz])

        actnum = None
        if "ACTNUM" in self._keywords:
            actnum = np.array(self._keywords["ACTNUM"], dtype=np.int32)

        self.grid = CornerPointGrid(
            nx=nx,
            ny=ny,
            nz=nz,
            coord=coord,
            zcorn=zcorn,
            porosity=porosity,
            permeability=permeability,
            actnum=actnum,
        )


def create_simple_cartesian_grid(
    nx: int, ny: int, nz: int, dx: float = 1.0, dy: float = 1.0, dz: float = 1.0
) -> CornerPointGrid:
    num_pillars = (nx + 1) * (ny + 1)
    coord = np.zeros(num_pillars * 6, dtype=np.float64)
    for j in range(ny + 1):
        for i in range(nx + 1):
            pidx = i + j * (nx + 1)
            x = i * dx
            y = j * dy
            coord[pidx * 6] = x
            coord[pidx * 6 + 1] = y
            coord[pidx * 6 + 2] = 0.0
            coord[pidx * 6 + 3] = x
            coord[pidx * 6 + 4] = y
            coord[pidx * 6 + 5] = nz * dz

    num_cells = nx * ny * nz
    zcorn = np.zeros(num_cells * 8, dtype=np.float64)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                idx = i + j * nx + k * nx * ny
                z_base = k * dz
                z_top = (k + 1) * dz
                zcorn[idx * 8] = z_base
                zcorn[idx * 8 + 1] = z_base
                zcorn[idx * 8 + 2] = z_base
                zcorn[idx * 8 + 3] = z_base
                zcorn[idx * 8 + 4] = z_top
                zcorn[idx * 8 + 5] = z_top
                zcorn[idx * 8 + 6] = z_top
                zcorn[idx * 8 + 7] = z_top

    porosity = np.full(num_cells, 0.3, dtype=np.float64)
    permeability = np.full((num_cells, 3), 100.0, dtype=np.float64)
    actnum = np.ones(num_cells, dtype=np.int32)

    return CornerPointGrid(
        nx=nx,
        ny=ny,
        nz=nz,
        coord=coord,
        zcorn=zcorn,
        porosity=porosity,
        permeability=permeability,
        actnum=actnum,
    )
