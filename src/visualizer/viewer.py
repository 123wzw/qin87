"""
基于 PyVista 的 3D 油藏可视化查看器
支持显示油藏网格、饱和度云图、压力云图，支持 x/y/z 轴切片
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False

from ..grid_parser import CornerPointGrid


@dataclass
class ReservoirViewer:
    grid: Optional[CornerPointGrid] = None
    pressure: Optional[np.ndarray] = None
    water_saturation: Optional[np.ndarray] = None
    _pv_grid: Optional["pv.UnstructuredGrid"] = None
    _plotter: Optional["pv.Plotter"] = None
    _slice_widgets: list = field(default_factory=list)

    def load_simulation_data(
        self,
        grid: CornerPointGrid,
        pressure: Optional[np.ndarray] = None,
        water_saturation: Optional[np.ndarray] = None,
    ) -> None:
        self.grid = grid
        self.pressure = pressure
        self.water_saturation = water_saturation
        self._build_pv_grid()

    def load_vtu(self, filepath: str) -> None:
        if not HAS_PYVISTA:
            raise ImportError("PyVista is required for loading VTU files")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"VTU file not found: {filepath}")
        self._pv_grid = pv.read(filepath)

    def _build_pv_grid(self) -> None:
        if not HAS_PYVISTA:
            raise ImportError("PyVista is required for building visualization grid")
        if self.grid is None:
            raise ValueError("Grid must be loaded before building PV grid")

        points = []
        cells = []
        celltypes = []
        active_idx_map = {}
        active_counter = 0
        point_counter = 0

        for k in range(self.grid.nz):
            for j in range(self.grid.ny):
                for i in range(self.grid.nx):
                    idx = i + j * self.grid.nx + k * self.grid.nx * self.grid.ny
                    if not self.grid.is_active(i, j, k):
                        continue
                    active_idx_map[idx] = active_counter
                    active_counter += 1
                    corners = self.grid.get_cell_corners(i, j, k)
                    hex_points = list(range(point_counter, point_counter + 8))
                    for c in range(8):
                        points.append(corners[c])
                    cells.append([8] + hex_points)
                    celltypes.append(12)
                    point_counter += 8

        if not points:
            raise ValueError("No active cells found in grid")

        points_array = np.array(points, dtype=np.float64)
        cells_flat = np.array([item for sublist in cells for item in sublist], dtype=np.int64)
        celltypes_array = np.array(celltypes, dtype=np.uint8)
        self._pv_grid = pv.UnstructuredGrid(cells_flat, celltypes_array, points_array)

        if self.pressure is not None:
            active_pressure = []
            for k in range(self.grid.nz):
                for j in range(self.grid.ny):
                    for i in range(self.grid.nx):
                        idx = i + j * self.grid.nx + k * self.grid.nx * self.grid.ny
                        if self.grid.is_active(i, j, k):
                            active_pressure.append(self.pressure[idx])
            self._pv_grid.cell_data["pressure"] = np.array(active_pressure, dtype=np.float64)

        if self.water_saturation is not None:
            active_sw = []
            for k in range(self.grid.nz):
                for j in range(self.grid.ny):
                    for i in range(self.grid.nx):
                        idx = i + j * self.grid.nx + k * self.grid.nx * self.grid.ny
                        if self.grid.is_active(i, j, k):
                            active_sw.append(self.water_saturation[idx])
            self._pv_grid.cell_data["water_saturation"] = np.array(active_sw, dtype=np.float64)

        if self.grid.porosity is not None:
            active_poro = []
            for k in range(self.grid.nz):
                for j in range(self.grid.ny):
                    for i in range(self.grid.nx):
                        idx = i + j * self.grid.nx + k * self.grid.nx * self.grid.ny
                        if self.grid.is_active(i, j, k):
                            active_poro.append(self.grid.porosity[idx])
            self._pv_grid.cell_data["porosity"] = np.array(active_poro, dtype=np.float64)

    def show_grid(self, show_edges: bool = True, opacity: float = 1.0) -> None:
        self._ensure_plotter()
        if self._pv_grid is None:
            raise ValueError("No grid data available. Load data first.")
        self._plotter.add_mesh(
            self._pv_grid,
            show_edges=show_edges,
            opacity=opacity,
            color="lightgray",
            label="Grid",
        )

    def show_pressure(
        self,
        cmap: str = "viridis",
        show_edges: bool = False,
        opacity: float = 1.0,
    ) -> None:
        self._ensure_plotter()
        if self._pv_grid is None:
            raise ValueError("No grid data available. Load data first.")
        if "pressure" not in self._pv_grid.cell_data:
            raise ValueError("Pressure data not available")
        self._plotter.add_mesh(
            self._pv_grid,
            scalars="pressure",
            cmap=cmap,
            show_edges=show_edges,
            opacity=opacity,
            label="Pressure",
        )
        self._plotter.add_scalar_bar(title="Pressure [Pa]")

    def show_water_saturation(
        self,
        cmap: str = "Blues",
        show_edges: bool = False,
        opacity: float = 1.0,
    ) -> None:
        self._ensure_plotter()
        if self._pv_grid is None:
            raise ValueError("No grid data available. Load data first.")
        if "water_saturation" not in self._pv_grid.cell_data:
            raise ValueError("Water saturation data not available")
        self._plotter.add_mesh(
            self._pv_grid,
            scalars="water_saturation",
            cmap=cmap,
            show_edges=show_edges,
            opacity=opacity,
            label="Water Saturation",
            clim=[0.0, 1.0],
        )
        self._plotter.add_scalar_bar(title="Water Saturation")

    def add_slice_x(self, position: Optional[float] = None) -> None:
        self._ensure_plotter()
        if self._pv_grid is None:
            raise ValueError("No grid data available. Load data first.")
        bounds = self._pv_grid.bounds
        if position is None:
            position = 0.5 * (bounds[0] + bounds[1])
        normal = [1, 0, 0]
        origin = [position, 0.5 * (bounds[2] + bounds[3]), 0.5 * (bounds[4] + bounds[5])]
        self._plotter.add_mesh_clip_plane(
            self._pv_grid, normal=normal, origin=origin, invert_clip=False
        )

    def add_slice_y(self, position: Optional[float] = None) -> None:
        self._ensure_plotter()
        if self._pv_grid is None:
            raise ValueError("No grid data available. Load data first.")
        bounds = self._pv_grid.bounds
        if position is None:
            position = 0.5 * (bounds[2] + bounds[3])
        normal = [0, 1, 0]
        origin = [0.5 * (bounds[0] + bounds[1]), position, 0.5 * (bounds[4] + bounds[5])]
        self._plotter.add_mesh_clip_plane(
            self._pv_grid, normal=normal, origin=origin, invert_clip=False
        )

    def add_slice_z(self, position: Optional[float] = None) -> None:
        self._ensure_plotter()
        if self._pv_grid is None:
            raise ValueError("No grid data available. Load data first.")
        bounds = self._pv_grid.bounds
        if position is None:
            position = 0.5 * (bounds[4] + bounds[5])
        normal = [0, 0, 1]
        origin = [0.5 * (bounds[0] + bounds[1]), 0.5 * (bounds[2] + bounds[3]), position]
        self._plotter.add_mesh_clip_plane(
            self._pv_grid, normal=normal, origin=origin, invert_clip=False
        )

    def add_slice_widget(self) -> None:
        self._ensure_plotter()
        if self._pv_grid is None:
            raise ValueError("No grid data available. Load data first.")
        widget = self._plotter.add_plane_widget(
            self._slice_callback,
            normal="z",
            origin_translation=True,
        )
        self._slice_widgets.append(widget)

    def _slice_callback(self, normal, origin) -> None:
        pass

    def set_background(self, color: str = "white") -> None:
        self._ensure_plotter()
        self._plotter.set_background(color)

    def show_axes(self) -> None:
        self._ensure_plotter()
        self._plotter.add_axes()

    def show_grid_lines(self) -> None:
        self._ensure_plotter()
        self._plotter.show_grid()

    def screenshot(self, filepath: str) -> None:
        self._ensure_plotter()
        self._plotter.screenshot(filepath)

    def show(self, title: str = "Reservoir Viewer") -> None:
        self._ensure_plotter()
        self._plotter.add_legend()
        self._plotter.show(title=title)

    def close(self) -> None:
        if self._plotter is not None:
            self._plotter.close()
            self._plotter = None

    def _ensure_plotter(self) -> None:
        if not HAS_PYVISTA:
            raise ImportError("PyVista is required for visualization")
        if self._plotter is None:
            self._plotter = pv.Plotter()
