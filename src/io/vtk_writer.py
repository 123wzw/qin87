"""
VTK 格式输出模块，支持 .vtu 文件输出
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from ..grid_parser import CornerPointGrid


class VTKWriter:
    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def write_snapshot(
        self,
        grid: CornerPointGrid,
        pressure: np.ndarray,
        water_saturation: np.ndarray,
        timestep: int,
        time: float,
        filename: Optional[str] = None,
    ) -> str:
        if filename is None:
            filename = f"simulation_{timestep:06d}.vtu"
        filepath = os.path.join(self.output_dir, filename)
        self._write_vtu(filepath, grid, pressure, water_saturation, time)
        return filepath

    def _write_vtu(
        self,
        filepath: str,
        grid: CornerPointGrid,
        pressure: np.ndarray,
        water_saturation: np.ndarray,
        time: float,
    ) -> None:
        num_cells = grid.num_cells
        centroids = grid.get_cell_centroids()
        all_points = []
        all_cells = []
        cell_point_start = 0

        for k in range(grid.nz):
            for j in range(grid.ny):
                for i in range(grid.nx):
                    idx = i + j * grid.nx + k * grid.nx * grid.ny
                    if not grid.is_active(i, j, k):
                        continue
                    corners = grid.get_cell_corners(i, j, k)
                    for c in range(8):
                        all_points.append(corners[c])
                    hex_connectivity = list(range(cell_point_start, cell_point_start + 8))
                    all_cells.append((12, *hex_connectivity))
                    cell_point_start += 8

        num_points = len(all_points)
        num_active_cells = len(all_cells)
        points_array = np.array(all_points, dtype=np.float64)

        active_pressure = []
        active_sw = []
        active_centroids = []
        for k in range(grid.nz):
            for j in range(grid.ny):
                for i in range(grid.nx):
                    idx = i + j * grid.nx + k * grid.nx * grid.ny
                    if not grid.is_active(i, j, k):
                        continue
                    active_pressure.append(pressure[idx])
                    active_sw.append(water_saturation[idx])
                    active_centroids.append(centroids[idx])

        with open(filepath, "w") as f:
            f.write('<?xml version="1.0"?>\n')
            f.write('<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">\n')
            f.write(f'  <UnstructuredGrid>\n')
            f.write(f'    <Piece NumberOfPoints="{num_points}" NumberOfCells="{num_active_cells}">\n')
            f.write('      <PointData>\n')
            f.write('      </PointData>\n')
            f.write('      <CellData>\n')
            f.write(f'        <DataArray type="Float64" Name="pressure" NumberOfComponents="1" format="ascii">\n')
            f.write("          ")
            f.write(" ".join(f"{p:.6e}" for p in active_pressure))
            f.write("\n")
            f.write('        </DataArray>\n')
            f.write(f'        <DataArray type="Float64" Name="water_saturation" NumberOfComponents="1" format="ascii">\n')
            f.write("          ")
            f.write(" ".join(f"{s:.6f}" for s in active_sw))
            f.write("\n")
            f.write('        </DataArray>\n')
            if grid.porosity is not None:
                active_poro = []
                for k in range(grid.nz):
                    for j in range(grid.ny):
                        for i in range(grid.nx):
                            idx = i + j * grid.nx + k * grid.nx * grid.ny
                            if grid.is_active(i, j, k):
                                active_poro.append(grid.porosity[idx])
                f.write(f'        <DataArray type="Float64" Name="porosity" NumberOfComponents="1" format="ascii">\n')
                f.write("          ")
                f.write(" ".join(f"{p:.6f}" for p in active_poro))
                f.write("\n")
                f.write('        </DataArray>\n')
            f.write('      </CellData>\n')
            f.write('      <Points>\n')
            f.write(f'        <DataArray type="Float64" NumberOfComponents="3" format="ascii">\n')
            f.write("          ")
            for p in points_array:
                f.write(f"{p[0]:.6e} {p[1]:.6e} {p[2]:.6e} ")
            f.write("\n")
            f.write('        </DataArray>\n')
            f.write('      </Points>\n')
            f.write('      <Cells>\n')
            f.write(f'        <DataArray type="Int64" Name="connectivity" format="ascii">\n')
            f.write("          ")
            conn_flat = []
            for cell in all_cells:
                conn_flat.extend(cell[1:])
            f.write(" ".join(str(c) for c in conn_flat))
            f.write("\n")
            f.write('        </DataArray>\n')
            f.write(f'        <DataArray type="Int64" Name="offsets" format="ascii">\n')
            f.write("          ")
            offsets = [8 * (i + 1) for i in range(num_active_cells)]
            f.write(" ".join(str(o) for o in offsets))
            f.write("\n")
            f.write('        </DataArray>\n')
            f.write(f'        <DataArray type="UInt8" Name="types" format="ascii">\n')
            f.write("          ")
            f.write(" ".join("12" for _ in range(num_active_cells))
            f.write("\n")
            f.write('        </DataArray>\n')
            f.write('      </Cells>\n')
            f.write('    </Piece>\n')
            f.write('  </UnstructuredGrid>\n')
            f.write(f'  <FieldData>\n')
            f.write(f'    <DataArray type="Float64" Name="TimeValue" NumberOfTuples="1" format="ascii">\n')
            f.write(f"      {time:.6e}\n")
            f.write('    </DataArray>\n')
            f.write('  </FieldData>\n')
            f.write('</VTKFile>\n')

    def write_pvd(self, timesteps: list, times: list, vtu_files: list, filename: str = "simulation.pvd") -> str:
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w") as f:
            f.write('<?xml version="1.0"?>\n')
            f.write('<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n')
            f.write('  <Collection>\n')
            for ts, t, vtu in zip(timesteps, times, vtu_files):
                f.write(f'    <DataSet timestep="{t:.6e}" group="" part="0" file="{vtu}"/>\n')
            f.write('  </Collection>\n')
            f.write('</VTKFile>\n')
        return filepath
