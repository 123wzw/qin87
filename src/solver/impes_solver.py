"""
IMPES 时间步进求解器：隐式压力，显式饱和度
包含：
- 压力下界约束（防止负压力）
- 自适应时间步长控制（CFL + 饱和度变化率）
- 正确的井源汇项处理（基于 Peaceman 井模型）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy import sparse

from ..grid_parser import CornerPointGrid
from ..io import CSVWriter, VTKWriter, InitialCondition
from .boundary_conditions import BoundaryConditionSet
from .fem_solver import FEMSolver
from .properties import (
    CapillaryPressure,
    FluidProperties,
    RelativePermeability,
)
from .well_model import PeacemanWellModel, WellType, WellControl


@dataclass
class TimeStepControl:
    dt_min: float = 1.0
    dt_max: float = 864000.0
    dt_init: float = 8640.0
    cfl_number: float = 0.5
    max_saturation_change: float = 0.05
    growth_factor: float = 1.2
    shrink_factor: float = 0.5
    dt: float = 8640.0
    previous_dt: float = 8640.0
    step_number: int = 0

    def reset(self) -> None:
        self.dt = self.dt_init
        self.previous_dt = self.dt_init
        self.step_number = 0


@dataclass
class IMPESSolver:
    grid: CornerPointGrid
    boundary_conditions: BoundaryConditionSet
    fluid_properties: FluidProperties = field(default_factory=FluidProperties)
    relperm: RelativePermeability = field(default_factory=RelativePermeability)
    capillary: CapillaryPressure = field(default_factory=CapillaryPressure)
    well_model: Optional[PeacemanWellModel] = None
    time_control: TimeStepControl = field(default_factory=TimeStepControl)
    total_time: float = 365.0 * 86400.0
    vtk_output_interval: int = 10
    p_min: float = 1.0e5
    max_newton_iterations: int = 50
    newton_tolerance: float = 1e-6
    fem: FEMSolver = field(init=False)
    pressure: np.ndarray = field(init=False)
    water_saturation: np.ndarray = field(init=False)
    time: float = 0.0
    timestep: int = 0
    vtk_writer: Optional[VTKWriter] = None
    csv_writer: Optional[CSVWriter] = None
    _vtu_files: List[str] = field(default_factory=list)
    _timesteps: List[float] = field(default_factory=list)
    _times: List[float] = field(default_factory=list)
    _oil_produced: float = 0.0
    _water_produced: float = 0.0
    _original_oil_in_place: float = 0.0
    parallel_comm: Optional["MPICommunicator"] = None
    _dt_history: List[float] = field(default_factory=list)
    _pressure_history: List[np.ndarray] = field(default_factory=list)

    @property
    def dt(self) -> float:
        return self.time_control.dt

    @dt.setter
    def dt(self, value: float) -> None:
        self.time_control.dt = value

    def initialize(self, initial_condition: InitialCondition) -> None:
        self.fem = FEMSolver(self.grid)
        self.pressure = initial_condition.get_pressure()
        self.water_saturation = initial_condition.get_water_saturation()
        self.time = 0.0
        self.timestep = 0
        self.time_control.reset()

        volumes = self.grid.get_cell_volumes()
        porosity = self.grid.porosity if self.grid.porosity is not None else np.full(self.grid.num_cells, 0.3)
        initial_oil_sat = 1.0 - self.water_saturation - self.relperm.swr
        self._original_oil_in_place = np.sum(porosity * volumes * np.maximum(initial_oil_sat, 0.0))

        if self.well_model is None:
            self.well_model = PeacemanWellModel(self.grid)

    def set_output_writers(self, vtk_writer: VTKWriter, csv_writer: CSVWriter) -> None:
        self.vtk_writer = vtk_writer
        self.csv_writer = csv_writer

    def run(self) -> None:
        self._write_output()
        while self.time < self.total_time:
            self.time_control.dt = min(
                self.time_control.dt,
                self.total_time - self.time,
            )
            success = self.step()
            if not success:
                print(f"  Warning: Time step {self.time_control.dt:.2e} failed, reducing...")
                continue
            self._pressure_history.append(self.pressure.copy())
            self._dt_history.append(self.time_control.dt)
        self.finalize()

    def step(self) -> bool:
        current_dt = self.time_control.dt

        self._solve_pressure(current_dt)

        self.pressure = self.well_model.apply_well_lower_bound(self.pressure, self.p_min)
        self.pressure = np.maximum(self.pressure, self.p_min)

        old_sw = self.water_saturation.copy()
        self._update_saturation(current_dt)

        if not self._check_solution_validity():
            self.time_control.dt = max(
                self.time_control.dt * self.time_control.shrink_factor,
                self.time_control.dt_min,
            )
            self.pressure = self._pressure_history[-1] if self._pressure_history else self.pressure
            self.water_saturation = old_sw
            return False

        max_sw_change = np.max(np.abs(self.water_saturation - old_sw))
        self._adjust_time_step(max_sw_change)

        self.time += current_dt
        self.timestep += 1
        self.time_control.step_number += 1

        self._compute_engineering_metrics()
        if self.timestep % self.vtk_output_interval == 0:
            self._write_output()
        if self.parallel_comm is not None:
            self._exchange_boundary_data()

        return True

    def _check_solution_validity(self) -> bool:
        if np.any(self.pressure < self.p_min * 0.1):
            return False
        if np.any(np.isnan(self.pressure)) or np.any(np.isnan(self.water_saturation)):
            return False
        if np.any(np.isinf(self.pressure)) or np.any(np.isinf(self.water_saturation)):
            return False
        return True

    def _solve_pressure(self, dt: float) -> None:
        mu_o = self.fluid_properties.oil_viscosity_at_pressure(self.pressure)
        mu_w = self.fluid_properties.water_viscosity_at_pressure(self.pressure)
        krw = self.relperm.krw(self.water_saturation)
        kro = self.relperm.kro(self.water_saturation)
        mobility_w = krw / mu_w
        mobility_o = kro / mu_o
        total_mobility = mobility_w + mobility_o

        A, b = self.assemble_pressure_system(
            total_mobility, mobility_w, dt
        )

        bc_dofs, bc_values = self.boundary_conditions.get_dirichlet_dofs_values(self.grid, "pressure")
        if len(bc_dofs) > 0:
            A, b = self.fem.apply_dirichlet_bc(A, b, bc_dofs, bc_values)

        n_dofs, n_values = self.boundary_conditions.get_neumann_terms(self.grid, "pressure")
        if len(n_dofs) > 0:
            b = self.fem.apply_neumann_bc(b, n_dofs, n_values)

        pressure_new = self.fem.solve_linear_system(A, b)
        pressure_new = np.maximum(pressure_new, self.p_min)

        self.pressure = pressure_new

    def assemble_pressure_system(
        self,
        total_mobility: np.ndarray,
        water_mobility: np.ndarray,
        dt: float,
    ) -> Tuple[sparse.csr_matrix, np.ndarray]:
        num_cells = self.grid.num_cells

        K = self.fem.assemble_stiffness_matrix(total_mobility)
        cp = self.fluid_properties.oil_compressibility + self.fluid_properties.water_compressibility
        porosity = self.grid.porosity if self.grid.porosity is not None else np.full(num_cells, 0.3)
        M = self.fem.assemble_mass_matrix(porosity, cp)

        A = M / dt + K
        b = M.dot(self.pressure) / dt

        dpc_dsw = self.capillary.dpc_dsw(self.water_saturation)
        capillary_flux = self._compute_capillary_flux(water_mobility, dpc_dsw)
        b = b + capillary_flux

        if self.well_model is not None:
            mu_o = self.fluid_properties.oil_viscosity_at_pressure(self.pressure)
            mu_w = self.fluid_properties.water_viscosity_at_pressure(self.pressure)
            krw = self.relperm.krw(self.water_saturation)
            kro = self.relperm.kro(self.water_saturation)
            mob_o = kro / mu_o
            mob_w = krw / mu_w
            mob_total = mob_o + mob_w

            rho_o = self.fluid_properties.oil_density_at_pressure(self.pressure)
            rho_w = self.fluid_properties.water_density_at_pressure(self.pressure)
            rho_total = (mob_o * rho_o + mob_w * rho_w) / (mob_total + 1e-20)

            well_source = self.well_model.compute_well_source_terms(
                self.pressure,
                mob_total,
                rho_total,
            )

            for idx in range(len(well_source)):
                b[idx] += well_source[idx]

        return A, b

    def _compute_capillary_flux(self, mobility_w: np.ndarray, dpc_dsw: np.ndarray) -> np.ndarray:
        num_cells = self.grid.num_cells
        flux = np.zeros(num_cells, dtype=np.float64)
        centroids = self.grid.get_cell_centroids()
        for cell_id, neighbors in self.fem._neighbors.items():
            for neighbor_id, area in zip(neighbors, self.fem._face_areas[cell_id]):
                dist = self.fem._compute_cell_distance(cell_id, neighbor_id)
                if dist <= 0:
                    continue
                mob_avg = 0.5 * (mobility_w[cell_id] + mobility_w[neighbor_id])
                dsw = self.water_saturation[neighbor_id] - self.water_saturation[cell_id]
                dpc = 0.5 * (dpc_dsw[cell_id] + dpc_dsw[neighbor_id]) * dsw
                if self.grid.permeability is not None:
                    k_avg = 0.5 * (self.grid.permeability[cell_id, 0] + self.grid.permeability[neighbor_id, 0])
                else:
                    k_avg = 1.0
                t = k_avg * mob_avg * area / dist
                flux[cell_id] += t * dpc
        return flux

    def _update_saturation(self, dt: float) -> None:
        mu_o = self.fluid_properties.oil_viscosity_at_pressure(self.pressure)
        mu_w = self.fluid_properties.water_viscosity_at_pressure(self.pressure)
        krw = self.relperm.krw(self.water_saturation)
        kro = self.relperm.kro(self.water_saturation)
        mobility_w = krw / mu_w
        mobility_o = kro / mu_o

        K_w = self.fem.assemble_stiffness_matrix(mobility_w)
        pressure_flux_w = -K_w.dot(self.pressure)

        pc = self.capillary.pc(self.water_saturation)
        K_pc = self.fem.assemble_stiffness_matrix(mobility_w)
        capillary_flux = K_pc.dot(pc)

        total_flux = pressure_flux_w + capillary_flux

        if self.well_model is not None:
            for well in self.well_model.wells:
                cell_ids = well.get_cell_indices(self.grid)
                for cell_id in cell_ids:
                    if self.grid.actnum is not None and not self.grid.actnum[cell_id]:
                        continue
                    fw = mobility_w[cell_id] / (mobility_w[cell_id] + mobility_o[cell_id] + 1e-20)
                    if well.well_type == WellType.INJECTOR:
                        well_rate = abs(total_flux[cell_id]) if total_flux[cell_id] < 0 else 0.0
                        total_flux[cell_id] += fw * well_rate
                    elif well.well_type == WellType.PRODUCER:
                        well_rate = abs(total_flux[cell_id]) if total_flux[cell_id] > 0 else 0.0
                        total_flux[cell_id] -= fw * well_rate

        porosity = self.grid.porosity if self.grid.porosity is not None else np.full(self.grid.num_cells, 0.3)
        volumes = self.grid.get_cell_volumes()
        accum = porosity * volumes

        sw_new = self.water_saturation + dt * total_flux / (accum + 1e-20)
        sw_new = np.clip(sw_new, self.relperm.swr, 1.0 - self.relperm.sor)
        self.water_saturation = sw_new

    def _adjust_time_step(self, max_sw_change: float) -> None:
        cfl_dt = self._compute_cfl_dt()

        sw_dt = self.time_control.max_saturation_change / max(max_sw_change, 1e-12) * self.time_control.dt

        new_dt = min(cfl_dt, sw_dt)
        new_dt = max(new_dt, self.time_control.dt_min)
        new_dt = min(new_dt, self.time_control.dt_max)

        if new_dt > self.time_control.dt * self.time_control.growth_factor:
            new_dt = self.time_control.dt * self.time_control.growth_factor
        elif new_dt < self.time_control.dt * self.time_control.shrink_factor:
            new_dt = max(new_dt, self.time_control.dt * self.time_control.shrink_factor)

        self.time_control.previous_dt = self.time_control.dt
        self.time_control.dt = new_dt

    def _compute_cfl_dt(self) -> float:
        mu_o = self.fluid_properties.oil_viscosity_at_pressure(self.pressure)
        mu_w = self.fluid_properties.water_viscosity_at_pressure(self.pressure)
        krw = self.relperm.krw(self.water_saturation)
        kro = self.relperm.kro(self.water_saturation)
        mobility_w = krw / mu_w
        mobility_o = kro / mu_o
        total_mobility = mobility_w + mobility_o

        volumes = self.grid.get_cell_volumes()
        min_dt = np.inf

        for cell_id, neighbors in self.fem._neighbors.items():
            if not neighbors:
                continue
            volume = volumes[cell_id]
            if volume <= 0:
                continue
            for neighbor_id, area in zip(neighbors, self.fem._face_areas[cell_id]):
                dist = self.fem._compute_cell_distance(cell_id, neighbor_id)
                if dist <= 0:
                    continue
                if self.grid.permeability is not None:
                    k_avg = 0.5 * (self.grid.permeability[cell_id, 0] + self.grid.permeability[neighbor_id, 0])
                else:
                    k_avg = 1.0
                mob_avg = 0.5 * (total_mobility[cell_id] + total_mobility[neighbor_id])
                t = k_avg * mob_avg * area / dist
                if t > 0:
                    local_dt = self.time_control.cfl_number * volume / t
                    min_dt = min(min_dt, local_dt)

        if np.isinf(min_dt) or min_dt <= 0:
            return self.time_control.dt_max

        return min_dt

    def _compute_engineering_metrics(self) -> None:
        porosity = self.grid.porosity if self.grid.porosity is not None else np.full(self.grid.num_cells, 0.3)
        volumes = self.grid.get_cell_volumes()
        oil_sat = np.maximum(1.0 - self.water_saturation - self.relperm.swr, 0.0)
        current_oil = np.sum(porosity * volumes * oil_sat)
        recovery_factor = 1.0 - current_oil / max(self._original_oil_in_place, 1e-20)

        mu_o = self.fluid_properties.oil_viscosity_at_pressure(self.pressure)
        mu_w = self.fluid_properties.water_viscosity_at_pressure(self.pressure)
        krw = self.relperm.krw(self.water_saturation)
        kro = self.relperm.kro(self.water_saturation)
        mobility_w = krw / mu_w
        mobility_o = kro / mu_o
        water_cut = np.mean(mobility_w / (mobility_w + mobility_o + 1e-20))

        if self.csv_writer is not None:
            self.csv_writer.add_recovery_factor(self.time, recovery_factor)
            self.csv_writer.add_water_cut(self.time, water_cut)

    def _write_output(self) -> None:
        if self.vtk_writer is not None:
            filename = f"simulation_{self.timestep:06d}.vtu"
            filepath = self.vtk_writer.write_snapshot(
                self.grid, self.pressure, self.water_saturation, self.timestep, self.time, filename
            )
            self._vtu_files.append(filename)
            self._timesteps.append(self.timestep)
            self._times.append(self.time)
        if self.csv_writer is not None:
            self.csv_writer.write_all()

    def finalize(self) -> None:
        if self.vtk_writer is not None and len(self._vtu_files) > 0:
            self.vtk_writer.write_pvd(self._timesteps, self._times, self._vtu_files)
        if self.csv_writer is not None:
            self.csv_writer.write_all()

    def _exchange_boundary_data(self) -> None:
        if self.parallel_comm is None:
            return
        self.pressure = self.parallel_comm.exchange_data(self.pressure)
        self.water_saturation = self.parallel_comm.exchange_data(self.water_saturation)
