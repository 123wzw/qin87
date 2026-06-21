"""
参数反演基类和工具
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..grid_parser import CornerPointGrid
from ..io import InitialCondition, VTKWriter, CSVWriter
from ..solver import (
    BoundaryConditionSet,
    CapillaryPressure,
    FluidProperties,
    IMPESSolver,
    PeacemanWellModel,
    RelativePermeability,
)


@dataclass
class ParameterVector:
    grid: CornerPointGrid
    porosity: np.ndarray
    permeability: np.ndarray
    porosity_bounds: Tuple[float, float] = (0.01, 0.5)
    permeability_bounds: Tuple[float, float] = (0.01, 10000.0)

    @classmethod
    def from_grid(cls, grid: CornerPointGrid) -> "ParameterVector":
        if grid.porosity is None:
            porosity = np.full(grid.num_cells, 0.3)
        else:
            porosity = grid.porosity.copy()
        if grid.permeability is None:
            permeability = np.full((grid.num_cells, 3), 100.0)
        else:
            permeability = grid.permeability.copy()
        return cls(grid=grid, porosity=porosity, permeability=permeability)

    def to_vector(self, invert_porosity: bool = True, invert_permeability: bool = True) -> np.ndarray:
        parts = []
        if invert_porosity:
            parts.append(self.porosity.copy())
        if invert_permeability:
            parts.append(self.permeability[:, 0].copy())
        return np.concatenate(parts)

    def from_vector(self, vec: np.ndarray, invert_porosity: bool = True, invert_permeability: bool = True) -> None:
        idx = 0
        if invert_porosity:
            n = self.grid.num_cells
            self.porosity = np.clip(vec[idx:idx + n], *self.porosity_bounds)
            idx += n
        if invert_permeability:
            n = self.grid.num_cells
            k = np.clip(vec[idx:idx + n], *self.permeability_bounds)
            self.permeability = np.column_stack([k, k, k])

    def apply_to_grid(self) -> None:
        self.grid.porosity = self.porosity.copy()
        self.grid.permeability = self.permeability.copy()

    def copy(self) -> "ParameterVector":
        return ParameterVector(
            grid=self.grid,
            porosity=self.porosity.copy(),
            permeability=self.permeability.copy(),
            porosity_bounds=self.porosity_bounds,
            permeability_bounds=self.permeability_bounds,
        )


class SimulatorWrapper:
    def __init__(
        self,
        grid_template: CornerPointGrid,
        boundary_conditions: BoundaryConditionSet,
        initial_condition: InitialCondition,
        well_model: PeacemanWellModel,
        total_time: float,
        output_interval: int = 5,
        fluid_properties: Optional[FluidProperties] = None,
        relperm: Optional[RelativePermeability] = None,
        capillary: Optional[CapillaryPressure] = None,
    ):
        self.grid_template = grid_template
        self.boundary_conditions = boundary_conditions
        self.initial_condition = initial_condition
        self.well_model = well_model
        self.total_time = total_time
        self.output_interval = output_interval
        self.fluid_properties = fluid_properties or FluidProperties()
        self.relperm = relperm or RelativePermeability()
        self.capillary = capillary or CapillaryPressure()

    def run(
        self,
        parameters: ParameterVector,
        collect_production: bool = True,
    ) -> IMPESSolver:
        grid_copy = CornerPointGrid(
            nx=self.grid_template.nx,
            ny=self.grid_template.ny,
            nz=self.grid_template.nz,
            coord=self.grid_template.coord.copy(),
            zcorn=self.grid_template.zcorn.copy(),
            porosity=parameters.porosity.copy(),
            permeability=parameters.permeability.copy(),
            actnum=self.grid_template.actnum.copy() if self.grid_template.actnum is not None else None,
        )

        solver = IMPESSolver(
            grid=grid_copy,
            boundary_conditions=self.boundary_conditions,
            fluid_properties=self.fluid_properties,
            relperm=self.relperm,
            capillary=self.capillary,
            well_model=self.well_model,
            total_time=self.total_time,
            vtk_output_interval=self.output_interval,
        )
        solver.initialize(self.initial_condition)
        solver.run()
        solver.finalize()

        return solver

    def run_and_get_production(
        self,
        parameters: ParameterVector,
    ) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        solver = self.run(parameters)
        oil_rates = {}
        water_rates = {}

        for well in self.well_model.wells:
            times = np.array(solver._times, dtype=np.float64)
            if well.well_type.value == "producer":
                rates = self._compute_well_rates(solver, well)
                oil_rates[well.name] = (times, rates[0])
                water_rates[well.name] = (times, rates[1])

        return oil_rates, water_rates

    @staticmethod
    def _compute_well_rates(
        solver: IMPESSolver, well: "PeacemanWellModel.wells.__class__"
    ) -> Tuple[np.ndarray, np.ndarray]:
        cell_ids = well.get_cell_indices(solver.grid)
        n_steps = len(solver._times)
        oil_rate = np.zeros(n_steps)
        water_rate = np.zeros(n_steps)
        mu_o = solver.fluid_properties.oil_viscosity
        mu_w = solver.fluid_properties.water_viscosity
        return oil_rate, water_rate
