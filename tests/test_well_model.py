"""
well_model 模块和自适应时间步长单元测试
"""
import numpy as np
import pytest

from src.grid_parser import create_simple_cartesian_grid
from src.io import InitialCondition
from src.solver import (
    BoundaryConditionSet,
    IMPESSolver,
    PeacemanWellModel,
    TimeStepControl,
    WellControl,
    WellType,
)


class TestWellType:
    def test_well_type_enum(self):
        assert WellType.INJECTOR.value == "injector"
        assert WellType.PRODUCER.value == "producer"


class TestWellControl:
    def test_well_control_enum(self):
        assert WellControl.RATE.value == "rate"
        assert WellControl.BHP.value == "bhp"


class TestPeacemanWellModel:
    def test_add_injector_well(self):
        grid = create_simple_cartesian_grid(5, 5, 3)
        model = PeacemanWellModel(grid)
        well = model.add_well(
            name="I1",
            ijk_indices=[(2, 2, 0), (2, 2, 1), (2, 2, 2)],
            well_type=WellType.INJECTOR,
            control_mode=WellControl.RATE,
            target_value=0.001,
        )
        assert len(model.wells) == 1
        assert well.name == "I1"
        assert well.well_type == WellType.INJECTOR
        assert len(well._well_indices) == 3
        assert np.all(well._well_indices >= 0)

    def test_add_producer_well(self):
        grid = create_simple_cartesian_grid(5, 5, 3)
        model = PeacemanWellModel(grid)
        well = model.add_well(
            name="P1",
            ijk_indices=[(0, 0, 0), (0, 0, 1)],
            well_type=WellType.PRODUCER,
            control_mode=WellControl.BHP,
            target_value=1.0e6,
        )
        assert well.control_mode == WellControl.BHP
        assert well.target_value == 1.0e6

    def test_compute_index_regular_grid(self):
        grid = create_simple_cartesian_grid(5, 5, 3, dx=10.0, dy=10.0, dz=5.0)
        model = PeacemanWellModel(grid)
        wi = model.compute_index(i=2, j=2, k=1, wellbore_radius=0.1, skin_factor=0.0)
        assert wi > 0.0

    def test_compute_index_different_permeability(self):
        grid = create_simple_cartesian_grid(5, 5, 3)
        grid.permeability[:, 0] = 500.0
        grid.permeability[:, 1] = 100.0
        model = PeacemanWellModel(grid)
        wi = model.compute_index(i=2, j=2, k=1, wellbore_radius=0.1, skin_factor=5.0)
        assert wi > 0.0

    def test_compute_index_inactive_cell(self):
        grid = create_simple_cartesian_grid(5, 5, 3)
        grid.actnum[2 + 2 * 5 + 1 * 25] = 0
        model = PeacemanWellModel(grid)
        wi = model.compute_index(i=2, j=2, k=1, wellbore_radius=0.1)
        assert wi == 0.0

    def test_hexahedron_centroid_regular(self):
        corners = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ], dtype=np.float64)
        centroid = PeacemanWellModel._hexahedron_centroid(corners)
        assert np.allclose(centroid, [0.5, 0.5, 0.5])

    def test_hexahedron_centroid_skewed(self):
        corners = np.array([
            [0, 0, 0],
            [2, 0, 0],
            [0, 2, 0],
            [2, 2, 0],
            [1, 1, 1],
            [3, 1, 1],
            [1, 3, 1],
            [3, 3, 1],
        ], dtype=np.float64)
        centroid = PeacemanWellModel._hexahedron_centroid(corners)
        assert centroid[0] > 1.0
        assert centroid[1] > 1.0
        assert centroid[2] < 1.0

    def test_compute_source_terms_bhp(self):
        grid = create_simple_cartesian_grid(5, 5, 3)
        model = PeacemanWellModel(grid)
        model.add_well(
            name="P1",
            ijk_indices=[(2, 2, 1)],
            well_type=WellType.PRODUCER,
            control_mode=WellControl.BHP,
            target_value=1.0e6,
        )
        pressure = np.full(grid.num_cells, 2.0e7)
        mobility = np.ones(grid.num_cells) * 1e-10
        density = np.ones(grid.num_cells) * 1000.0
        source = model.compute_well_source_terms(pressure, mobility, density)
        well_idx = 2 + 2 * 5 + 1 * 25
        assert source[well_idx] < 0.0

    def test_compute_source_terms_injector(self):
        grid = create_simple_cartesian_grid(5, 5, 3)
        model = PeacemanWellModel(grid)
        model.add_well(
            name="I1",
            ijk_indices=[(2, 2, 1)],
            well_type=WellType.INJECTOR,
            control_mode=WellControl.RATE,
            target_value=0.001,
        )
        pressure = np.full(grid.num_cells, 2.0e7)
        mobility = np.ones(grid.num_cells) * 1e-10
        density = np.ones(grid.num_cells) * 1000.0
        source = model.compute_well_source_terms(pressure, mobility, density)
        well_idx = 2 + 2 * 5 + 1 * 25
        assert source[well_idx] > 0.0

    def test_apply_well_lower_bound(self):
        grid = create_simple_cartesian_grid(5, 5, 3)
        model = PeacemanWellModel(grid)
        model.add_well(
            name="P1",
            ijk_indices=[(2, 2, 1)],
            well_type=WellType.PRODUCER,
            control_mode=WellControl.BHP,
            target_value=1.0e6,
        )
        pressure = np.full(grid.num_cells, 1.0e7)
        well_idx = 2 + 2 * 5 + 1 * 25
        pressure[well_idx] = -1000.0
        p_bounded = model.apply_well_lower_bound(pressure, p_min=1.0e5)
        assert p_bounded[well_idx] >= 1.0e5
        assert np.all(p_bounded >= 1.0e5)

    def test_compute_grid_block_size(self):
        grid = create_simple_cartesian_grid(5, 5, 3, dx=15.0, dy=20.0, dz=5.0)
        model = PeacemanWellModel(grid)
        dx, dy = model._compute_grid_block_size(2, 2, 1)
        assert np.isclose(dx, 15.0)
        assert np.isclose(dy, 20.0)

    def test_compute_block_thickness(self):
        grid = create_simple_cartesian_grid(5, 5, 3, dx=10.0, dy=10.0, dz=8.0)
        model = PeacemanWellModel(grid)
        h = model._compute_block_thickness(2, 2, 1)
        assert np.isclose(h, 8.0)


class TestTimeStepControl:
    def test_initialization(self):
        tc = TimeStepControl()
        assert tc.dt_init == 8640.0
        assert tc.cfl_number == 0.5
        assert tc.max_saturation_change == 0.05
        assert tc.growth_factor == 1.2
        assert tc.shrink_factor == 0.5

    def test_reset(self):
        tc = TimeStepControl()
        tc.dt = 1000.0
        tc.step_number = 10
        tc.reset()
        assert tc.dt == tc.dt_init
        assert tc.step_number == 0


class TestIMPESSolverWithWells:
    def test_solver_with_well_model(self):
        grid = create_simple_cartesian_grid(5, 5, 3)
        bc_set = BoundaryConditionSet()
        well_model = PeacemanWellModel(grid)
        well_model.add_well(
            name="I1",
            ijk_indices=[(2, 2, 0), (2, 2, 1), (2, 2, 2)],
            well_type=WellType.INJECTOR,
            control_mode=WellControl.BHP,
            target_value=2.0e7,
        )
        well_model.add_well(
            name="P1",
            ijk_indices=[(0, 0, 0), (0, 0, 1), (0, 0, 2)],
            well_type=WellType.PRODUCER,
            control_mode=WellControl.BHP,
            target_value=1.0e7,
        )
        ic = InitialCondition(grid)
        ic.set_uniform(pressure=1.5e7, water_saturation=0.2)
        solver = IMPESSolver(
            grid=grid,
            boundary_conditions=bc_set,
            well_model=well_model,
            total_time=86400.0,
        )
        solver.initialize(ic)
        assert solver.well_model is not None
        assert len(solver.well_model.wells) == 2

    def test_pressure_lower_bound(self):
        grid = create_simple_cartesian_grid(3, 3, 2)
        bc_set = BoundaryConditionSet()
        well_model = PeacemanWellModel(grid)
        well_model.add_well(
            name="P1",
            ijk_indices=[(1, 1, 0)],
            well_type=WellType.PRODUCER,
            control_mode=WellControl.BHP,
            target_value=5.0e4,
        )
        ic = InitialCondition(grid)
        ic.set_uniform(pressure=1.0e7, water_saturation=0.2)
        solver = IMPESSolver(
            grid=grid,
            boundary_conditions=bc_set,
            well_model=well_model,
            p_min=1.0e5,
        )
        solver.initialize(ic)
        solver.pressure[1 + 1 * 3 + 0 * 9] = -100.0
        solver.pressure = solver.well_model.apply_well_lower_bound(solver.pressure, solver.p_min)
        assert np.all(solver.pressure >= solver.p_min)

    def test_adaptive_time_step(self):
        grid = create_simple_cartesian_grid(3, 3, 2)
        bc_set = BoundaryConditionSet()
        ic = InitialCondition(grid)
        ic.set_uniform(pressure=1.0e7, water_saturation=0.2)
        solver = IMPESSolver(
            grid=grid,
            boundary_conditions=bc_set,
        )
        solver.initialize(ic)
        initial_dt = solver.time_control.dt
        solver._adjust_time_step(max_sw_change=0.1)
        assert solver.time_control.dt < initial_dt
        solver._adjust_time_step(max_sw_change=0.01)
        assert solver.time_control.dt > solver.time_control.dt * 0.5

    def test_solution_validity_check(self):
        grid = create_simple_cartesian_grid(3, 3, 2)
        bc_set = BoundaryConditionSet()
        ic = InitialCondition(grid)
        ic.set_uniform(pressure=1.0e7, water_saturation=0.2)
        solver = IMPESSolver(
            grid=grid,
            boundary_conditions=bc_set,
            p_min=1.0e5,
        )
        solver.initialize(ic)
        assert solver._check_solution_validity()
        solver.pressure[0] = np.nan
        assert not solver._check_solution_validity()
        solver.pressure[0] = 1.0e7
        solver.pressure[1] = -1.0e6
        assert not solver._check_solution_validity()

    def test_compute_cfl_dt(self):
        grid = create_simple_cartesian_grid(5, 5, 3)
        bc_set = BoundaryConditionSet()
        ic = InitialCondition(grid)
        ic.set_uniform(pressure=1.0e7, water_saturation=0.5)
        solver = IMPESSolver(
            grid=grid,
            boundary_conditions=bc_set,
        )
        solver.initialize(ic)
        cfl_dt = solver._compute_cfl_dt()
        assert cfl_dt > 0.0
        assert np.isfinite(cfl_dt)

    def test_five_spot_pattern_wells(self):
        grid = create_simple_cartesian_grid(7, 7, 3)
        well_model = PeacemanWellModel(grid)
        well_model.add_well(
            name="I1",
            ijk_indices=[(3, 3, 0), (3, 3, 1), (3, 3, 2)],
            well_type=WellType.INJECTOR,
            control_mode=WellControl.BHP,
            target_value=2.5e7,
        )
        corners = [(0, 0), (6, 0), (0, 6), (6, 6)]
        for ci, (i, j) in enumerate(corners):
            well_model.add_well(
                name=f"P{ci+1}",
                ijk_indices=[(i, j, 0), (i, j, 1), (i, j, 2)],
                well_type=WellType.PRODUCER,
                control_mode=WellControl.BHP,
                target_value=5.0e6,
            )
        assert len(well_model.wells) == 5
        assert well_model.wells[0].well_type == WellType.INJECTOR
        for w in well_model.wells[1:]:
            assert w.well_type == WellType.PRODUCER


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
