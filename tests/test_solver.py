"""
solver 模块单元测试
"""
import numpy as np
import pytest

from src.grid_parser import create_simple_cartesian_grid
from src.io import InitialCondition
from src.solver import (
    BoundaryConditionSet,
    CapillaryPressure,
    DomainDecomposer,
    FEMSolver,
    FluidProperties,
    IMPESSolver,
    MPICommunicator,
    RelativePermeability,
)
from src.solver.boundary_conditions import left_boundary, right_boundary


class TestBoundaryConditions:
    def test_dirichlet_bc(self):
        grid = create_simple_cartesian_grid(3, 3, 3)
        bc_set = BoundaryConditionSet()
        bc_set.add_dirichlet(1.0e7, lambda c: left_boundary(c, 0.0))
        dofs, vals = bc_set.get_dirichlet_dofs_values(grid)
        assert len(dofs) > 0
        assert np.all(vals == 1.0e7)

    def test_neumann_bc(self):
        grid = create_simple_cartesian_grid(3, 3, 3)
        bc_set = BoundaryConditionSet()
        bc_set.add_neumann(1.0e-5, lambda c: right_boundary(c, 3.0))
        dofs, vals = bc_set.get_neumann_terms(grid)
        assert len(dofs) > 0


class TestFluidProperties:
    def test_properties(self):
        props = FluidProperties()
        p = np.array([1.0e5, 1.0e7, 2.0e7])
        mu_o = props.oil_viscosity_at_pressure(p)
        mu_w = props.water_viscosity_at_pressure(p)
        rho_o = props.oil_density_at_pressure(p)
        rho_w = props.water_density_at_pressure(p)
        assert len(mu_o) == 3
        assert len(rho_o) == 3
        assert rho_o[-1] > rho_o[0]


class TestRelativePermeability:
    def test_krw_kro(self):
        rp = RelativePermeability()
        sw = np.linspace(rp.swr, 1.0 - rp.sor, 10)
        krw = rp.krw(sw)
        kro = rp.kro(sw)
        assert len(krw) == 10
        assert len(kro) == 10
        assert krw[0] == 0.0
        assert kro[-1] == 0.0
        assert np.all(krw >= 0)
        assert np.all(kro >= 0)

    def test_effective_saturation(self):
        rp = RelativePermeability(swr=0.2, sor=0.15)
        swe = rp.effective_water_saturation(np.array([0.2]))
        assert swe[0] == 0.0
        swe = rp.effective_water_saturation(np.array([0.85]))
        assert swe[0] == 1.0


class TestCapillaryPressure:
    def test_pc(self):
        pc = CapillaryPressure()
        sw = np.linspace(pc.swr + 0.01, 1.0 - pc.sor - 0.01, 10)
        pc_vals = pc.pc(sw)
        assert len(pc_vals) == 10
        assert np.all(pc_vals > 0)


class TestFEMSolver:
    def test_connectivity(self):
        grid = create_simple_cartesian_grid(3, 3, 3)
        fem = FEMSolver(grid)
        assert len(fem._neighbors) > 0
        center_idx = 1 + 1 * 3 + 1 * 9
        assert len(fem._neighbors[center_idx]) == 6

    def test_stiffness_matrix(self):
        grid = create_simple_cartesian_grid(3, 3, 3)
        fem = FEMSolver(grid)
        mobility = np.ones(grid.num_cells)
        K = fem.assemble_stiffness_matrix(mobility)
        assert K.shape == (grid.num_cells, grid.num_cells)
        assert K.nnz > 0


class TestIMPESSolver:
    def test_initialize(self):
        grid = create_simple_cartesian_grid(3, 3, 3)
        bc_set = BoundaryConditionSet()
        bc_set.add_dirichlet(1.0e7, lambda c: left_boundary(c, 0.0))
        bc_set.add_dirichlet(2.0e6, lambda c: right_boundary(c, 3.0))
        ic = InitialCondition(grid)
        ic.set_uniform(pressure=1.0e7, water_saturation=0.2)
        solver = IMPESSolver(grid=grid, boundary_conditions=bc_set, dt=8640.0, total_time=86400.0)
        solver.initialize(ic)
        assert len(solver.pressure) == grid.num_cells
        assert len(solver.water_saturation) == grid.num_cells

    def test_single_step(self):
        grid = create_simple_cartesian_grid(3, 3, 3)
        bc_set = BoundaryConditionSet()
        bc_set.add_dirichlet(1.0e7, lambda c: left_boundary(c, 0.0))
        bc_set.add_dirichlet(2.0e6, lambda c: right_boundary(c, 3.0))
        ic = InitialCondition(grid)
        ic.set_uniform(pressure=1.0e7, water_saturation=0.2)
        solver = IMPESSolver(grid=grid, boundary_conditions=bc_set, dt=8640.0, total_time=86400.0)
        solver.initialize(ic)
        solver.step()
        assert solver.timestep == 1
        assert solver.time == 8640.0


class TestDomainDecomposer:
    def test_simple_decomposition(self):
        grid = create_simple_cartesian_grid(4, 4, 4)
        dd = DomainDecomposer(num_partitions=4)
        partitions = dd.decompose(grid)
        assert len(partitions) == 4
        total_cells = sum(len(p) for p in partitions)
        assert total_cells == grid.num_cells

    def test_slice_decomposition(self):
        grid = create_simple_cartesian_grid(8, 4, 4)
        dd = DomainDecomposer(num_partitions=4, method="slice_x")
        partitions = dd.decompose(grid)
        assert len(partitions) == 4


class TestMPICommunicator:
    def test_serial_mode(self):
        comm = MPICommunicator(use_mpi=False)
        assert comm.rank == 0
        assert comm.size == 1
        assert comm.is_main_process()
        data = np.array([1.0, 2.0, 3.0])
        result = comm.exchange_data(data)
        assert np.allclose(result, data)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
