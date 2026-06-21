"""
io 模块单元测试
"""
import os
import tempfile

import numpy as np
import pytest

from src.grid_parser import create_simple_cartesian_grid
from src.io import CSVWriter, InitialCondition, VTKWriter


class TestVTKWriter:
    def test_write_snapshot(self):
        grid = create_simple_cartesian_grid(2, 2, 2)
        pressure = np.full(grid.num_cells, 1.0e7)
        water_sat = np.full(grid.num_cells, 0.2)
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = VTKWriter(tmpdir)
            filepath = writer.write_snapshot(grid, pressure, water_sat, 0, 0.0)
            assert os.path.exists(filepath)
            with open(filepath, "r") as f:
                content = f.read()
                assert "VTKFile" in content
                assert "UnstructuredGrid" in content
                assert "pressure" in content
                assert "water_saturation" in content

    def test_write_pvd(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = VTKWriter(tmpdir)
            timesteps = [0, 1, 2]
            times = [0.0, 86400.0, 172800.0]
            vtu_files = ["sim_000000.vtu", "sim_000001.vtu", "sim_000002.vtu"]
            filepath = writer.write_pvd(timesteps, times, vtu_files)
            assert os.path.exists(filepath)
            with open(filepath, "r") as f:
                content = f.read()
                assert "Collection" in content


class TestCSVWriter:
    def test_write_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = CSVWriter(tmpdir)
            writer.add_recovery_factor(0.0, 0.0)
            writer.add_recovery_factor(86400.0, 0.1)
            writer.add_water_cut(0.0, 0.0)
            writer.add_water_cut(86400.0, 0.5)
            writer.write_all()
            assert os.path.exists(os.path.join(tmpdir, "recovery_factor.csv"))
            assert os.path.exists(os.path.join(tmpdir, "water_cut.csv"))
            with open(os.path.join(tmpdir, "recovery_factor.csv"), "r") as f:
                content = f.read()
                assert "recovery_factor" in content


class TestInitialCondition:
    def test_uniform_initial_condition(self):
        grid = create_simple_cartesian_grid(2, 2, 2)
        ic = InitialCondition(grid)
        ic.set_uniform(pressure=2.0e7, water_saturation=0.3)
        p = ic.get_pressure()
        sw = ic.get_water_saturation()
        assert len(p) == grid.num_cells
        assert len(sw) == grid.num_cells
        assert np.all(p == 2.0e7)
        assert np.all(sw == 0.3)

    def test_save_load_initial_condition(self):
        grid = create_simple_cartesian_grid(2, 2, 2)
        ic1 = InitialCondition(grid)
        ic1.set_uniform(pressure=3.0e7, water_saturation=0.25)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            filepath = f.name
        try:
            ic1.save_to_file(filepath)
            assert os.path.exists(filepath)
            ic2 = InitialCondition(grid)
            ic2.load_from_file(filepath)
            p2 = ic2.get_pressure()
            sw2 = ic2.get_water_saturation()
            assert np.allclose(p2, 3.0e7)
            assert np.allclose(sw2, 0.25)
        finally:
            os.unlink(filepath)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
