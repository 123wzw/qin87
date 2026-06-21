"""
visualizer 模块单元测试
"""
import os
import tempfile

import numpy as np
import pytest

from src.grid_parser import create_simple_cartesian_grid

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False


@pytest.mark.skipif(not HAS_PYVISTA, reason="PyVista not installed")
class TestReservoirViewer:
    def test_load_simulation_data(self):
        from src.visualizer import ReservoirViewer
        grid = create_simple_cartesian_grid(2, 2, 2)
        pressure = np.full(grid.num_cells, 1.0e7)
        water_sat = np.full(grid.num_cells, 0.2)
        viewer = ReservoirViewer()
        viewer.load_simulation_data(grid, pressure, water_sat)
        assert viewer._pv_grid is not None
        assert "pressure" in viewer._pv_grid.cell_data
        assert "water_saturation" in viewer._pv_grid.cell_data

    def test_load_vtu(self):
        from src.grid_parser import create_simple_cartesian_grid
        from src.io import VTKWriter
        from src.visualizer import ReservoirViewer
        grid = create_simple_cartesian_grid(2, 2, 2)
        pressure = np.full(grid.num_cells, 1.0e7)
        water_sat = np.full(grid.num_cells, 0.2)
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = VTKWriter(tmpdir)
            filepath = writer.write_snapshot(grid, pressure, water_sat, 0, 0.0)
            viewer = ReservoirViewer()
            viewer.load_vtu(filepath)
            assert viewer._pv_grid is not None

    def test_screenshot(self):
        from src.visualizer import ReservoirViewer
        grid = create_simple_cartesian_grid(2, 2, 2)
        pressure = np.full(grid.num_cells, 1.0e7)
        water_sat = np.full(grid.num_cells, 0.2)
        viewer = ReservoirViewer()
        viewer.load_simulation_data(grid, pressure, water_sat)
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test.png")
            viewer.set_background()
            viewer.show_grid()
            viewer.screenshot(filepath)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
