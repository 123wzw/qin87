"""
inversion (历史拟合) 模块单元测试
"""
import os
import tempfile

import numpy as np
import pytest

from src.grid_parser import create_simple_cartesian_grid
from src.inversion import (
    EnsembleKalmanFilter,
    GradientDescentInverter,
    HistoryData,
    InversionResultExporter,
    InversionVisualizer,
    ObjectiveFunction,
    ParameterVector,
    ProductionDataPoint,
    SensitivityAnalyzer,
)


class TestProductionDataPoint:
    def test_datapoint_creation(self):
        dp = ProductionDataPoint(
            time=86400.0,
            well_name="P1",
            oil_rate=0.005,
            water_rate=0.001,
            pressure=1.0e7,
        )
        assert dp.time == 86400.0
        assert dp.well_name == "P1"
        assert dp.oil_rate == 0.005


class TestHistoryData:
    def test_load_from_csv(self):
        csv_content = """time,well,oil_rate,water_rate
0,P1,0.01,0.001
10,P1,0.008,0.003
20,P1,0.005,0.006
0,P2,0.009,0.001
20,P2,0.004,0.007
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write(csv_content)
            filepath = f.name
        try:
            hd = HistoryData()
            hd.load_from_csv(filepath)
            assert len(hd.data_points) == 5
            assert "P1" in hd.well_names
            assert "P2" in hd.well_names
            p1_data = hd.get_well_data("P1")
            assert len(p1_data) == 3
        finally:
            os.unlink(filepath)

    def test_interpolation(self):
        hd = HistoryData()
        hd.data_points.append(ProductionDataPoint(time=0.0, well_name="P1", oil_rate=0.01))
        hd.data_points.append(ProductionDataPoint(time=10 * 86400.0, well_name="P1", oil_rate=0.005))
        hd.well_names = ["P1"]
        mid_time = 5 * 86400.0
        interp = hd.interpolate_oil_rate("P1", mid_time)
        assert np.isclose(interp, 0.0075)


class TestParameterVector:
    def test_from_grid(self):
        grid = create_simple_cartesian_grid(3, 3, 2)
        params = ParameterVector.from_grid(grid)
        assert len(params.porosity) == grid.num_cells
        assert params.permeability.shape == (grid.num_cells, 3)

    def test_to_vector_from_vector(self):
        grid = create_simple_cartesian_grid(3, 3, 2)
        params = ParameterVector.from_grid(grid)
        vec = params.to_vector()
        n_params = len(vec)
        assert n_params == grid.num_cells * 2
        new_params = ParameterVector.from_grid(grid)
        new_poro = np.full(grid.num_cells, 0.25)
        new_perm = np.full(grid.num_cells, 200.0)
        test_vec = np.concatenate([new_poro, new_perm])
        new_params.from_vector(test_vec)
        assert np.allclose(new_params.porosity, 0.25)
        assert np.allclose(new_params.permeability[:, 0], 200.0)

    def test_bounds_clipping(self):
        grid = create_simple_cartesian_grid(2, 2, 1)
        params = ParameterVector.from_grid(grid)
        bad_vec = np.array([1.0, 1.0, 1.0, 1.0, 20000.0, 20000.0, 20000.0, 20000.0])
        params.from_vector(bad_vec)
        assert np.all(params.porosity <= 0.5)
        assert np.all(params.permeability[:, 0] <= 10000.0)


class TestObjectiveFunction:
    def test_compute_error(self):
        hd = HistoryData()
        for day in [0, 10, 20]:
            hd.data_points.append(ProductionDataPoint(
                time=day * 86400.0, well_name="P1", oil_rate=0.01, water_rate=0.001
            ))
        hd.well_names = ["P1"]
        obj = ObjectiveFunction(hd)

        sim_times = np.array([0, 10, 20]) * 86400.0
        sim_oil = {
            "P1": (sim_times, np.array([0.01, 0.01, 0.01]))
        }
        sim_water = {
            "P1": (sim_times, np.array([0.001, 0.001, 0.001]))
        }
        error = obj.compute(sim_oil, sim_water)
        assert error < 1e-10

        sim_oil_bad = {
            "P1": (sim_times, np.array([0.02, 0.02, 0.02]))
        }
        error_bad = obj.compute(sim_oil_bad, sim_water)
        assert error_bad > error


class TestSensitivityAnalyzer:
    def test_sensitivity_computation(self):
        grid = create_simple_cartesian_grid(3, 3, 2)
        init_params = ParameterVector.from_grid(grid)
        inv_params = ParameterVector.from_grid(grid)
        inv_params.porosity[0] = init_params.porosity[0] + 0.1
        inv_params.permeability[0, 0] = init_params.permeability[0, 0] + 100.0

        analyzer = SensitivityAnalyzer(grid, init_params, inv_params)
        assert len(analyzer.sensitivity_score) == grid.num_cells
        assert analyzer.sensitivity_score[0] == np.max(analyzer.sensitivity_score)

    def test_top_sensitive_cells(self):
        grid = create_simple_cartesian_grid(3, 3, 2)
        init_params = ParameterVector.from_grid(grid)
        inv_params = ParameterVector.from_grid(grid)
        inv_params.porosity[5] += 0.2
        analyzer = SensitivityAnalyzer(grid, init_params, inv_params)
        top_cells = analyzer.get_top_sensitive_cells(3)
        assert len(top_cells) == 3
        assert top_cells[0][0] == 5

    def test_export_report(self):
        grid = create_simple_cartesian_grid(2, 2, 1)
        init_params = ParameterVector.from_grid(grid)
        inv_params = ParameterVector.from_grid(grid)
        inv_params.porosity[0] += 0.05
        analyzer = SensitivityAnalyzer(grid, init_params, inv_params)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            filepath = f.name
        try:
            analyzer.export_sensitivity_report(filepath, top_n=5)
            assert os.path.exists(filepath)
            with open(filepath, "r") as f:
                content = f.read()
                assert "Sensitivity Analysis Report" in content
        finally:
            os.unlink(filepath)


class TestInversionResultExporter:
    def test_export_grdecl_scratch(self):
        grid = create_simple_cartesian_grid(2, 2, 1)
        params = ParameterVector.from_grid(grid)
        exporter = InversionResultExporter(grid, params)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".grdecl", delete=False) as f:
            filepath = f.name
        try:
            exporter.export_grdecl(filepath)
            assert os.path.exists(filepath)
            with open(filepath, "r") as f:
                content = f.read()
                assert "SPECGRID" in content
                assert "PORO" in content
                assert "PERMX" in content
        finally:
            os.unlink(filepath)

    def test_export_parameter_csv(self):
        grid = create_simple_cartesian_grid(2, 2, 1)
        params = ParameterVector.from_grid(grid)
        exporter = InversionResultExporter(grid, params)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            filepath = f.name
        try:
            exporter.export_parameter_csv(filepath)
            assert os.path.exists(filepath)
            with open(filepath, "r") as f:
                content = f.read()
                assert "porosity" in content
                assert "permeability" in content
        finally:
            os.unlink(filepath)


class TestInversionVisualizer:
    def test_error_history(self):
        grid = create_simple_cartesian_grid(2, 2, 1)
        vis = InversionVisualizer(grid)
        vis.add_iteration_data(10.0)
        vis.add_iteration_data(5.0)
        vis.add_iteration_data(2.0)
        assert len(vis.error_history) == 3
        assert vis.error_history[2] < vis.error_history[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
