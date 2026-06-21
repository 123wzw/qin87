"""
grid_parser 模块单元测试
"""
import os
import tempfile

import numpy as np
import pytest

from src.grid_parser import CornerPointGrid, GrdeclParser, create_simple_cartesian_grid


class TestCornerPointGrid:
    def test_create_simple_grid(self):
        nx, ny, nz = 2, 2, 2
        grid = create_simple_cartesian_grid(nx, ny, nz)
        assert grid.nx == nx
        assert grid.ny == ny
        assert grid.nz == nz
        assert grid.num_cells == nx * ny * nz

    def test_cell_corners(self):
        grid = create_simple_cartesian_grid(2, 2, 2)
        corners = grid.get_cell_corners(0, 0, 0)
        assert corners.shape == (8, 3)
        assert np.all(corners[0] == [0, 0, 0])
        assert np.all(corners[4] == [0, 0, 1])

    def test_cell_centroids(self):
        grid = create_simple_cartesian_grid(2, 2, 2, dx=1.0, dy=1.0, dz=1.0)
        centroids = grid.get_cell_centroids()
        assert centroids.shape == (8, 3)
        assert np.allclose(centroids[0], [0.5, 0.5, 0.5])

    def test_cell_volumes(self):
        grid = create_simple_cartesian_grid(2, 2, 2, dx=2.0, dy=3.0, dz=4.0)
        volumes = grid.get_cell_volumes()
        assert volumes.shape == (8,)
        assert np.allclose(volumes, 24.0)

    def test_is_active(self):
        grid = create_simple_cartesian_grid(2, 2, 2)
        assert grid.is_active(0, 0, 0) is True
        grid.actnum[0] = 0
        assert grid.is_active(0, 0, 0) is False

    def test_porosity_permeability(self):
        grid = create_simple_cartesian_grid(2, 2, 2)
        assert grid.porosity is not None
        assert grid.porosity.shape == (8,)
        assert np.all(grid.porosity == 0.3)
        assert grid.permeability is not None
        assert grid.permeability.shape == (8, 3)
        assert np.all(grid.permeability == 100.0)


class TestGrdeclParser:
    def test_parse_simple_grdecl(self):
        grdecl_content = """SPECGRID
  2 2 2 1 /
COORD
0 0 0 0 0 2
1 0 0 1 0 2
0 1 0 0 1 2
1 1 0 1 1 2
2 0 0 2 0 2
2 1 0 2 1 2
0 2 0 0 2 2
1 2 0 1 2 2
2 2 0 2 2 2 /
ZCORN
-- Bottom faces
8*0.0
-- Top faces
8*1.0
8*0.0
8*1.0
8*0.0
8*1.0
8*0.0
8*1.0 /
PORO
8*0.3 /
PERMX
8*100 /
PERMY
8*100 /
PERMZ
8*50 /
ACTNUM
8*1 /
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".grdecl", delete=False) as f:
            f.write(grdecl_content)
            filepath = f.name
        try:
            parser = GrdeclParser()
            grid = parser.parse(filepath)
            assert grid.nx == 2
            assert grid.ny == 2
            assert grid.nz == 2
            assert grid.num_cells == 8
            assert grid.porosity is not None
            assert len(grid.porosity) == 8
            assert grid.permeability is not None
            assert grid.permeability.shape == (8, 3)
        finally:
            os.unlink(filepath)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
