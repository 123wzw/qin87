"""
MPI 并行计算模块：域分解和边界数据交换
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from ..grid_parser import CornerPointGrid

try:
    from mpi4py import MPI
    HAS_MPI = True
except ImportError:
    HAS_MPI = False


@dataclass
class MPICommunicator:
    use_mpi: bool = False
    comm: Optional[object] = None
    rank: int = 0
    size: int = 1
    local_cells: List[int] = field(default_factory=list)
    boundary_cells: dict = field(default_factory=dict)
    send_buffers: dict = field(default_factory=dict)
    recv_buffers: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.use_mpi and HAS_MPI:
            if self.comm is None:
                self.comm = MPI.COMM_WORLD
            self.rank = self.comm.Get_rank()
            self.size = self.comm.Get_size()
        elif not HAS_MPI and self.use_mpi:
            print("Warning: mpi4py not available, running in serial mode")
            self.use_mpi = False

    def is_main_process(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        if self.use_mpi and HAS_MPI:
            self.comm.Barrier()

    def setup_domain(self, grid: CornerPointGrid) -> None:
        if not self.use_mpi or self.size <= 1:
            self.local_cells = list(range(grid.num_cells))
            return
        self._decompose_domain(grid)

    def _decompose_domain(self, grid: CornerPointGrid) -> None:
        total_cells = grid.num_cells
        cells_per_proc = total_cells // self.size
        remainder = total_cells % self.size
        start = self.rank * cells_per_proc + min(self.rank, remainder)
        end = start + cells_per_proc + (1 if self.rank < remainder else 0)
        self.local_cells = list(range(start, end))
        self._setup_boundary_exchange(grid)

    def _setup_boundary_exchange(self, grid: CornerPointGrid) -> None:
        local_set = set(self.local_cells)
        directions = [1, -1, grid.nx, -grid.nx, grid.nx * grid.ny, -grid.nx * grid.ny]
        for cell in self.local_cells:
            i = cell % grid.nx
            j = (cell // grid.nx) % grid.ny
            k = cell // (grid.nx * grid.ny)
            for di, dj, dk in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]:
                ni, nj, nk = i + di, j + dj, k + dk
                if (
                    0 <= ni < grid.nx
                    and 0 <= nj < grid.ny
                    and 0 <= nk < grid.nz
                ):
                    neighbor = ni + nj * grid.nx + nk * grid.nx * grid.ny
                    if neighbor not in local_set:
                        proc_id = self._find_cell_proc(neighbor, grid)
                        if proc_id not in self.boundary_cells:
                            self.boundary_cells[proc_id] = []
                        self.boundary_cells[proc_id].append(neighbor)

    def _find_cell_proc(self, cell_idx: int, grid: CornerPointGrid) -> int:
        total_cells = grid.num_cells
        cells_per_proc = total_cells // self.size
        remainder = total_cells % self.size
        for p in range(self.size):
            start = p * cells_per_proc + min(p, remainder)
            end = start + cells_per_proc + (1 if p < remainder else 0)
            if start <= cell_idx < end:
                return p
        return 0

    def exchange_data(self, data: np.ndarray) -> np.ndarray:
        if not self.use_mpi or self.size <= 1 or not HAS_MPI:
            return data.copy()
        result = data.copy()
        requests = []
        for proc_id, cells in self.boundary_cells.items():
            send_data = np.array([data[c] for c in cells if c < len(data)])
            recv_data = np.zeros_like(send_data)
            self.send_buffers[proc_id] = send_data
            self.recv_buffers[proc_id] = recv_data
            req_send = self.comm.Isend(send_data, dest=proc_id, tag=self.rank)
            req_recv = self.comm.Irecv(recv_data, source=proc_id, tag=proc_id)
            requests.extend([req_send, req_recv])
        MPI.Request.Waitall(requests)
        for proc_id, cells in self.boundary_cells.items():
            for idx, cell in enumerate(cells):
                if cell < len(result):
                    result[cell] = self.recv_buffers[proc_id][idx]
        return result

    def allreduce_sum(self, value: float) -> float:
        if not self.use_mpi or self.size <= 1 or not HAS_MPI:
            return value
        return self.comm.allreduce(value, op=MPI.SUM)

    def allreduce_max(self, value: float) -> float:
        if not self.use_mpi or self.size <= 1 or not HAS_MPI:
            return value
        return self.comm.allreduce(value, op=MPI.MAX)

    def gather(self, data: np.ndarray) -> Optional[List[np.ndarray]]:
        if not self.use_mpi or self.size <= 1 or not HAS_MPI:
            return [data.copy()]
        return self.comm.gather(data, root=0)

    def broadcast(self, data: np.ndarray, root: int = 0) -> np.ndarray:
        if not self.use_mpi or self.size <= 1 or not HAS_MPI:
            return data.copy()
        if self.rank == root:
            buf = data.copy()
        else:
            buf = np.empty_like(data)
        self.comm.Bcast(buf, root=root)
        return buf


@dataclass
class DomainDecomposer:
    num_partitions: int = 1
    method: str = "simple"

    def decompose(self, grid: CornerPointGrid) -> List[List[int]]:
        if self.method == "simple":
            return self._simple_decomposition(grid)
        elif self.method == "slice_x":
            return self._slice_x_decomposition(grid)
        elif self.method == "metis":
            return self._metis_like_decomposition(grid)
        else:
            return self._simple_decomposition(grid)

    def _simple_decomposition(self, grid: CornerPointGrid) -> List[List[int]]:
        total_cells = grid.num_cells
        partitions = [[] for _ in range(self.num_partitions)]
        cells_per_part = total_cells // self.num_partitions
        remainder = total_cells % self.num_partitions
        idx = 0
        for p in range(self.num_partitions):
            count = cells_per_part + (1 if p < remainder else 0)
            partitions[p] = list(range(idx, idx + count))
            idx += count
        return partitions

    def _slice_x_decomposition(self, grid: CornerPointGrid) -> List[List[int]]:
        partitions = [[] for _ in range(self.num_partitions)]
        x_per_part = max(1, grid.nx // self.num_partitions)
        for k in range(grid.nz):
            for j in range(grid.ny):
                for i in range(grid.nx):
                    idx = i + j * grid.nx + k * grid.nx * grid.ny
                    part = min(i // x_per_part, self.num_partitions - 1)
                    partitions[part].append(idx)
        return partitions

    def _metis_like_decomposition(self, grid: CornerPointGrid) -> List[List[int]]:
        return self._simple_decomposition(grid)
