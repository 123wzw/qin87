"""
反演过程可视化模块
显示：误差曲线、产量对比曲线、渗透率/孔隙度参数云图、敏感区域热力图
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

from ..grid_parser import CornerPointGrid
from .base import ParameterVector
from .history_data import HistoryData
from .sensitivity import SensitivityAnalyzer


@dataclass
class InversionVisualizer:
    grid: CornerPointGrid
    save_dir: str = "inversion_output"
    error_history: List[float] = field(default_factory=list)
    oil_error_history: List[float] = field(default_factory=list)
    water_error_history: List[float] = field(default_factory=list)
    iteration: int = 0

    def add_iteration_data(
        self,
        error: float,
        oil_error: Optional[float] = None,
        water_error: Optional[float] = None,
    ) -> None:
        self.error_history.append(error)
        if oil_error is not None:
            self.oil_error_history.append(oil_error)
        if water_error is not None:
            self.water_error_history.append(water_error)
        self.iteration += 1

    def plot_error_curve(self, save_path: Optional[str] = None, show: bool = False) -> None:
        if not HAS_MATPLOTLIB:
            print("matplotlib not available, skipping error curve plot")
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        iterations = list(range(1, len(self.error_history) + 1))
        ax.plot(iterations, self.error_history, "b-o", linewidth=2, label="Total Error")

        if self.oil_error_history and len(self.oil_error_history) == len(self.error_history):
            ax.plot(iterations, self.oil_error_history, "r--s", linewidth=1.5, label="Oil Rate Error")
        if self.water_error_history and len(self.water_error_history) == len(self.error_history):
            ax.plot(iterations, self.water_error_history, "g--^", linewidth=1.5, label="Water Rate Error")

        ax.set_xlabel("Iteration", fontsize=12)
        ax.set_ylabel("Objective Function Value", fontsize=12)
        ax.set_title("History Matching - Error Convergence", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_yscale("log")
        fig.tight_layout()

        if save_path is None:
            import os
            os.makedirs(self.save_dir, exist_ok=True)
            save_path = os.path.join(self.save_dir, "error_curve.png")
        fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    def plot_production_comparison(
        self,
        well_name: str,
        history_data: HistoryData,
        simulated_oil: np.ndarray,
        simulated_water: np.ndarray,
        sim_times: np.ndarray,
        save_path: Optional[str] = None,
        show: bool = False,
    ) -> None:
        if not HAS_MATPLOTLIB:
            print("matplotlib not available, skipping production comparison plot")
            return

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        obs_times = history_data.get_times(well_name)
        obs_oil = history_data.get_oil_rates(well_name)
        obs_water = history_data.get_water_rates(well_name)

        sim_times_days = sim_times / 86400.0
        obs_times_days = obs_times / 86400.0

        axes[0].plot(obs_times_days, obs_oil, "ro", markersize=6, label="Historical (Observed)")
        axes[0].plot(sim_times_days, simulated_oil, "b-", linewidth=2, label="Simulated")
        axes[0].set_ylabel("Oil Rate [m³/d]", fontsize=11)
        axes[0].set_title(f"Well {well_name} - Oil Production Comparison", fontsize=13, fontweight="bold")
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(obs_times_days, obs_water, "ro", markersize=6, label="Historical (Observed)")
        axes[1].plot(sim_times_days, simulated_water, "b-", linewidth=2, label="Simulated")
        axes[1].set_xlabel("Time [days]", fontsize=11)
        axes[1].set_ylabel("Water Rate [m³/d]", fontsize=11)
        axes[1].set_title(f"Well {well_name} - Water Production Comparison", fontsize=13, fontweight="bold")
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()

        if save_path is None:
            import os
            os.makedirs(self.save_dir, exist_ok=True)
            save_path = os.path.join(self.save_dir, f"production_comparison_{well_name}.png")
        fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    def plot_parameter_update(
        self,
        initial_params: ParameterVector,
        inverted_params: ParameterVector,
        save_path_prefix: Optional[str] = None,
        show: bool = False,
    ) -> None:
        if not HAS_MATPLOTLIB:
            print("matplotlib not available, skipping parameter update plot")
            return

        delta_poro = inverted_params.porosity - initial_params.porosity
        delta_perm = inverted_params.permeability[:, 0] - initial_params.permeability[:, 0]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        axes[0].hist(delta_poro, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
        axes[0].axvline(0, color="red", linestyle="--", linewidth=2)
        axes[0].set_xlabel("ΔPorosity", fontsize=11)
        axes[0].set_ylabel("Frequency", fontsize=11)
        axes[0].set_title("Porosity Update Distribution", fontsize=13, fontweight="bold")
        axes[0].grid(True, alpha=0.3)

        axes[1].hist(delta_perm, bins=30, color="darkorange", edgecolor="black", alpha=0.7)
        axes[1].axvline(0, color="red", linestyle="--", linewidth=2)
        axes[1].set_xlabel("ΔPermeability [mD]", fontsize=11)
        axes[1].set_ylabel("Frequency", fontsize=11)
        axes[1].set_title("Permeability Update Distribution", fontsize=13, fontweight="bold")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()

        if save_path_prefix is None:
            import os
            os.makedirs(self.save_dir, exist_ok=True)
            save_path_prefix = os.path.join(self.save_dir, "parameter_update")
        fig.savefig(save_path_prefix + "_histogram.png", dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    def plot_sensitivity_heatmap_2d(
        self,
        sensitivity: SensitivityAnalyzer,
        layer_k: int = 0,
        save_path: Optional[str] = None,
        show: bool = False,
    ) -> None:
        if not HAS_MATPLOTLIB:
            print("matplotlib not available, skipping sensitivity heatmap")
            return

        heatmap = np.zeros((self.grid.ny, self.grid.nx))
        for j in range(self.grid.ny):
            for i in range(self.grid.nx):
                idx = i + j * self.grid.nx + layer_k * self.grid.nx * self.grid.ny
                heatmap[j, i] = sensitivity.sensitivity_score[idx]

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(
            heatmap,
            cmap="hot",
            origin="lower",
            extent=[0, self.grid.nx, 0, self.grid.ny],
            aspect="equal",
        )
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Sensitivity Score", fontsize=11)
        ax.set_xlabel("I index", fontsize=11)
        ax.set_ylabel("J index", fontsize=11)
        ax.set_title(f"Sensitivity Heatmap - Layer K={layer_k}", fontsize=13, fontweight="bold")
        ax.set_xticks(range(self.grid.nx + 1))
        ax.set_yticks(range(self.grid.ny + 1))
        ax.grid(True, color="white", linewidth=0.5, alpha=0.5)

        top_cells = sensitivity.get_top_sensitive_cells(10)
        for idx, score in top_cells:
            i, j, k = sensitivity.get_cell_ijk(idx)
            if k == layer_k:
                ax.plot(i + 0.5, j + 0.5, "ko", markersize=8, markeredgecolor="white")
                ax.annotate(f"#{score:.2f}", (i + 0.5, j + 0.5), color="white", fontsize=8, ha="center")

        fig.tight_layout()

        if save_path is None:
            import os
            os.makedirs(self.save_dir, exist_ok=True)
            save_path = os.path.join(self.save_dir, f"sensitivity_heatmap_k{layer_k}.png")
        fig.savefig(save_path, dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    def visualize_3d_parameter_field(
        self,
        parameter_field: np.ndarray,
        field_name: str = "permeability",
        cmap: str = "viridis",
        save_path: Optional[str] = None,
    ) -> None:
        if not HAS_PYVISTA:
            print("PyVista not available, skipping 3D visualization")
            return

        from src.visualizer.viewer import ReservoirViewer
        viewer = ReservoirViewer()
        grid_copy = CornerPointGrid(
            nx=self.grid.nx,
            ny=self.grid.ny,
            nz=self.grid.nz,
            coord=self.grid.coord.copy(),
            zcorn=self.grid.zcorn.copy(),
            porosity=parameter_field.copy() if field_name == "porosity" else self.grid.porosity,
            permeability=np.column_stack([parameter_field.copy(), parameter_field.copy(), parameter_field.copy()]) if field_name == "permeability" else self.grid.permeability,
            actnum=self.grid.actnum.copy() if self.grid.actnum is not None else None,
        )
        pressure = np.zeros(self.grid.num_cells)
        water_sat = np.zeros(self.grid.num_cells)
        viewer.load_simulation_data(grid_copy, pressure, water_sat)
        viewer.set_background()
        viewer.show_axes()
        if field_name == "permeability":
            viewer.show_pressure(cmap=cmap)
        if save_path is not None:
            viewer.screenshot(save_path)

    def create_summary_report(
        self,
        initial_error: float,
        final_error: float,
        save_path: Optional[str] = None,
    ) -> None:
        if save_path is None:
            import os
            os.makedirs(self.save_dir, exist_ok=True)
            save_path = os.path.join(self.save_dir, "summary_report.txt")

        with open(save_path, "w") as f:
            f.write("History Matching Summary Report\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Total iterations: {self.iteration}\n")
            f.write(f"Initial objective function: {initial_error:.6e}\n")
            f.write(f"Final objective function:   {final_error:.6e}\n")
            if initial_error > 0:
                reduction = (1.0 - final_error / initial_error) * 100.0
                f.write(f"Error reduction:            {reduction:.2f}%\n")
            f.write("\nError history:\n")
            f.write(f"{'Iteration':>10} {'Total Error':>15}\n")
            f.write("-" * 30 + "\n")
            for i, err in enumerate(self.error_history):
                f.write(f"{i+1:>10d} {err:>15.6e}\n")

    def plot_all(
        self,
        history_data: HistoryData,
        initial_params: ParameterVector,
        inverted_params: ParameterVector,
        sensitivity: SensitivityAnalyzer,
        simulated_oil: Dict[str, Tuple[np.ndarray, np.ndarray]],
        simulated_water: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ) -> None:
        import os
        os.makedirs(self.save_dir, exist_ok=True)

        self.plot_error_curve()
        self.plot_parameter_update(initial_params, inverted_params)
        for k in range(self.grid.nz):
            self.plot_sensitivity_heatmap_2d(sensitivity, layer_k=k)
        for well_name in history_data.well_names:
            if well_name in simulated_oil and well_name in simulated_water:
                sim_times, oil_rates = simulated_oil[well_name]
                _, water_rates = simulated_water[well_name]
                self.plot_production_comparison(
                    well_name, history_data, oil_rates, water_rates, sim_times
                )
