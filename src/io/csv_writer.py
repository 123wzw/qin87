"""
CSV 输出模块，用于输出工程指标
"""
from __future__ import annotations

import csv
import os
from typing import List, Optional


class CSVWriter:
    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self._recovery_file = os.path.join(output_dir, "recovery_factor.csv")
        self._watercut_file = os.path.join(output_dir, "water_cut.csv")
        self._recovery_data: List[tuple] = []
        self._watercut_data: List[tuple] = []

    def add_recovery_factor(self, time: float, recovery_factor: float) -> None:
        self._recovery_data.append((time, recovery_factor))

    def add_water_cut(self, time: float, water_cut: float) -> None:
        self._watercut_data.append((time, water_cut))

    def write_all(self) -> None:
        self._write_recovery_factor()
        self._write_water_cut()

    def _write_recovery_factor(self) -> None:
        with open(self._recovery_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "recovery_factor"])
            for t, rf in self._recovery_data:
                writer.writerow([f"{t:.6e}", f"{rf:.6f}"])

    def _write_water_cut(self) -> None:
        with open(self._watercut_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "water_cut"])
            for t, wc in self._watercut_data:
                writer.writerow([f"{t:.6e}", f"{wc:.6f}"])

    def get_recovery_factor_data(self) -> List[tuple]:
        return self._recovery_data.copy()

    def get_water_cut_data(self) -> List[tuple]:
        return self._watercut_data.copy()
