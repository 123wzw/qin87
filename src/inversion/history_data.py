"""
历史生产数据读取模块
支持从 CSV 文件读取实际产油量、产水量等历史数据
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class ProductionDataPoint:
    time: float
    well_name: str
    oil_rate: float = 0.0
    water_rate: float = 0.0
    gas_rate: float = 0.0
    pressure: Optional[float] = None
    water_cut: Optional[float] = None
    oil_cumulative: Optional[float] = None
    water_cumulative: Optional[float] = None


@dataclass
class HistoryData:
    data_points: List[ProductionDataPoint] = field(default_factory=list)
    well_names: List[str] = field(default_factory=list)

    def load_from_csv(self, filepath: str) -> None:
        with open(filepath, "r") as f:
            lines = f.readlines()

        if not lines:
            raise ValueError("Empty history data file")

        header = [h.strip().lower() for h in lines[0].split(",")]

        time_idx = self._find_column(header, ["time", "days", "t", "日期", "时间"])
        well_idx = self._find_column(header, ["well", "well_name", "井名", "井"])
        oil_idx = self._find_column(header, ["oil_rate", "oil", "q_oil", "产油", "产油量"])
        water_idx = self._find_column(header, ["water_rate", "water", "q_water", "产水", "产水量"])
        pressure_idx = self._find_column(header, ["pressure", "bhp", "压力", "井底流压"])
        wc_idx = self._find_column(header, ["water_cut", "wc", "含水率"])

        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue

            time_days = float(parts[time_idx]) if time_idx is not None else 0.0
            time_seconds = time_days * 86400.0
            well_name = parts[well_idx].strip() if well_idx is not None else "DEFAULT"

            oil_rate = float(parts[oil_idx]) if oil_idx is not None and parts[oil_idx].strip() else 0.0
            water_rate = float(parts[water_idx]) if water_idx is not None and parts[water_idx].strip() else 0.0
            pressure = float(parts[pressure_idx]) if pressure_idx is not None and parts[pressure_idx].strip() else None
            wc = float(parts[wc_idx]) if wc_idx is not None and parts[wc_idx].strip() else None

            dp = ProductionDataPoint(
                time=time_seconds,
                well_name=well_name,
                oil_rate=oil_rate,
                water_rate=water_rate,
                pressure=pressure,
                water_cut=wc,
            )
            self.data_points.append(dp)

            if well_name not in self.well_names:
                self.well_names.append(well_name)

        self.data_points.sort(key=lambda x: (x.well_name, x.time))

    @staticmethod
    def _find_column(header: List[str], candidates: List[str]) -> Optional[int]:
        for idx, col in enumerate(header):
            for cand in candidates:
                if cand.lower() in col:
                    return idx
        return None

    def get_well_data(self, well_name: str) -> List[ProductionDataPoint]:
        return [dp for dp in self.data_points if dp.well_name == well_name]

    def get_times(self, well_name: Optional[str] = None) -> np.ndarray:
        if well_name is None:
            points = self.data_points
        else:
            points = self.get_well_data(well_name)
        return np.array([dp.time for dp in points], dtype=np.float64)

    def get_oil_rates(self, well_name: Optional[str] = None) -> np.ndarray:
        if well_name is None:
            points = self.data_points
        else:
            points = self.get_well_data(well_name)
        return np.array([dp.oil_rate for dp in points], dtype=np.float64)

    def get_water_rates(self, well_name: Optional[str] = None) -> np.ndarray:
        if well_name is None:
            points = self.data_points
        else:
            points = self.get_well_data(well_name)
        return np.array([dp.water_rate for dp in points], dtype=np.float64)

    def get_pressures(self, well_name: Optional[str] = None) -> np.ndarray:
        if well_name is None:
            points = self.data_points
        else:
            points = self.get_well_data(well_name)
        return np.array([dp.pressure if dp.pressure is not None else 0.0 for dp in points], dtype=np.float64)

    def interpolate_oil_rate(self, well_name: str, time: float) -> float:
        return self._interpolate(well_name, time, "oil")

    def interpolate_water_rate(self, well_name: str, time: float) -> float:
        return self._interpolate(well_name, time, "water")

    def _interpolate(self, well_name: str, time: float, kind: str) -> float:
        points = self.get_well_data(well_name)
        if not points:
            return 0.0

        times = np.array([dp.time for dp in points])
        if kind == "oil":
            values = np.array([dp.oil_rate for dp in points])
        else:
            values = np.array([dp.water_rate for dp in points])

        if time <= times[0]:
            return values[0]
        if time >= times[-1]:
            return values[-1]

        idx = np.searchsorted(times, time) - 1
        idx = max(0, min(idx, len(times) - 2))
        t0, t1 = times[idx], times[idx + 1]
        v0, v1 = values[idx], values[idx + 1]
        if t1 == t0:
            return v0
        return v0 + (v1 - v0) * (time - t0) / (t1 - t0)
