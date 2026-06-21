"""
两相流物性模型：流体属性、相对渗透率、毛管压力
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class FluidProperties:
    oil_viscosity: float = 1.0e-3
    water_viscosity: float = 5.0e-4
    oil_density: float = 800.0
    water_density: float = 1000.0
    oil_compressibility: float = 1.0e-9
    water_compressibility: float = 4.0e-10
    reference_pressure: float = 1.0e5

    def oil_viscosity_at_pressure(self, pressure: np.ndarray) -> np.ndarray:
        return np.full_like(pressure, self.oil_viscosity)

    def water_viscosity_at_pressure(self, pressure: np.ndarray) -> np.ndarray:
        return np.full_like(pressure, self.water_viscosity)

    def oil_density_at_pressure(self, pressure: np.ndarray) -> np.ndarray:
        dp = pressure - self.reference_pressure
        return self.oil_density * (1.0 + self.oil_compressibility * dp)

    def water_density_at_pressure(self, pressure: np.ndarray) -> np.ndarray:
        dp = pressure - self.reference_pressure
        return self.water_density * (1.0 + self.water_compressibility * dp)


@dataclass
class RelativePermeability:
    swr: float = 0.2
    sor: float = 0.15
    krw_max: float = 0.4
    kro_max: float = 0.9
    nw: float = 2.0
    no: float = 2.0

    def effective_water_saturation(self, sw: np.ndarray) -> np.ndarray:
        swe = (sw - self.swr) / (1.0 - self.swr - self.sor)
        return np.clip(swe, 0.0, 1.0)

    def effective_oil_saturation(self, sw: np.ndarray) -> np.ndarray:
        so = 1.0 - sw
        soe = (so - self.sor) / (1.0 - self.swr - self.sor)
        return np.clip(soe, 0.0, 1.0)

    def krw(self, sw: np.ndarray) -> np.ndarray:
        swe = self.effective_water_saturation(sw)
        return self.krw_max * swe**self.nw

    def kro(self, sw: np.ndarray) -> np.ndarray:
        soe = self.effective_oil_saturation(sw)
        return self.kro_max * soe**self.no

    def dkrw_dsw(self, sw: np.ndarray) -> np.ndarray:
        swe = self.effective_water_saturation(sw)
        denom = 1.0 - self.swr - self.sor
        return self.krw_max * self.nw * swe ** (self.nw - 1.0) / denom

    def dkro_dsw(self, sw: np.ndarray) -> np.ndarray:
        soe = self.effective_oil_saturation(sw)
        denom = 1.0 - self.swr - self.sor
        return -self.kro_max * self.no * soe ** (self.no - 1.0) / denom


@dataclass
class CapillaryPressure:
    swr: float = 0.2
    sor: float = 0.15
    entry_pressure: float = 5000.0
    max_pc: float = 5.0e5
    c: float = 1.0

    def effective_water_saturation(self, sw: np.ndarray) -> np.ndarray:
        swe = (sw - self.swr) / (1.0 - self.swr - self.sor)
        return np.clip(swe, 1e-6, 1.0 - 1e-6)

    def pc(self, sw: np.ndarray) -> np.ndarray:
        swe = self.effective_water_saturation(sw)
        pc = self.entry_pressure * swe ** (-1.0 / self.c)
        return np.clip(pc, -self.max_pc, self.max_pc)

    def dpc_dsw(self, sw: np.ndarray) -> np.ndarray:
        swe = self.effective_water_saturation(sw)
        denom = 1.0 - self.swr - self.sor
        dpc_dswe = -self.entry_pressure / self.c * swe ** (-1.0 / self.c - 1.0)
        return dpc_dswe / denom
