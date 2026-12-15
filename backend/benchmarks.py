"""Precomputed SPH phase-space and Leinhardt-Stewart (2012) benchmark grid store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy.spatial import cKDTree

SPH_GRID_FILENAME = "sph_extended_phase_grid.csv"
LS_GRID_FILENAME = "leinhardt_stewart_benchmark_grid.csv"

# Normalization scales for Euclidean KD-tree lookup across heterogeneous units
_NORM_SCALES = np.array([5.0, 1.0, 90.0, 15.0, 0.7], dtype=np.float64)


class BenchmarkGridSummary(BaseModel):
    sph_grid_rows: int
    ls_grid_rows: int
    total_benchmark_rows: int
    regime_distribution: dict[str, int]
    parameter_bounds: dict[str, list[float]]
    nearest_sph_match: dict[str, Any] | None = None
    nearest_ls_match: dict[str, Any] | None = None


@dataclass
class BenchmarkStore:
    """In-memory indexed benchmark grid store for analytical cross-checks and lookups."""

    sph_df: pd.DataFrame
    ls_df: pd.DataFrame
    sph_tree: cKDTree | None
    ls_tree: cKDTree | None
    regime_distribution: dict[str, int]
    parameter_bounds: dict[str, list[float]]

    @property
    def total_rows(self) -> int:
        return int(len(self.sph_df) + len(self.ls_df))

    @classmethod
    def load(cls, data_dir: Path) -> "BenchmarkStore":
        sph_path = data_dir / SPH_GRID_FILENAME
        ls_path = data_dir / LS_GRID_FILENAME

        sph_df = pd.read_csv(sph_path) if sph_path.exists() else pd.DataFrame()
        ls_df = pd.read_csv(ls_path) if ls_path.exists() else pd.DataFrame()

        sph_tree = None
        regime_distribution: dict[str, int] = {}
        parameter_bounds: dict[str, list[float]] = {}

        if not sph_df.empty:
            sph_coords = sph_df[
                ["M_tar", "gamma", "impact_angle_deg", "v_mutual", "target_core_fraction"]
            ].to_numpy(dtype=np.float64)
            sph_tree = cKDTree(sph_coords / _NORM_SCALES)
            counts = sph_df["predicted_regime"].value_counts().to_dict()
            regime_distribution = {str(k): int(v) for k, v in counts.items()}
            parameter_bounds = {
                "M_tar": [float(sph_df["M_tar"].min()), float(sph_df["M_tar"].max())],
                "gamma": [float(sph_df["gamma"].min()), float(sph_df["gamma"].max())],
                "impact_angle_deg": [
                    float(sph_df["impact_angle_deg"].min()),
                    float(sph_df["impact_angle_deg"].max()),
                ],
                "v_mutual": [float(sph_df["v_mutual"].min()), float(sph_df["v_mutual"].max())],
                "target_core_fraction": [
                    float(sph_df["target_core_fraction"].min()),
                    float(sph_df["target_core_fraction"].max()),
                ],
            }

        ls_tree = None
        if not ls_df.empty:
            ls_coords = ls_df[
                ["M_tar", "gamma", "impact_angle_deg", "v_mutual", "initial_core_fraction"]
            ].to_numpy(dtype=np.float64)
            ls_tree = cKDTree(ls_coords / _NORM_SCALES)

        return cls(
            sph_df=sph_df,
            ls_df=ls_df,
            sph_tree=sph_tree,
            ls_tree=ls_tree,
            regime_distribution=regime_distribution,
            parameter_bounds=parameter_bounds,
        )

    def lookup(
        self,
        m_tar: float,
        gamma: float,
        impact_angle_deg: float,
        v_mutual: float,
        target_core_fraction: float,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Return nearest calibrated SPH surrogate and Leinhardt-Stewart analytical rows."""
        query = np.array(
            [m_tar, gamma, impact_angle_deg, v_mutual, target_core_fraction],
            dtype=np.float64,
        ) / _NORM_SCALES

        nearest_sph: dict[str, Any] | None = None
        if self.sph_tree is not None and not self.sph_df.empty:
            _, idx = self.sph_tree.query(query)
            row = self.sph_df.iloc[int(idx)]
            nearest_sph = {
                k: (str(v) if isinstance(v, str) else float(v))
                for k, v in row.to_dict().items()
            }

        nearest_ls: dict[str, Any] | None = None
        if self.ls_tree is not None and not self.ls_df.empty:
            _, idx = self.ls_tree.query(query)
            row = self.ls_df.iloc[int(idx)]
            nearest_ls = {k: float(v) for k, v in row.to_dict().items()}

        return nearest_sph, nearest_ls

    def summary(
        self,
        *,
        m_tar: float | None = None,
        gamma: float | None = None,
        impact_angle_deg: float | None = None,
        v_mutual: float | None = None,
        target_core_fraction: float = 0.3,
    ) -> BenchmarkGridSummary:
        nearest_sph: dict[str, Any] | None = None
        nearest_ls: dict[str, Any] | None = None
        if (
            m_tar is not None
            and gamma is not None
            and impact_angle_deg is not None
            and v_mutual is not None
        ):
            nearest_sph, nearest_ls = self.lookup(
                m_tar, gamma, impact_angle_deg, v_mutual, target_core_fraction
            )

        return BenchmarkGridSummary(
            sph_grid_rows=int(len(self.sph_df)),
            ls_grid_rows=int(len(self.ls_df)),
            total_benchmark_rows=self.total_rows,
            regime_distribution=self.regime_distribution,
            parameter_bounds=self.parameter_bounds,
            nearest_sph_match=nearest_sph,
            nearest_ls_match=nearest_ls,
        )
