"""Data and model drift detection using Evidently."""

from pathlib import Path
from typing import Optional

import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


class DriftDetector:
    """Detects feature / target distribution drift between reference and current data."""

    def __init__(self, config: Optional[dict] = None):
        self.cfg = config or load_config()
        self.drift_dir = Path(self.cfg["paths"]["drift_data"])
        self.drift_dir.mkdir(parents=True, exist_ok=True)

    def check_data_drift(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        save_html: bool = True,
    ) -> dict:
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)
        result = report.as_dict()

        if save_html:
            out_path = self.drift_dir / "data_drift_report.html"
            report.save_html(str(out_path))
            log.info(f"Data drift report saved → {out_path}")

        n_drifted = result["metrics"][0]["result"]["number_of_drifted_columns"]
        n_total = result["metrics"][0]["result"]["number_of_columns"]
        share = result["metrics"][0]["result"]["share_of_drifted_columns"]
        log.info(f"Data drift: {n_drifted}/{n_total} columns drifted ({share:.1%})")
        return {
            "drifted_columns": n_drifted,
            "total_columns": n_total,
            "drift_share": share,
            "dataset_drift": result["metrics"][0]["result"]["dataset_drift"],
        }

    def check_target_drift(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        save_html: bool = True,
    ) -> dict:
        report = Report(metrics=[TargetDriftPreset()])
        report.run(reference_data=reference, current_data=current)

        if save_html:
            out_path = self.drift_dir / "target_drift_report.html"
            report.save_html(str(out_path))
            log.info(f"Target drift report saved → {out_path}")

        return report.as_dict()
