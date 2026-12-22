"""
Model loader for ThermoSense API.

Loads trained models from the models/ directory at startup and provides
a unified interface for the API routes to generate forecasts.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import hashlib
import os
import tempfile

from src.data.fetcher import fetch_forecast_open_meteo
from src.data.preprocess import load_processed
from src.features.engineer import build_feature_matrix

try:
    from src.models.sarima_model import SARIMAXModel
    _SARIMA_AVAILABLE = True
except Exception as exc:  # ImportError / missing native libs
    SARIMAXModel = None  # type: ignore[misc, assignment]
    _SARIMA_AVAILABLE = False
    print(f"[ModelManager] SARIMA unavailable: {exc}")

try:
    from src.models.lgbm_model import LGBMForecastModel
    _LGBM_AVAILABLE = True
except Exception as exc:  # ImportError / libgomp missing on some hosts
    LGBMForecastModel = None  # type: ignore[misc, assignment]
    _LGBM_AVAILABLE = False
    print(f"[ModelManager] LightGBM unavailable: {exc}")

try:
    from src.models.ensemble import EnsembleStacker
    _ENSEMBLE_AVAILABLE = True
except Exception as exc:
    EnsembleStacker = None  # type: ignore[misc, assignment]
    _ENSEMBLE_AVAILABLE = False
    print(f"[ModelManager] Ensemble unavailable: {exc}")

try:
    from src.models.tft_model import TFTModel
    _TFT_AVAILABLE = True
except Exception:
    _TFT_AVAILABLE = False

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = _PROJECT_ROOT / "models"
PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"

BACKTEST_PATH = MODELS_DIR / "backtest.json"


def load_conformal_halfwidths(path: Path = BACKTEST_PATH) -> Dict[str, Dict[int, float]]:
    """Per-model, per-horizon 90% conformal half-widths from the last backtest.

    These are the intervals whose coverage ``scripts/run_backtest.py`` measures
    and reports; serving anything else means the published coverage number
    describes an interval the API does not return. Entries that are not finite
    and positive are dropped, because an infinite half-width is the honest
    "this data cannot support the level" answer and must not be served as a
    number.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    block = data.get("conformal_90")
    if not isinstance(block, dict):
        return {}
    out: Dict[str, Dict[int, float]] = {}
    for model, horizons in block.items():
        if not isinstance(horizons, dict):
            continue
        widths: Dict[int, float] = {}
        for day, entry in horizons.items():
            if not isinstance(day, str) or not day.startswith("day") or not isinstance(entry, dict):
                continue
            try:
                horizon = int(day[3:])
                halfwidth = float(entry["halfwidth_c"])
            except (ValueError, KeyError, TypeError):
                continue
            if np.isfinite(halfwidth) and halfwidth > 0:
                widths[horizon] = halfwidth
        if widths:
            out[model] = widths
    return out


def _load_with_identity(path: Path, load_fn) -> str:
    """Load a model and capture its artifact identity from the SAME bytes.

    The source file is streamed once into a private snapshot while hashing;
    deserialization then reads the snapshot, never the original path. A
    file replaced on disk around the read cannot split the binding: the
    digest always covers exactly the snapshot bytes handed to the loader -
    old bytes, new bytes, or a torn mid-replacement mix. The digest
    identifies precisely that snapshot; provenance is only shown if it
    matches a registry record. A
    naive load(path)-then-rehash(path) pair has none of these guarantees.
    Returns the sha256[:16] of the deserialized snapshot bytes.
    """
    digest = hashlib.sha256()
    fd, snapshot = tempfile.mkstemp(prefix="ts-model-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "wb") as out, open(path, "rb") as src:
            for block in iter(lambda: src.read(1 << 20), b""):
                digest.update(block)
                out.write(block)
        load_fn(snapshot)
        return digest.hexdigest()[:16]
    finally:
        try:
            os.unlink(snapshot)
        except OSError:
            pass


class ModelManager:
    """
    Manages loaded models and generates forecasts for the API layer.
    Thread-safe for use in a FastAPI application.
    """

    def __init__(self):
        self.conformal_halfwidths: Dict[str, Dict[int, float]] = load_conformal_halfwidths()
        self.sarima: Optional[SARIMAXModel] = None
        self.lgbm_models: Dict[int, LGBMForecastModel] = {}
        self.tft = None
        self.ensemble: Optional[EnsembleStacker] = None
        self.is_loaded = False
        self._results: Dict = {}
        # Artifact identity captured AT LOAD through _load_with_identity:
        # deserialization and digest read one immutable snapshot, so a
        # replaced artifact can never re-identify the in-memory model.
        self.artifact_hashes: Dict[str, str] = {}

    def load_models(self, config: dict) -> None:
        """Load all available trained models from disk."""
        loaded = []

        sarima_path = MODELS_DIR / "sarima.pkl"
        if _SARIMA_AVAILABLE and sarima_path.exists():
            self.sarima = SARIMAXModel(config.get("models", {}).get("sarima", {}))
            self.artifact_hashes["sarima.pkl"] = _load_with_identity(sarima_path, self.sarima.load)
            loaded.append("sarima")

        lgbm_cfg = config.get("models", {}).get("lgbm", {})
        if _LGBM_AVAILABLE:
            for h in [1, 2, 3]:
                lgbm_path = MODELS_DIR / f"lgbm_h{h}.pkl"
                if lgbm_path.exists():
                    m = LGBMForecastModel(lgbm_cfg, horizon=h)
                    self.artifact_hashes[f"lgbm_h{h}.pkl"] = _load_with_identity(lgbm_path, m.load)
                    self.lgbm_models[h] = m
                    if "lgbm" not in loaded:
                        loaded.append("lgbm")

        if _TFT_AVAILABLE:
            tft_ckpt = MODELS_DIR / "tft.ckpt"
            tft_meta = MODELS_DIR / "tft.meta.pkl"
            if tft_ckpt.exists() and tft_meta.exists():
                try:
                    tft_cfg = config.get("models", {}).get("tft", {})
                    self.tft = TFTModel(tft_cfg)
                    # TFT is a checkpoint FAMILY: load() derives .ckpt and
                    # .meta.pkl siblings from this path, and tft.pkl itself
                    # usually does not exist. A single-file snapshot cannot
                    # capture that contract, so TFT keeps its native load and
                    # records NO artifact identity: provenance for a
                    # TFT-served forecast is unknown, never guessed.
                    self.tft.load(str(MODELS_DIR / "tft.pkl"))
                    loaded.append("tft")
                except Exception as e:
                    print(f"[ModelManager] Failed to load TFT: {e}")
                    self.tft = None

        ens_path = MODELS_DIR / "ensemble.pkl"
        if _ENSEMBLE_AVAILABLE and ens_path.exists():
            ens_cfg = config.get("models", {}).get("ensemble", {})
            self.ensemble = EnsembleStacker(ens_cfg)
            self.artifact_hashes["ensemble.pkl"] = _load_with_identity(ens_path, self.ensemble.load)
            loaded.append("ensemble")

        results_path = MODELS_DIR / "results.json"
        if results_path.exists():
            with open(results_path) as f:
                self._results = json.load(f)

        self.is_loaded = len(loaded) > 0
        print(f"[ModelManager] Loaded models: {loaded if loaded else 'none'}")

    def _ensemble_bases_loaded(self) -> bool:
        """The ensemble is only a real choice when every base model its
        stacker was trained on actually loaded in this runtime.

        Vercel omits lightgbm (no native libgomp), so lgbm never loads
        there; without this guard the ensemble would be selected and
        forecast() would quietly feed it the historical mean for the
        missing input while still labelling the output "ensemble".
        """
        if not (self.ensemble and self.ensemble.is_fitted):
            return False
        loaded = {
            "sarima": bool(self.sarima and self.sarima.is_fitted),
            "lgbm": bool(self.lgbm_models),
            "tft": bool(self.tft and self.tft.is_fitted),
        }
        return all(loaded.get(name, False) for name in self.ensemble.base_model_names)

    def get_best_model_name(self) -> str:
        """Return the best available model by held-out test RMSE.

        Measured evidence beats assumed precedence: the ensemble is only
        served when its honest holdout error actually wins. Models with
        fewer than a week of held-out observations are not trusted with
        the pick.
        """
        available = []
        if self._ensemble_bases_loaded():
            available.append("ensemble")
        if self.tft and self.tft.is_fitted:
            available.append("tft")
        if self.lgbm_models:
            available.append("lgbm")
        if self.sarima and self.sarima.is_fitted:
            available.append("sarima")
        if not available:
            return "placeholder"

        best, best_rmse = None, None
        for name in available:
            day1 = (self._results or {}).get(name, {}).get("day1", {}) or {}
            rmse = day1.get("rmse")
            n = day1.get("n_observations") or 0
            if rmse is None or n < 7:
                continue
            if best_rmse is None or rmse < best_rmse:
                best, best_rmse = name, rmse
        if best:
            return best
        for name in ("ensemble", "tft", "lgbm", "sarima"):
            if name in available:
                return name
        return "placeholder"

    def data_through(self) -> Optional[date]:
        """Last day in the processed dataset that forecast inputs are built from."""
        try:
            latest = load_processed()["date"].max()
            return None if pd.isna(latest) else pd.Timestamp(latest).date()
        except Exception:
            return None

    def conformal_interval(
        self, model_name: str, horizon: int, point: float
    ) -> Optional[tuple[float, float, str, float]]:
        """Served interval for a point, taken from the measured conformal widths.

        Returns (lower, upper, method, coverage). The model's own entry is used
        when it exists; otherwise the widest width across models for that
        horizon, which is conservative but still a measured quantity. None when
        no backtest widths are available at all.
        """
        widths = self.conformal_halfwidths or {}
        own = widths.get(model_name, {}).get(horizon)
        if own is not None:
            return point - own, point + own, "conformal", 0.9
        pooled = [w[horizon] for w in widths.values() if horizon in w]
        if pooled:
            widest = max(pooled)
            return point - widest, point + widest, "conformal_conservative", 0.9
        return None

    def forecast(self, days: int = 3) -> List[Dict[str, Any]]:
        """
        Generate temperature forecasts for the next `days` days.
        Returns a list of dicts with predictions and intervals.
        """
        if not self.is_loaded:
            return self._placeholder_forecast(days)

        try:
            processed = load_processed()
            features = build_feature_matrix(processed, drop_na=True)
        except Exception as e:
            print(f"[ModelManager] Error loading data for forecast: {e}")
            return self._placeholder_forecast(days)

        forecasts = []
        selected_model = self.get_best_model_name()

        for horizon in range(1, days + 1):
            pred, lower, upper = None, None, None
            # A fallback at one horizon must not change what the next one tries first.
            model_name = selected_model

            if model_name == "ensemble" and self.ensemble:
                base_preds = {}
                if self.sarima and self.sarima.is_fitted:
                    try:
                        s_preds = self.sarima.predict(steps=horizon, future_df=features.tail(horizon))
                        base_preds["sarima"] = s_preds[-1:]
                    except Exception:
                        pass

                if horizon in self.lgbm_models:
                    try:
                        l_preds = self.lgbm_models[horizon].predict(steps=1, future_df=features.tail(1))
                        base_preds["lgbm"] = l_preds
                    except Exception:
                        pass

                if self.tft and self.tft.is_fitted:
                    try:
                        tft_result = self.tft.predict_intervals(steps=horizon, future_df=features)
                        base_preds["tft"] = np.array([float(tft_result["median"][horizon - 1])])
                    except Exception:
                        pass

                # A loaded base can still fail or lack this horizon. Never
                # feed an invented mean to a stacker trained on real outputs.
                if all(name in base_preds for name in self.ensemble.base_model_names):
                    try:
                        ens_pred = self.ensemble.predict(steps=1, base_predictions=base_preds, start_horizon=horizon)
                        pred = float(ens_pred[0])
                    except Exception:
                        pass

            # Try the selected model first, then the rest in default priority,
            # so the model that won the held-out comparison is the one served.
            order = [model_name] if model_name in ("tft", "lgbm", "sarima") else []
            order += [n for n in ("tft", "lgbm", "sarima") if n not in order]
            for name in order:
                if pred is not None:
                    break
                if name == "tft" and self.tft and self.tft.is_fitted:
                    try:
                        tft_result = self.tft.predict_intervals(steps=horizon, future_df=features)
                        pred = float(tft_result["median"][horizon - 1])
                        lower = float(tft_result["lower"][horizon - 1])
                        upper = float(tft_result["upper"][horizon - 1])
                        model_name = "tft"
                    except Exception:
                        pass
                elif name == "lgbm" and horizon in self.lgbm_models:
                    try:
                        l_preds = self.lgbm_models[horizon].predict(
                            steps=1, future_df=features.tail(1)
                        )
                        pred = float(l_preds[0])
                        model_name = "lgbm"
                    except Exception:
                        pass
                elif name == "sarima" and self.sarima and self.sarima.is_fitted:
                    try:
                        s_result = self.sarima.predict_intervals(
                            steps=horizon, future_df=features.tail(horizon)
                        )
                        pred = float(s_result["median"][-1])
                        lower = float(s_result["lower"][-1])
                        upper = float(s_result["upper"][-1])
                        model_name = "sarima"
                    except Exception:
                        pass

            if pred is None:
                pred = float(features["temp_c"].iloc[-1])
                model_name = "fallback"

            interval = self.conformal_interval(model_name, horizon, pred)
            if interval is not None:
                lower, upper, interval_method, interval_coverage = interval
            elif lower is not None and upper is not None:
                # The model produced its own band; it carries no measured coverage.
                interval_method, interval_coverage = "model", None
            else:
                lower, upper = pred - 1.5, pred + 1.5
                interval_method, interval_coverage = "uncalibrated", None

            forecasts.append({
                "horizon": horizon,
                "predicted_temp_c": round(pred, 2),
                "lower_bound_c": round(lower, 2),
                "upper_bound_c": round(upper, 2),
                "model_used": model_name,
                "interval_method": interval_method,
                "interval_coverage": interval_coverage,
            })

        return forecasts

    def get_results(self) -> Dict:
        """Return training results for the metrics endpoint."""
        return self._results

    def _placeholder_forecast(self, days: int) -> List[Dict[str, Any]]:
        """Fallback when no models are trained."""
        try:
            processed = load_processed()
            recent_temp = float(processed["temp_c"].iloc[-1])
        except Exception:
            recent_temp = 26.0

        forecasts = []
        for h in range(1, days + 1):
            forecasts.append({
                "horizon": h,
                "predicted_temp_c": round(recent_temp, 2),
                "lower_bound_c": round(recent_temp - 2.0, 2),
                "upper_bound_c": round(recent_temp + 2.0, 2),
                "interval_method": "uncalibrated",
                "interval_coverage": None,
                "model_used": "climatology",
            })
        return forecasts
