"""
models/vitals_forecast.py
Time-series forecasting of patient vitals using Prophet.
Predicts next 24 hours of heart rate, BP, SpO2.
"""
import pickle
import warnings
import pandas as pd
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")
DATA_DIR   = Path(__file__).parent.parent / "data"
MODELS_DIR = Path(__file__).parent

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Prophet not installed. Using fallback ARIMA-style simple forecast.")


# ── Simple fallback forecaster (no Prophet required) ─────────────────────────
class SimpleForecast:
    """Rolling-mean + noise forecaster as a Prophet fallback."""
    def __init__(self, window: int = 6):
        self.window = window
        self.last_values = {}
        self.last_std = {}

    def fit(self, series: pd.Series):
        self.last_values = series.rolling(self.window, min_periods=1).mean().iloc[-1]
        self.last_std    = series.std()
        return self

    def predict(self, steps: int = 6) -> pd.DataFrame:
        preds = np.random.normal(
            self.last_values,
            self.last_std * 0.3,
            steps,
        )
        return pd.DataFrame({"yhat": preds,
                             "yhat_lower": preds - self.last_std,
                             "yhat_upper": preds + self.last_std})


# ── Prophet forecaster ────────────────────────────────────────────────────────
def forecast_vital_prophet(vitals_df: pd.DataFrame,
                            patient_id: str,
                            vital: str = "heart_rate",
                            hours_ahead: int = 24) -> pd.DataFrame:
    """Returns a DataFrame with ds, yhat, yhat_lower, yhat_upper."""
    pat = vitals_df[vitals_df["patient_id"] == patient_id].copy()
    pat = pat[["timestamp", vital]].rename(columns={"timestamp": "ds", vital: "y"})
    pat["ds"] = pd.to_datetime(pat["ds"])
    pat = pat.dropna().sort_values("ds")

    if len(pat) < 5:
        raise ValueError(f"Not enough vitals for patient {patient_id}")

    m = Prophet(
        changepoint_prior_scale=0.05,
        seasonality_mode="additive",
        daily_seasonality=False,
        weekly_seasonality=False,
        interval_width=0.9,
    )
    m.fit(pat)

    future = m.make_future_dataframe(periods=hours_ahead, freq="H")
    forecast = m.predict(future)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(hours_ahead)


# ── Simple forecaster (no Prophet) ───────────────────────────────────────────
def forecast_vital_simple(vitals_df: pd.DataFrame,
                           patient_id: str,
                           vital: str = "heart_rate",
                           hours_ahead: int = 24) -> pd.DataFrame:
    pat = vitals_df[vitals_df["patient_id"] == patient_id].copy()
    pat = pat[["timestamp", vital]].sort_values("timestamp")

    series = pat[vital].dropna()
    sf = SimpleForecast()
    sf.fit(series)
    preds = sf.predict(hours_ahead)

    last_ts = pd.to_datetime(pat["timestamp"].max())
    preds["ds"] = [last_ts + pd.Timedelta(hours=i+1) for i in range(hours_ahead)]
    return preds[["ds", "yhat", "yhat_lower", "yhat_upper"]]


# ── Public interface ──────────────────────────────────────────────────────────
def forecast_vitals(patient_id: str,
                    vitals_df: pd.DataFrame = None,
                    vital: str = "heart_rate",
                    hours_ahead: int = 24) -> dict:
    if vitals_df is None:
        vitals_df = pd.read_csv(DATA_DIR / "vitals.csv", parse_dates=["timestamp"])

    if PROPHET_AVAILABLE:
        forecast = forecast_vital_prophet(vitals_df, patient_id, vital, hours_ahead)
    else:
        forecast = forecast_vital_simple(vitals_df, patient_id, vital, hours_ahead)

    return {
        "patient_id":  patient_id,
        "vital":       vital,
        "hours_ahead": hours_ahead,
        "forecast": forecast.to_dict(orient="records"),
    }


if __name__ == "__main__":
    df = pd.read_csv(DATA_DIR / "vitals.csv", parse_dates=["timestamp"])
    pid = df["patient_id"].iloc[0]
    result = forecast_vitals(pid, df, "heart_rate", 12)
    print(f"Forecast for {pid} (heart_rate, next 12h):")
    for row in result["forecast"][:3]:
        print(f"  {row['ds']}  →  {row['yhat']:.1f} bpm")
