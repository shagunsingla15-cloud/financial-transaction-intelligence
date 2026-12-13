"""Model settings come from the project's own saved config. Nothing is retrained or re-scored here."""
import json
from utils.helpers import ROOT

CONFIG_PATH = ROOT / "models" / "model_config.json"
MODEL_LABEL = "LightGBM (lgbm_final)"       # models/lgbm_final.joblib

def get_threshold_info() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    cfg = json.loads(CONFIG_PATH.read_text())
    return {"threshold": cfg.get("threshold"), "model_version": MODEL_LABEL}