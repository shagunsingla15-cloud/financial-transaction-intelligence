"""Model settings come from the project's own saved config. Nothing is retrained or re-scored here."""
import json
from utils.helpers import ROOT

CONFIG_PATH = ROOT / "models" / "model_config.json"
MODEL_LABEL = "LightGBM (lgbm_final)"       # models/lgbm_final.joblib

# Optional alert severity split.
# Your project defines ONE decision threshold (models/model_config.json), so by default alerts have no
# severity bands and are all labelled "Flagged". If you decide on a probability above which an alert
# counts as High risk, set it here (e.g. 0.80): alerts >= this become "High", the rest "Medium".
HIGH_RISK_MIN_PROBABILITY = None

def get_threshold_info() -> dict:
    if not CONFIG_PATH.exists():
        return {}
    cfg = json.loads(CONFIG_PATH.read_text())
    return {"threshold": cfg.get("threshold"), "model_version": MODEL_LABEL}

def get_severity_config() -> dict:
    return {"high_min": HIGH_RISK_MIN_PROBABILITY}