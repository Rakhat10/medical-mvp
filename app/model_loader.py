
import json
import pickle
from pathlib import Path
import numpy as np
from typing import List

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"  

class ModelBundle:
    def __init__(self) -> None:
        self.model = None      
        self.feature_order: List[str] = [] 
        self.version: str = "unknown"

    def load(self) -> None:
        with open(ARTIFACTS_DIR / "model.pkl", "rb") as f:
            self.model = pickle.load(f)

        with open(ARTIFACTS_DIR / "feature_order.json", "r", encoding="utf-8") as f:
            self.feature_order = json.load(f) 

        with open(ARTIFACTS_DIR / "version.txt", "r", encoding="utf-8") as f:
            self.version = f.read().strip()

    def vectorize(self, payload: dict) -> np.ndarray:
        values = [payload[name] for name in self.feature_order] 
        return np.array([values], dtype=float)

    def predict_proba(self, X: np.ndarray) -> float:
        proba = self.model.predict_proba(X)[:, 1]
        return float(proba[0]) 

bundle = ModelBundle() 