from pydantic import BaseModel, Field
from typing import List, Optional

class PredictRequest(BaseModel):
    age: float = Field(..., ge=0, le=120)
    gender: int = Field(..., ge=0, le=1)
    heart_rate: float = Field(..., ge=20, e=250)
    systolic_bp: float = Field(..., ge=60, le=260)
    diastolic_bp: float = Field(..., ge=30, le=200)
    blood_sugar: float = Field(..., ge=20, le=600)
    ckmb: float = Field(..., ge=0, le=100)
    troponin: float= Field(..., ge=0, le=100)

class PredictResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    label: str
    prob: float
    model_version: str
    details: Optional[List[str]] = None