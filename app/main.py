from fastapi import FastAPI, HTTPException 
from fastapi.middleware.cors import CORSMiddleware 
from app.schemas import PredictRequest, PredictResponse 
from app.model_loader import bundle 

THRESHOLD = 0.7  

app = FastAPI(title="Medical Risk API", version="1.0.0") 

app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"], 
)

@app.on_event("startup")
def load_artifacts() -> None:
    try:
        bundle.load()
        print("Artifacts loaded")   
    except Exception as e:
        print(f"Failed to load artifacts: {e}") 
        raise   

@app.get("/health")
def health():
    return {"status": "ok", "model_version": bundle.version} 

@app.post("/predict", response_model=PredictResponse) 
def predict(req: PredictRequest): 
    try:
        payload = req.model_dump() 
        x = bundle.vectorize(payload) 
        prob = bundle.predict_proba(x) 
        label = "High" if prob >= THRESHOLD else "Low" 

        details = []
        if payload["systolic_bp"] >= 140: 
            details.append("High systolic BP")
        if payload["troponin"] > 0.04:
            details.append("Elevated troponin")

        return PredictResponse(
            label=label,
            prob=round(prob, 3),
            model_version=bundle.version,
            details=details or None
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
