from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Load model at startup
model = joblib.load('model.pkl')

app = FastAPI()

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    label: str

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    # Get prediction from model (expects a list of texts)
    pred = model.predict([request.text])[0]
    return {"label": str(pred)}
