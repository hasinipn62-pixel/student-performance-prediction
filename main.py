import joblib, pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI()
model = joblib.load("model.pkl")

class Student(BaseModel):
    studytime: int = Field(ge=1, le=4)
    failures: int = Field(ge=0, le=3)
    absences: int = Field(ge=0, le=93)
    higher: int = Field(ge=0, le=1)
    G1: int = Field(ge=0, le=20)
    G2: int = Field(ge=0, le=20)

@app.get("/")
def home():
    return FileResponse("index.html")

@app.post("/predict")
def predict(s: Student):
    mark = float(model.predict(pd.DataFrame([s.model_dump()]))[0])
    mark = max(0, min(20, mark))
    return {"mark": round(mark, 1),
            "status": "Likely to pass" if mark >= 10 else "Needs support"}
