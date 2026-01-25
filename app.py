
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

import uvicorn
import numpy as np
import pandas as pd
import pickle
import json
from pydantic import BaseModel

app = FastAPI()

templates = Jinja2Templates(directory="templates")


class inputvar(BaseModel):
    age: float
    sex: float
    bmi: float
    bp: float
    s1: float
    s2: float
    s3: float
    s4: float
    s5: float
    s6: float




#load the model from disk
regmodel = pickle.load(open('regmodel.pkl', 'rb'))
scaler = pickle.load(open('scaling.pkl', 'rb'))

@app.get("/")
def index():
    return templates.TemplateResponse("home.html", {"request": {}})

@app.post("/predict")
def predict(req: Request,
            age: float = Form(...),
            sex: float = Form(...),
            bmi: float = Form(...),
            bp: float = Form(...),
            s1: float = Form(...),
            s2: float = Form(...),
            s3: float = Form(...),
            s4: float = Form(...),
            s5: float = Form(...),
            s6: float = Form(...),
            ):
    data = [age, sex, bmi, bp, s1, s2, s3, s4, s5, s6]
    data = np.array(data).reshape(1,-1)

    scaled_data = scaler.transform(data)
    predicted = regmodel.predict(scaled_data)
    return templates.TemplateResponse("home.html", {"request": req, "prediction": f"Predicted Disease Progression: {predicted[0]:.2f}"})





if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)  


