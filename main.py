# ---------------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------------

import pickle
import logging

from pathlib import Path
from typing import Literal

import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field


# ---------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.sav"

TEMPLATE_DIR = BASE_DIR / "templates"


# ---------------------------------------------------------
# LOGGING CONFIGURATION
# ---------------------------------------------------------

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# FASTAPI APPLICATION
# ---------------------------------------------------------

app = FastAPI(
    title="Agriculture Crop Yield Prediction API",

    description="""
    Agriculture Crop Yield Prediction using Machine Learning.

    This application predicts crop yield based on
    agricultural and environmental parameters.
    """,

    version="1.0.0"
)


# ---------------------------------------------------------
# TEMPLATE CONFIGURATION
# ---------------------------------------------------------

templates = Jinja2Templates(
    directory=str(TEMPLATE_DIR)
)


# ---------------------------------------------------------
# LOAD MACHINE LEARNING MODEL
# ---------------------------------------------------------

try:

    with open(MODEL_PATH, "rb") as file:

        pipeline = pickle.load(file)

    logger.info("Machine Learning model loaded successfully")


except Exception as error:

    logger.exception("Model loading failed")

    raise RuntimeError(
        f"Unable to load model: {error}"
    )


# ---------------------------------------------------------
# INPUT DATA VALIDATION
# ---------------------------------------------------------

class CropInput(BaseModel):

    crop: Literal[
        "Rice",
        "Wheat",
        "Maize",
        "Cotton",
        "Barley"
    ]

    region: Literal[
        "North",
        "South",
        "East",
        "West"
    ]

    soil_type: Literal[
        "Loam",
        "Clay",
        "Sandy",
        "Silt"
    ]

    rainfall: float = Field(
        ge=0,
        le=10000
    )

    temperature: float = Field(
        ge=-10,
        le=60
    )

    fertilizer: Literal[0, 1]

    irrigation: Literal[0, 1]

    weather: Literal[
        "Sunny",
        "Rainy",
        "Cloudy"
    ]

    days_to_harvest: int = Field(
        ge=1,
        le=1000
    )


# ---------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------

@app.get("/", include_in_schema=False)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )


# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------

@app.get("/health")
async def health_check():

    return {

        "status": "healthy",

        "message": "Agriculture Crop Yield Prediction API is running"

    }


# ---------------------------------------------------------
# MODEL INFORMATION
# ---------------------------------------------------------

@app.get("/model-info")
async def model_info():

    return {

        "model_name": "Agriculture Crop Yield Prediction",

        "algorithm": "XGBoost",

        "model_status": "Loaded successfully",

        "version": "1.0.0"

    }


# ---------------------------------------------------------
# CROP YIELD PREDICTION
# ---------------------------------------------------------

@app.post("/predict")
async def predict_crop_yield(data: CropInput):

    try:

        # Convert input data into DataFrame

        input_data = pd.DataFrame([{

            "Crop": data.crop,

            "Region": data.region,

            "Soil_Type": data.soil_type,

            "Rainfall_mm": data.rainfall,

            "Temperature_Celsius": data.temperature,

            "Fertilizer_Used": data.fertilizer,

            "Irrigation_Used": data.irrigation,

            "Weather_Condition": data.weather,

            "Days_to_Harvest": data.days_to_harvest

        }])


        # Machine Learning Prediction

        prediction = pipeline.predict(input_data)[0]


        # Prepare response

        return {

            "success": True,

            "crop": data.crop,

            "predicted_yield": round(float(prediction), 2),

            "unit": "tons/ha",

            "message": "Crop yield prediction completed successfully"

        }


    except Exception as error:

        logger.exception("Prediction failed")

        raise HTTPException(

            status_code=500,

            detail=f"Prediction failed: {str(error)}"

        )


# ---------------------------------------------------------
# ABOUT APPLICATION
# ---------------------------------------------------------

@app.get("/about")
async def about():

    return {

        "application": "Agriculture Crop Yield Prediction",

        "description": "Machine Learning based crop yield prediction system",

        "framework": "FastAPI",

        "model": "XGBoost"

    }


# ---------------------------------------------------------
# RUN APPLICATION
# ---------------------------------------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )