# Crop Yield Prediction System
### Machine Learning | XGBoost | FastAPI

## Overview

The Crop Yield Prediction System is a machine learning-based application designed to estimate agricultural crop yield using relevant environmental and agricultural parameters.

The application integrates a trained **XGBoost regression model** with **FastAPI** to provide predictions through an interactive web interface and REST API.

It aims to demonstrate how machine learning and API development can be combined to build practical, data-driven agricultural solutions.

## Key Features

- Machine Learning-based crop yield prediction.
- XGBoost model integration.
- FastAPI-powered backend.
- Interactive web interface for user input.
- Real-time prediction results.
- REST API endpoints.
- Automatic API documentation with Swagger UI.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | XGBoost, Scikit-learn |
| Data Processing | Pandas, NumPy |
| Backend Framework | FastAPI |
| ASGI Server | Uvicorn |
| Frontend | HTML, CSS |

## Application Workflow

1. User enters the required agricultural parameters.
2. FastAPI receives and validates the input.
3. Input data is processed and passed to the trained XGBoost model.
4. The model generates the predicted crop yield.
5. The prediction is returned and displayed to the user.

## Project Structure

```text
Crop-Yield-Prediction/
│
├── main.py
├── model.pkl
├── requirements.txt
├── README.md
└── ...
```

## Installation and Execution

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**2. Navigate to the project directory**

```bash
cd Crop-Yield-Prediction
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Start the FastAPI server**

```bash
uvicorn main:app --reload
```

**5. Access the application**

- Web Application: `http://127.0.0.1:8000`
- API Documentation: `http://127.0.0.1:8000/docs`

## API Documentation

The application uses FastAPI's built-in Swagger UI for API exploration and testing.

Users can access the API documentation to view available endpoints, provide input parameters, and test prediction requests.

## Project Objective

To develop an accessible machine learning application that demonstrates the integration of predictive analytics with API development for agricultural decision support.

## Developer

**Sruthy Sneha**

Data Science | Machine Learning | AI | Python | FastAPI
