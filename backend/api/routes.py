from fastapi import APIRouter, HTTPException
import joblib
import pandas as pd
import os

from backend.api.schemas import EmailRequest, PredictionResponse
from backend.core.preprocessing import EmailPreprocessor
from backend.core.feature_engineering import EmailFeatureExtractor
from backend.core.config import settings
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

# Global variables to hold our model and tools in memory
model = None
preprocessor = None
feature_extractor = None

@router.on_event("startup")
async def load_model():
    """Loads the model and processing classes into memory when the server starts."""
    global model, preprocessor, feature_extractor
    
    try:
        logger.info("Loading ML Model into memory...")
        model_path = os.path.abspath(settings.MODEL_PATH)
        
        if not os.path.exists(model_path):
            logger.error(f"Model file not found at {model_path}. Did you run the training script?")
            return
            
        model = joblib.load(model_path)
        preprocessor = EmailPreprocessor(use_stemming=False)
        feature_extractor = EmailFeatureExtractor()
        logger.info("Model and processors loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")

@router.post("/predict", response_model=PredictionResponse)
async def predict_phishing(request: EmailRequest):
    """Main endpoint to classify an email as Phishing or Legitimate."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model is currently unavailable.")
        
    try:
        # 1. Convert input string into a single-row DataFrame
        df = pd.DataFrame([{"text": request.text}])
        
        # 2. Extract Features
        df = feature_extractor.extract_features(df, text_column='text')
        
        # 3. Clean Text
        df['clean_text'] = df['text'].apply(preprocessor.clean_text)
        
        # 4. Make Prediction
        prediction_array = model.predict(df)
        probabilities = model.predict_proba(df)[0]
        
        # Formatting results
        is_phishing = bool(prediction_array[0] == 1)
        predicted_label = "Phishing" if is_phishing else "Legitimate"
        
        # If phishing, confidence is probability of class 1. If legit, probability of class 0.
        confidence = float(max(probabilities))
        
        return PredictionResponse(
            prediction=predicted_label,
            confidence=round(confidence, 4),
            features_extracted={
                "email_length": int(df['email_length'].iloc[0]),
                "num_urls": int(df['num_urls'].iloc[0]),
                "has_urgency": bool(df['has_urgency'].iloc[0])
            }
        )
        
    except Exception as e:
        logger.error(f"Prediction Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")

@router.get("/health")
async def health_check():
    """Simple endpoint for load balancers to check if API is alive."""
    status = "healthy" if model is not None else "degraded - model missing"
    return {"status": status, "model_loaded": model is not None}