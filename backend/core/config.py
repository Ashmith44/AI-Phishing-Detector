"""
Configuration Management Module.
Uses Pydantic to load and validate environment variables.
"""
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "AI-Driven Phishing Email Detection"
    API_V1_STR: str = "/api/v1"
    
    # Model parameters
    MODEL_PATH: str = "models/best_model.joblib"
    VECTORIZER_PATH: str = "models/tfidf_vectorizer.joblib"
    
    # ML Hyperparameters
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    
    class Config:
        case_sensitive = True
        env_file = ".env"

# Instantiate settings to be imported across the app
settings = Settings()