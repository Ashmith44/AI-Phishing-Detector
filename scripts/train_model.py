import os
import sys
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.core.preprocessing import EmailPreprocessor
from backend.core.feature_engineering import EmailFeatureExtractor
from backend.core.model_pipeline import PhishingModelTrainer
from utils.logger import get_logger

logger = get_logger(__name__)

def run_training():
    logger.info("--- STARTING END-TO-END TRAINING PIPELINE ---")
    
    # 1. Load Data
    df = pd.read_csv("data/raw/sample_emails.csv")
    
    # 2. Extract Metadata Features FIRST (Requires raw text to count URLs)
    feature_extractor = EmailFeatureExtractor()
    df = feature_extractor.extract_features(df, text_column='text')
    
    # 3. Clean Text for NLP
    preprocessor = EmailPreprocessor(use_stemming=False)
    df['clean_text'] = df['text'].apply(preprocessor.clean_text)
    
    # 4. Train Models
    trainer = PhishingModelTrainer()
    results_df, best_pipeline, best_name = trainer.train_and_evaluate(df)
    
    # 5. Show Results
    print("\n=== MODEL COMPARISON REPORT ===")
    print(results_df.to_string(index=False))
    print("===============================\n")
    logger.info(f"Best Model Selected: {best_name}")
    
    # 6. Save the Best Model
    trainer.save_model(best_pipeline)

if __name__ == "__main__":
    run_training()