import os
import sys
import joblib
import pandas as pd
from lime.lime_text import LimeTextExplainer

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.core.feature_engineering import EmailFeatureExtractor
from backend.core.preprocessing import EmailPreprocessor
from utils.logger import get_logger

logger = get_logger(__name__)

def run_lime_explainer():
    logger.info("Loading model and processors...")
    model = joblib.load("models/best_model.joblib")
    preprocessor = EmailPreprocessor(use_stemming=False)
    feature_extractor = EmailFeatureExtractor()

    # A custom wrapper function so LIME can talk to our complex DataFrame pipeline
    def predict_proba_wrapper(text_list):
        df = pd.DataFrame({"text": text_list})
        df = feature_extractor.extract_features(df, text_column='text')
        df['clean_text'] = df['text'].apply(preprocessor.clean_text)
        
        # Reorder columns to match training exactly
        features = df[['clean_text', 'email_length', 'num_urls', 'has_urgency']]
        return model.predict_proba(features)

    # Initialize LIME
    explainer = LimeTextExplainer(class_names=['Legitimate', 'Phishing'])

    # Sample suspicious email to explain
    sample_email = "URGENT ALERT: Your bank account has been compromised. Please click http://secure-login.com to verify your details immediately."
    
    logger.info("Generating explanation (this may take a few seconds)...")
    explanation = explainer.explain_instance(
        sample_email, 
        predict_proba_wrapper, 
        num_features=6
    )

    # Save to a beautiful interactive HTML file
    output_path = "screenshots/lime_explanation.html"
    explanation.save_to_file(output_path)
    logger.info(f"BOOM! Explanation saved to {output_path}")

if __name__ == "__main__":
    run_lime_explainer()