import os
import sys
import pandas as pd

# Add the root directory to the system path so Python can find our backend folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.core.preprocessing import EmailPreprocessor
from utils.logger import get_logger

logger = get_logger(__name__)

def run_data_pipeline():
    raw_data_path = "data/raw/sample_emails.csv"
    processed_data_path = "data/processed/cleaned_emails.csv"

    logger.info(f"Loading data from {raw_data_path}")
    df = pd.read_csv(raw_data_path)

    # 1. Handle Missing Values & Duplicates
    initial_len = len(df)
    df.dropna(subset=['text'], inplace=True)
    df.drop_duplicates(inplace=True)
    logger.info(f"Removed {initial_len - len(df)} duplicate/missing rows.")

    # 2. Initialize Preprocessor
    # We use Lemmatization by default (use_stemming=False) as it's better for NLP
    preprocessor = EmailPreprocessor(use_stemming=False)

    # 3. Apply Cleaning
    logger.info("Applying text cleaning...")
    df['clean_text'] = df['text'].apply(preprocessor.clean_text)

    # 4. Save Processed Data
    df.to_csv(processed_data_path, index=False)
    logger.info(f"Processed data saved to {processed_data_path}")
    
    # Display the result to the console
    print("\n--- BEFORE VS AFTER ---")
    for i in range(2): # Just show the first 2 emails
        print(f"RAW: {df['text'].iloc[i]}")
        print(f"CLEAN: {df['clean_text'].iloc[i]}\n")

if __name__ == "__main__":
    run_data_pipeline()