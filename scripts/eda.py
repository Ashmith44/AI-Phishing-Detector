import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Allow python to find our backend folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.core.feature_engineering import EmailFeatureExtractor
from utils.logger import get_logger

logger = get_logger(__name__)

def run_eda():
    logger.info("Starting Exploratory Data Analysis (EDA)...")
    
    # Load raw data (We need raw data, not cleaned, to count real URLs and symbols)
    df = pd.read_csv("data/raw/sample_emails.csv")
    
    # Extract metadata features
    extractor = EmailFeatureExtractor()
    df = extractor.extract_features(df, text_column='text')
    
    # --- PLOT 1: Class Distribution ---
    plt.figure(figsize=(6, 4))
    # Map 0 and 1 to readable labels for the chart
    plot_data = df.copy()
    plot_data['label'] = plot_data['label'].map({0: 'Legitimate', 1: 'Phishing'})
    
    sns.countplot(data=plot_data, x='label', palette='viridis')
    plt.title('Email Class Distribution')
    plt.ylabel('Count')
    plt.savefig('screenshots/class_distribution.png', bbox_inches='tight')
    logger.info("Saved class_distribution.png in screenshots folder.")
    
    # --- PLOT 2: URL Count by Class ---
    plt.figure(figsize=(6, 4))
    sns.barplot(data=plot_data, x='label', y='num_urls', palette='magma')
    plt.title('Average Number of URLs per Email Type')
    plt.ylabel('Average URLs')
    plt.savefig('screenshots/url_counts.png', bbox_inches='tight')
    logger.info("Saved url_counts.png in screenshots folder.")

    logger.info("EDA completed successfully! Check the 'screenshots' folder.")
    
    # Display our new dataset with the engineered features
    print("\n--- DATA WITH ENGINEERED FEATURES ---")
    print(df[['label', 'email_length', 'num_urls', 'has_urgency']].head())

if __name__ == "__main__":
    run_eda()