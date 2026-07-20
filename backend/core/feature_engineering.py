import re
import pandas as pd
from typing import List

class EmailFeatureExtractor:
    """
    Extracts mathematical features from raw email text.
    These metadata features often catch phishing attempts that TF-IDF misses.
    """
    def __init__(self):
        # Industry-standard phishing keywords
        self.urgency_words = ['urgent', 'immediate', 'action required', 'alert', 'winner', 'won', 'prize', 'compromised']
        self.financial_words = ['invoice', 'payment', 'bank', 'credit card', 'billing', 'transaction', 'dollars', '$']

    def count_urls(self, text: str) -> int:
        """Counts the number of HTTP/HTTPS links or WWW domains."""
        if not isinstance(text, str): return 0
        urls = re.findall(r'http[s]?://\S+|www\.\S+', text)
        return len(urls)

    def has_urgency(self, text: str) -> int:
        """Binary feature: 1 if urgency words are present, 0 otherwise."""
        if not isinstance(text, str): return 0
        text_lower = text.lower()
        return 1 if any(word in text_lower for word in self.urgency_words) else 0

    def extract_features(self, df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
        """
        Applies all feature extraction methods to a DataFrame.
        
        Args:
            df: The pandas DataFrame containing the emails.
            text_column: The name of the column with the raw text.
            
        Returns:
            DataFrame with new feature columns added.
        """
        # Create a copy so we don't mutate the original dataframe unexpectedly (Best Practice)
        features_df = df.copy()
        
        # 1. Structural Features
        features_df['email_length'] = features_df[text_column].apply(lambda x: len(str(x)))
        features_df['num_urls'] = features_df[text_column].apply(self.count_urls)
        features_df['num_special_chars'] = features_df[text_column].apply(lambda x: len(re.findall(r'[^a-zA-Z0-9\s]', str(x))))
        
        # 2. Keyword Features
        features_df['has_urgency'] = features_df[text_column].apply(self.has_urgency)
        
        return features_df