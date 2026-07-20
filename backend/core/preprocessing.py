import re
import string
import logging
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer

# Download required NLTK data safely
for package in ['punkt', 'stopwords', 'wordnet', 'punkt_tab']:
    try:
        nltk.download(package, quiet=True)
    except Exception:
        pass

logger = logging.getLogger(__name__)

class EmailPreprocessor:
    """
    An industry-standard text preprocessing pipeline.
    Handles HTML, URLs, punctuation, numbers, stopwords, and lemmatization.
    """
    def __init__(self, use_stemming: bool = False):
        self.use_stemming = use_stemming
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()

    def clean_text(self, text: str) -> str:
        """Applies all cleaning steps to a single email text."""
        if not isinstance(text, str):
            return ""

        # 1. Lowercasing
        text = text.lower()
        
        # 2. Remove HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)
        
        # 3. Remove URLs
        text = re.sub(r'http[s]?://\S+|www\.\S+', ' url_placeholder ', text)
        
        # 4. Remove Email Addresses
        text = re.sub(r'\S+@\S+', ' email_placeholder ', text)
        
        # 5. Remove numbers
        text = re.sub(r'\d+', ' ', text)
        
        # 6. Remove punctuation and special characters
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # 7. Tokenization
        tokens = word_tokenize(text)
        
        # 8. Remove Stopwords
        tokens = [word for word in tokens if word not in self.stop_words]
        
        # 9. Lemmatization (or Stemming)
        if self.use_stemming:
            tokens = [self.stemmer.stem(word) for word in tokens]
        else:
            tokens = [self.lemmatizer.lemmatize(word) for word in tokens]
            
        return ' '.join(tokens).strip()

    def transform(self, data: list) -> list:
        """Processes a list of emails."""
        logger.info(f"Starting preprocessing for {len(data)} emails...")
        cleaned_data = [self.clean_text(text) for text in data]
        logger.info("Preprocessing complete.")
        return cleaned_data