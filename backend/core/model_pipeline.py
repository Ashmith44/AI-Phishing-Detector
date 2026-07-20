import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import logging

logger = logging.getLogger(__name__)

class PhishingModelTrainer:
    def __init__(self):
        # Define the models we want to compare
        self.models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
        }
        
        # ColumnTransformer applies TF-IDF to text, and scales the numeric features
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('text', TfidfVectorizer(max_features=5000), 'clean_text'),
                ('num', StandardScaler(), ['email_length', 'num_urls', 'has_urgency'])
            ]
        )

    def train_and_evaluate(self, df: pd.DataFrame):
        """Trains multiple models and returns a comparison report."""
        logger.info("Splitting data into train and test sets...")
        
        X = df[['clean_text', 'email_length', 'num_urls', 'has_urgency']]
        y = df['label']
        
        # 80% data for training, 20% for testing
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        results = []
        best_f1 = 0
        best_model_pipeline = None
        best_model_name = ""

        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            
            # Create an end-to-end pipeline: Preprocessing -> Model
            pipeline = Pipeline(steps=[
                ('preprocessor', self.preprocessor),
                ('classifier', model)
            ])
            
            # Train the model
            pipeline.fit(X_train, y_train)
            
            # Make predictions on the test set
            y_pred = pipeline.predict(X_test)
            
            # Evaluate
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            results.append({"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1 Score": f1})
            
            # Keep track of the best model (using F1 Score, best for imbalanced phishing data)
            if f1 > best_f1:
                best_f1 = f1
                best_model_pipeline = pipeline
                best_model_name = name

        results_df = pd.DataFrame(results)
        return results_df, best_model_pipeline, best_model_name

    def save_model(self, pipeline, path: str = "models/best_model.joblib"):
        """Saves the trained pipeline to disk for future use in our API."""
        joblib.dump(pipeline, path)
        logger.info(f"Model saved successfully at {path}")