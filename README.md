# 🛡️ AI-Driven Phishing Email Detection 

An enterprise-grade Machine Learning pipeline and full-stack application designed to classify emails as Phishing or Legitimate using Natural Language Processing (NLP) and Ensemble Trees.

## 🚀 Project Architecture

This project adopts a decoupled microservices architecture:
1. **Data Pipeline:** Object-Oriented text preprocessing (NLTK) and feature engineering.
2. **Machine Learning:** `ColumnTransformer` pipelines combining TF-IDF vectorization with structural metadata.
3. **Backend API:** High-performance REST API built with FastAPI and Pydantic.
4. **Frontend UI:** Interactive Streamlit dashboard with dark-mode cybersecurity aesthetics.
5. **Explainable AI (XAI):** LIME integration for model transparency.

## ⚙️ Tech Stack
* **Language:** Python 3.x
* **Machine Learning:** Scikit-Learn, XGBoost, LIME (Explainable AI)
* **NLP:** NLTK (Lemmatization, Tokenization, Stopwords)
* **Backend:** FastAPI, Uvicorn, Pydantic
* **Frontend & EDA:** Streamlit, Pandas, Matplotlib, Seaborn

## 🧠 Feature Engineering
Standard TF-IDF struggles with hidden phishing tactics. This engine extracts custom mathematical features before vectorization:
* `num_urls`: Detects hyperlink density.
* `has_urgency`: Binary flag for social engineering keywords (e.g., "urgent", "immediate").
* `email_length`: Captures structural anomalies.

## 🛠️ Installation & Execution

### 1. Setup the Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python scripts/train_model.py
```

### 3. Start the FastAPI Backend
```bash
python backend/api/main.py
```
*(API Docs available at http://localhost:8000/docs)*

### 4. Start the Streamlit UI
Open a **new** terminal, activate the environment, and run:
```bash
streamlit run frontend/ui/app.py
```
*(UI available at http://localhost:8501)*

## 📊 Explainable AI (LIME)
Run `python scripts/explain_model.py` to generate an interactive HTML report demonstrating the exact keyword weights and probabilities driving the model's predictions. The output will be saved in the `screenshots` folder.

---
*Developed as a demonstration of production-ready software engineering, SOLID principles, and applied Data Science.*