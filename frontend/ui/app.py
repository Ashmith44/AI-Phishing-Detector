import streamlit as st
import requests
import os
from PIL import Image

# Configure the page settings
st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# FastAPI Backend URL
API_URL = "http://localhost:8000/api/v1/predict"

def main():
    # Sidebar Navigation
    st.sidebar.image("https://img.icons8.com/color/96/000000/cyber-security.png", width=80)
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Live Predictor", "Model Analytics"])

    if page == "Live Predictor":
        st.title("🛡️ AI-Driven Phishing Detector")
        st.markdown("Analyze suspicious emails using Natural Language Processing and Machine Learning.")
        
        # Input Methods
        input_method = st.radio("Choose Input Method:", ["Paste Text", "Upload .txt File"])
        
        email_text = ""
        if input_method == "Paste Text":
            email_text = st.text_area("Email Content", height=200, placeholder="Paste the suspicious email here...")
        else:
            uploaded_file = st.file_uploader("Upload a text file", type=["txt"])
            if uploaded_file is not None:
                email_text = uploaded_file.getvalue().decode("utf-8")
                st.info("File uploaded successfully!")
                st.text_area("File Content Preview", email_text, height=150, disabled=True)

        # Prediction Button
        if st.button("Analyze Email", type="primary"):
            if len(email_text.strip()) < 5:
                st.warning("Please enter a valid email (at least 5 characters long).")
            else:
                with st.spinner("Analyzing NLP features and querying model..."):
                    try:
                        # Send POST request to our FastAPI backend
                        response = requests.post(API_URL, json={"text": email_text})
                        
                        if response.status_code == 200:
                            data = response.json()
                            prediction = data["prediction"]
                            confidence = data["confidence"]
                            features = data["features_extracted"]
                            
                            # Display Results
                            st.markdown("---")
                            st.header("Analysis Results")
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                if prediction == "Phishing":
                                    st.error(f"🚨 **WARNING: {prediction} Detected!**")
                                else:
                                    st.success(f"✅ **SAFE: {prediction} Email**")
                                    
                                st.metric("Model Confidence", f"{confidence * 100:.2f}%")
                                st.progress(float(confidence))
                            
                            with col2:
                                st.subheader("Extracted Metadata")
                                st.write(f"📏 **Email Length:** {features['email_length']} characters")
                                st.write(f"🔗 **Suspicious Links (URLs):** {features['num_urls']}")
                                st.write(f"⚠️ **Urgency Keywords Present:** {'Yes' if features['has_urgency'] else 'No'}")
                                
                        else:
                            st.error(f"Backend API Error: {response.status_code}. Make sure FastAPI is running.")
                    except requests.exceptions.ConnectionError:
                        st.error("🚨 CRITICAL: Cannot connect to Backend API. Is your FastAPI server running on port 8000?")

    elif page == "Model Analytics":
        st.title("📊 Model Analytics & EDA")
        st.markdown("Explore the underlying data distributions and feature importance that power this model.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Class Distribution")
            if os.path.exists("screenshots/class_distribution.png"):
                img = Image.open("screenshots/class_distribution.png")
                st.image(img, use_container_width=True)
            else:
                st.info("Run the EDA script to generate this chart.")
                
        with col2:
            st.subheader("URL Density by Class")
            if os.path.exists("screenshots/url_counts.png"):
                img = Image.open("screenshots/url_counts.png")
                st.image(img, use_container_width=True)
            else:
                st.info("Run the EDA script to generate this chart.")

if __name__ == "__main__":
    main()