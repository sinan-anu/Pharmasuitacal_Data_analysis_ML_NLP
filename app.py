import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os

# Set page config for a premium look
st.set_page_config(
    page_title="PharmaPredict AI",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stButton>button {
        background: linear-gradient(45deg, #4facfe 0%, #00f2fe 100%);
        color: white;
        border: none;
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 4px 15px rgba(0, 242, 254, 0.4);
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        margin-top: 2rem;
    }
    .active-status {
        background: rgba(0, 255, 127, 0.1);
        border: 2px solid #00ff7f;
        color: #00ff7f;
    }
    .discontinued-status {
        background: rgba(255, 69, 0, 0.1);
        border: 2px solid #ff4500;
        color: #ff4500;
    }
</style>
""", unsafe_allow_html=True)

# Helper function for text preprocessing
@st.cache_resource
def get_nltk_data():
    nltk.download('stopwords')
    nltk.download('wordnet')
    return set(stopwords.words('english')), WordNetLemmatizer()

stop_words, lemmatizer = get_nltk_data()

def preprocess_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text).lower()
    words = text.split()
    return ' '.join([lemmatizer.lemmatize(w) for w in words if w not in stop_words])

# Load Artifacts
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('best_pharma_model.pkl')
        tfidf = joblib.load('tfidf_vectorizer.pkl')
        target_le = joblib.load('label_encoder.pkl')
        cat_encoders = joblib.load('cat_encoders.pkl')
        return model, tfidf, target_le, cat_encoders
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None, None, None

model, tfidf, target_le, cat_encoders = load_artifacts()

# Sidebar - Brand & Info
with st.sidebar:
    st.title("💊 PharmaPredict AI")
    st.markdown("---")
    st.info("Predict the market status of pharmaceutical products using advanced ML and NLP.")
    st.write("Built with XGBoost & TF-IDF")

# Main Page
st.title("Drug Market Status Prediction")
st.write("Enter the drug details below to predict if it is **Active** or **Discontinued**.")

# Loading options for dropdowns
@st.cache_data
def load_options():
    df = pd.read_csv('pharma_1.csv')
    return {
        'Drug Class': sorted(df['Drug Class'].dropna().unique().tolist()),
        'Indication': sorted(df['Indication'].dropna().unique().tolist()),
        'Prescription Status': sorted(df['Prescription Status'].dropna().unique().tolist()),
        'Manufacturer': sorted(df['Manufacturer'].dropna().unique().tolist()),
        'Dosage Form': sorted(df['Dosage Form'].dropna().unique().tolist())
    }

options = load_options()

# Input Form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        drug_class = st.selectbox("Drug Class", options['Drug Class'])
        indication = st.selectbox("Indication", options['Indication'])
        presc_status = st.selectbox("Prescription Status", options['Prescription Status'])
        manufacturer = st.selectbox("Manufacturer", options['Manufacturer'])
        
    with col2:
        dosage_form = st.selectbox("Dosage Form", options['Dosage Form'])
        approval_year = st.number_input("Approval Year", min_value=1900, max_value=2025, value=2015)
        price = st.number_input("Price (USD)", min_value=0.0, value=100.0)
        dosage_strength = st.text_input("Dosage Strength (e.g., 500 mg)", value="500 mg")
    
    description = st.text_area("Drug Description", placeholder="Enter the detailed description of the drug...")
    
    submit = st.form_submit_button("Run Prediction")

if submit:
    if model is None:
        st.error("Model not found. Please run the training notebook first.")
    else:
        # Preprocess numerical dosage
        dosage_match = re.search(r'(\d+)', dosage_strength)
        dosage_numeric = int(dosage_match.group(1)) if dosage_match else 0
        
        # Categorical Encoding
        try:
            encoded_class = cat_encoders['Drug Class'].transform([drug_class])[0]
            encoded_indication = cat_encoders['Indication'].transform([indication])[0]
            encoded_presc = cat_encoders['Prescription Status'].transform([presc_status])[0]
            encoded_manufacturer = cat_encoders['Manufacturer'].transform([manufacturer])[0]
            encoded_form = cat_encoders['Dosage Form'].transform([dosage_form])[0]
        except Exception as e:
            st.error(f"Encoding Error: {e}")
            st.stop()
            
        # NLP Preprocessing
        clean_desc = preprocess_text(description)
        tfidf_features = tfidf.transform([clean_desc]).toarray()
        
        # Combine Features
        num_features = np.array([[encoded_class, encoded_indication, encoded_presc, encoded_manufacturer, 
                                 approval_year, price, encoded_form, dosage_numeric]])
        X_input = np.hstack((num_features, tfidf_features))
        
        # Predict
        prediction_idx = model.predict(X_input)[0]
        prediction_label = target_le.inverse_transform([prediction_idx])[0]
        
        # Display Result
        st.markdown("---")
        if prediction_label == 'Active':
            st.markdown(f'<div class="prediction-box active-status">Prediction: {prediction_label} ✅</div>', unsafe_allow_html=True)
            st.balloons()
        else:
            st.markdown(f'<div class="prediction-box discontinued-status">Prediction: {prediction_label} ❌</div>', unsafe_allow_html=True)
