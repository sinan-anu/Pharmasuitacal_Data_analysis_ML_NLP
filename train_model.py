import pandas as pd
import numpy as np
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Set up NLTK
nltk.download('stopwords')
nltk.download('wordnet')

def prep_data():
    df = pd.read_csv('pharma_1.csv')
    
    # Preprocess Dosage
    def extract_dosage(text):
        if pd.isna(text): return 0
        match = re.search(r'(\d+)', str(text))
        return int(match.group(1)) if match else 0
    df['Dosage_Numeric'] = df['Dosage Strength'].apply(extract_dosage)
    
    # NLP Preprocessing
    df['Description'] = df['Description'].fillna('')
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    def preprocess_text(text):
        text = re.sub(r'[^a-zA-Z\s]', '', text).lower()
        words = text.split()
        return ' '.join([lemmatizer.lemmatize(w) for w in words if w not in stop_words])
    
    df['Clean_Description'] = df['Description'].apply(preprocess_text)
    
    # Encoding
    cat_cols = ['Drug Class', 'Indication', 'Prescription Status', 'Manufacturer', 'Dosage Form']
    cat_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        cat_encoders[col] = le
        
    target_le = LabelEncoder()
    df['Market Status'] = target_le.fit_transform(df['Market Status'])
    
    # TF-IDF
    tfidf = TfidfVectorizer(max_features=500)
    tfidf_matrix = tfidf.fit_transform(df['Clean_Description']).toarray()
    
    # Features
    X_num = df[['Drug Class', 'Indication', 'Prescription Status', 'Manufacturer', 'Approval Year', 'Price (USD)', 'Dosage Form', 'Dosage_Numeric']].values
    X = np.hstack((X_num, tfidf_matrix))
    y = df['Market Status'].values
    
    # Train
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model.fit(X, y)
    
    # Save
    joblib.dump(model, 'best_pharma_model.pkl')
    joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
    joblib.dump(target_le, 'label_encoder.pkl')
    joblib.dump(cat_encoders, 'cat_encoders.pkl')
    print("Model and artifacts saved successfully!")

if __name__ == "__main__":
    prep_data()
