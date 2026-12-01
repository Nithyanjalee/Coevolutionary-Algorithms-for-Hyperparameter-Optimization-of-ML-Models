"""
Data Preprocessing Pipeline for Spam Classification
Implements the preprocessing steps from the research paper
"""
import pandas as pd
import re
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


class SpamPreprocessor:
    """Text preprocessing pipeline following the research methodology"""
    
    def __init__(self, max_features=2000):
        """
        Initialize preprocessor
        
        Args:
            max_features: Maximum number of TF-IDF features (default: 2000)
        """
        self.max_features = max_features
        self.nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
        self.vectorizer = None
        
    def clean_text(self, text):
        """
        Clean and normalize text
        
        Steps:
        1. Convert to lowercase
        2. Remove URLs, HTML tags
        3. Remove punctuation
        4. Remove extra whitespace
        """
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove punctuation and special characters
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def lemmatize_text(self, text):
        """
        Lemmatize text using spaCy
        
        Steps:
        1. Tokenization
        2. Remove stop words
        3. Lemmatization
        4. Filter alphabetic tokens only
        """
        doc = self.nlp(text)
        
        # Lemmatize, remove stop words, keep only alphabetic tokens
        tokens = [
            token.lemma_ for token in doc 
            if not token.is_stop and token.is_alpha and len(token.text) > 2
        ]
        
        return ' '.join(tokens)
    
    def preprocess_text(self, text):
        """Complete preprocessing pipeline"""
        cleaned = self.clean_text(text)
        lemmatized = self.lemmatize_text(cleaned)
        return lemmatized
    
    def fit_vectorizer(self, texts):
        """Fit TF-IDF vectorizer on texts"""
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            token_pattern=r'[a-zA-Z]{3,}'  # Only words with 3+ letters
        )
        self.vectorizer.fit(texts)
        
    def transform_texts(self, texts):
        """Transform texts to TF-IDF vectors"""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit_vectorizer first.")
        return self.vectorizer.transform(texts)


def load_and_preprocess_dataset(file_path, text_col, label_col):
    """
    Load and preprocess a dataset
    
    Args:
        file_path: Path to CSV file
        text_col: Name of text column
        label_col: Name of label column
        
    Returns:
        X_train, X_test, y_train, y_test: Processed and split data
        preprocessor: Fitted preprocessor object
    """
    print(f"\n{'='*60}")
    print(f"Loading dataset: {file_path}")
    print(f"{'='*60}")
    
    # Load dataset
    df = pd.read_csv(file_path, encoding='latin-1')
    
    # Handle different dataset formats
    if 'Unnamed' in df.columns[0]:
        df = df.iloc[:, 1:]  # Remove unnamed index column
    
    # Get text and label columns
    df = df[[text_col, label_col]].copy()
    df.columns = ['text', 'label']
    
    # Remove duplicates and missing values
    print(f"Original samples: {len(df)}")
    df = df.drop_duplicates().dropna()
    print(f"After removing duplicates and NaN: {len(df)}")
    
    # Convert labels to binary (0=ham, 1=spam)
    if df['label'].dtype == 'object':
        df['label'] = df['label'].apply(lambda x: 1 if str(x).lower() in ['spam', '1'] else 0)
    
    print(f"Label distribution: Spam={df['label'].sum()}, Ham={len(df)-df['label'].sum()}")
    
    # Initialize preprocessor
    preprocessor = SpamPreprocessor(max_features=2000)
    
    # Preprocess texts
    print("Preprocessing texts (cleaning + lemmatization)...")
    df['processed_text'] = df['text'].apply(preprocessor.preprocess_text)
    
    # Remove empty texts
    df = df[df['processed_text'].str.len() > 0]
    print(f"After removing empty texts: {len(df)}")
    
    # Split data
    X = df['processed_text'].values
    y = df['label'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Fit and transform TF-IDF
    print("Fitting TF-IDF vectorizer...")
    preprocessor.fit_vectorizer(X_train)
    
    X_train_tfidf = preprocessor.transform_texts(X_train)
    X_test_tfidf = preprocessor.transform_texts(X_test)
    
    print(f"Feature dimensions: {X_train_tfidf.shape[1]}")
    
    return X_train_tfidf, X_test_tfidf, y_train, y_test, preprocessor
