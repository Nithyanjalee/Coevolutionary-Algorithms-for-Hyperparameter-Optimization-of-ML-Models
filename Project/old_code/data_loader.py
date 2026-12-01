"""
Data Loading and Preprocessing Module
"""
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer


nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def is_english(word):
    return len(wordnet.synsets(word)) > 0


def preprocess(df):
    cleaned = []

    for text in df["text"]:
        text = str(text).lower()
        text = re.sub(r"http\S+|www\S+", "", text)
        text = re.sub(r"[^a-zA-Z\s]", " ", text)

        tokens = text.split()
        tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
        tokens = [lemmatizer.lemmatize(w) for w in tokens]

        cleaned.append(" ".join(tokens))

    df["clean_text"] = cleaned

    vectorizer = CountVectorizer(max_features=2000)
    X = vectorizer.fit_transform(df["clean_text"])
    y = df["label"].astype(int)

    return X, y


def encode_labels(df):
    df = df.copy()
    df["label"] = df["label"].map({"ham": 0, "spam": 1}).fillna(df["label"]).astype(int)
    return df


def load_datasets():
    df1 = pd.read_csv("data/spam.csv")
    df2 = pd.read_csv("data/emails.csv")
    df3 = pd.read_csv("data/spam_ham_dataset.csv")

    df1 = df1.rename(columns={"Category": "label", "Message": "text"})
    df2 = df2.rename(columns={"spam": "label"})
    df3 = df3.rename(columns={"Category": "label", "Message": "text"})
    df3 = df3[["text", "label"]]

    df1 = encode_labels(df1)
    df2 = encode_labels(df2)
    df3 = encode_labels(df3)

    X1, y1 = preprocess(df1)
    X2, y2 = preprocess(df2)
    X3, y3 = preprocess(df3)

    datasets = {
        "spam.csv": (X1, y1),
        "emails.csv": (X2, y2),
        "spam_ham_dataset.csv": (X3, y3)
    }

    return datasets
