import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

def main():
    # Load the dataset. Assumes 'data.csv' is in the same directory.
    df = pd.read_csv('data.csv')

    # Input columns: 'text' and 'label'
    texts = df['text'].astype(str)
    labels = df['label']

    # Build pipeline: TF-IDF Vectorizer + Logistic Regression
    model = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', LogisticRegression(max_iter=1000, random_state=42))
    ])

    # Train the model
    model.fit(texts, labels)

    # Save the model to 'model.pkl'
    joblib.dump(model, 'model.pkl')
    print("Model trained and saved as 'model.pkl'.")

if __name__ == '__main__':
    main()
