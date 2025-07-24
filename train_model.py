import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

# Load data
df = pd.read_csv("data.csv")

# Combine title and description
df["text"] = df["Title"] + " " + df["Description"]

# Vectorize text
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["Tag"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Save model and vectorizer
joblib.dump(model, "tag_predictor.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Model trained and saved successfully.")
