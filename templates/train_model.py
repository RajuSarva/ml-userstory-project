import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# CSV file load karo
df = pd.read_csv("data.csv")

# Title + Description ko combine karo
df["text"] = df["Title"] + " " + df["Description"]
X = df["text"]
y = df["Tag"]

# Vectorize text data
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vec, y)

# Save model and vectorizer
joblib.dump(model, "tag_predictor.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Model training complete and saved as tag_predictor.pkl")
