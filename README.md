# User Story Tag Predictor

A small FastAPI web app for collecting software user stories and predicting a tag for each one (for example `bug`, `feature`, `performance` or `enhancement`) with a scikit-learn text classifier.

## What it does

- **Collect stories:** a web form saves a title, description and tags to MongoDB.
- **Export:** `/export/` writes every saved story to `user_stories.csv`.
- **Predict a tag:** a second form sends a title and description to the trained model and returns the predicted tag.

## How it works

`train_model.py` reads `data.csv` (columns `Title`, `Description`, `Tag`), joins title and description, turns the text into word counts with `CountVectorizer` and trains a Multinomial Naive Bayes model. The model and vectorizer are saved as `tag_predictor.pkl` and `vectorizer.pkl`, which `main.py` loads at startup.

## Tech stack

Python, FastAPI, Jinja2 templates, MongoDB (pymongo), scikit-learn, pandas, joblib.

## Run it locally

```bash
python -m venv env
source env/bin/activate        # Windows: env\Scripts\activate
pip install -r requirements.txt

# Optional: retrain the model from data.csv
python train_model.py

# MongoDB must be running. Defaults to mongodb://localhost:27017/
export MONGO_URL="mongodb://localhost:27017/"   # Windows: set MONGO_URL=...
uvicorn main:app --reload
```

Then open:

- http://127.0.0.1:8000/ to add a user story
- http://127.0.0.1:8000/predict-form to predict a tag
- http://127.0.0.1:8000/export/ to export stories to CSV

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/` | Form to add a user story |
| POST | `/submit/` | Save a story to MongoDB |
| GET | `/export/` | Export all stories to `user_stories.csv` |
| GET | `/predict-form` | Form to predict a tag |
| POST | `/predict/` | Return the predicted tag as JSON |

## Limitations and next steps

- The training set in `data.csv` is tiny, so predictions are a demo, not production quality.
- Next steps: a larger labelled dataset, an evaluation split with accuracy and F1, and TF-IDF or transformer embeddings.
