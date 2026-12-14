from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pymongo import MongoClient
from datetime import datetime
import csv
import joblib
import os

app = FastAPI()
templates = Jinja2Templates(directory="templates")

MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017/")
client = MongoClient(MONGO_URL)
db = client["user_story_db"]
collection = db["user_stories"]

# ✅ Load ML model and vectorizer separately
model = joblib.load("tag_predictor.pkl") if os.path.exists("tag_predictor.pkl") else None
vectorizer = joblib.load("vectorizer.pkl") if os.path.exists("vectorizer.pkl") else None

@app.get("/", response_class=HTMLResponse)
async def form_page(request: Request):
    return templates.TemplateResponse("form.html", {"request": request})

@app.post("/submit/")
async def submit_form(
    request: Request,
    title: str = Form(...),
    description: str = Form(...),
    tags: str = Form(None)
):
    print("✅ Form submitted:", title, description, tags)
    story = {
        "title": title,
        "description": description,
        "tags": tags.split(",") if tags else [],
        "created_at": datetime.utcnow()
    }
    collection.insert_one(story)
    return RedirectResponse("/", status_code=303)

@app.get("/export/")
async def export_csv():
    cursor = collection.find({})
    with open("user_stories.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Title", "Description", "Tags", "Created At"])
        for doc in cursor:
            writer.writerow([
                doc.get("title", ""),
                doc.get("description", ""),
                ",".join(doc.get("tags", [])),
                doc.get("created_at", "")
            ])
    return {"message": "Exported to user_stories.csv"}

# --------------------------
# ML Prediction Part
# --------------------------

@app.get("/predict-form", response_class=HTMLResponse)
async def predict_form(request: Request):
    return templates.TemplateResponse("predict_form.html", {"request": request})

@app.post("/predict/")
async def predict(title: str = Form(...), description: str = Form(...)):
    if model is None or vectorizer is None:
        return {"error": "Model or vectorizer not found!"}
    text = f"{title} {description}"
    X = vectorizer.transform([text])
    predicted_tag = model.predict(X)[0]
    return {"predicted_tag": predicted_tag}
