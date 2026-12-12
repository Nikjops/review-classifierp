from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="Классификатор отзывов")

# Загружаем готовую модель тональности для русского языка (маленькая, ~111MB)
# При первом запуске скачивается с HuggingFace, затем кэшируется
sentiment_pipe = pipeline(
    "text-classification",
    model="sergeyzh/rubert-tiny-sentiment",
    truncation=True,
    max_length=512
)

class ReviewRequest(BaseModel):
    text: str

class ReviewResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=ReviewResponse)
def predict(review: ReviewRequest):
    result = sentiment_pipe(review.text)[0]
    return ReviewResponse(
        text=review.text,
        sentiment=result["label"],
        confidence=round(result["score"], 4)
    )