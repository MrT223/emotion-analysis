from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import re
import os
from fastapi.middleware.cors import CORSMiddleware
from underthesea import pos_tag, ner

app = FastAPI(title="Sentiment Analysis API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
MODEL_PATH = 'demo_model.pkl'
model = None

# --- CUSTOM ENTITY DICTIONARY (To make NER more accurate for Food) ---
FOOD_KEYWORDS = ['phở', 'bún chả', 'pizza', 'mì quảng', 'nem rán', 'lẩu', 'nướng', 'sushi', 'cơm tấm', 'bánh mì']
RESTAURANT_KEYWORDS = ['pizza hut', 'highlands', 'starbucks', 'kfc', 'lotteria', 'phúc long', 'the coffee house']

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\sàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@app.on_event("startup")
def load_sentiment_model():
    global model
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)

class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    sentiment: str
    confidence: float
    is_positive: bool
    pos_tags: list
    entities: list

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
        else:
            raise HTTPException(status_code=500, detail="Model not found.")
    
    # 1. Sentiment
    cleaned = clean_text(request.text)
    prediction = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    is_positive = bool(prediction == 1)
    
    # 2. Enhanced NER Logic
    original_text = request.text
    original_lower = original_text.lower()
    
    # Start with base NER
    base_ents = ner(original_text)
    final_entities = []
    
    # Add entities from base model (filtered for quality)
    for e in base_ents:
        if e[3] != 'O' and len(e[0]) > 1:
            final_entities.append({"word": e[0], "tag": e[3]})
            
    # Add Custom Entities (Dictionary-based fallback)
    # Check for Food
    for food in FOOD_KEYWORDS:
        if food in original_lower:
            # Check if not already in final_entities
            if not any(food in ent['word'].lower() for ent in final_entities):
                final_entities.append({"word": food.capitalize(), "tag": "B-FOOD"})
                
    # Check for Restaurants
    for res in RESTAURANT_KEYWORDS:
        if res in original_lower:
            if not any(res in ent['word'].lower() for ent in final_entities):
                final_entities.append({"word": res.title(), "tag": "B-ORG"})

    # 3. POS Tagging
    tags = pos_tag(original_text)
    formatted_tags = [{"word": t[0], "tag": t[1]} for t in tags]
    
    return {
        "sentiment": "Tích cực" if is_positive else "Tiêu cực",
        "confidence": float(probabilities[1] if is_positive else probabilities[0]),
        "is_positive": is_positive,
        "pos_tags": formatted_tags,
        "entities": final_entities
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
