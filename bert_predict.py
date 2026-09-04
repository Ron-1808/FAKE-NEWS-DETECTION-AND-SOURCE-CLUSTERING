from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# CHANGE THIS PATH if your folder is somewhere else
model_path = r"C:\Users\BIT\OneDrive\Desktop\fake news detection and source culstring\saved_model"

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

model.eval()

def predict_news(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    prediction = torch.argmax(logits, dim=1).item()

    if prediction == 1:
        return "REAL"
    else:
        return "FAKE"