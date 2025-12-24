# Sentiment Analysis Chatbot (Mini Project)

## Overview
This project is a baseline NLP application that predicts sentiment
(Positive / Negative) from user input text using a pretrained Transformer model.

## Model
- distilbert-base-uncased-finetuned-sst-2-english
- Hugging Face Transformers pipeline

## Dataset
- IMDB Movie Reviews
- Used for inspection and evaluation only (no fine-tuning yet)

## How to Run

1. Create virtual environment
2. Install requirements
   pip install -r requirements.txt
3. Run baseline model
   cd src
   python baseline.py

## Example Output

Input: I love this phone  
Output: Sentiment: POSITIVE | Confidence: 0.99

## Limitations
- Struggles with sarcasm
- Binary sentiment only
- Not domain-specific
- No fine-tuning yet

## Future Work
- Fine-tune model on IMDB
- Add Streamlit UI
- Extend to multi-class sentiment
