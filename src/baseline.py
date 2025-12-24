from transformers import pipeline
from config import MODEL_NAME, TASK
from utils import format_prediction

# Load pipeline (baseline model)
sentiment_pipeline = pipeline(
    TASK,
    model=MODEL_NAME
)

def sentiment_chatbot(text: str) -> str:
    """
    Takes user text and returns sentiment prediction.
    """
    result = sentiment_pipeline(text)[0]
    label = result["label"]
    score = result["score"]
    return format_prediction(label, score)

if __name__ == "__main__":
    examples = [
         "I absolutely love this product, it exceeded my expectations.",
    "This is the best phone I have ever used.",
    "Amazing experience from start to finish.",
    "The app works flawlessly and is very intuitive.",
    "Best purchase I’ve made this year!",

    "This is the worst service I have ever experienced.",
    "I regret buying this product, it was a waste of money.",
    "The customer support was terrible and unhelpful.",
    "Completely disappointed, nothing worked as promised.",
    "Horrible experience, I will never use this again.",

    "The movie was okay, not great but not terrible either.",
    "It works fine, but I expected more for the price.",
    "The product does its job, nothing special.",
    "Some features are good, others are very frustrating.",
    "The update fixed some bugs but introduced new ones.",

    "Yeah, this phone totally didn’t crash at all.",
    "Great, another app that freezes constantly.",
    "I waited only three hours for customer support, fantastic.",
    "Love how the battery dies in just two hours.",
    "Perfect product… if you enjoy wasting money."
    ]

    for text in examples:
        print(text)
        print(sentiment_chatbot(text))
        print("-" * 40)
