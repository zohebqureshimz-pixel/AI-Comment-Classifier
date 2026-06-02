import numpy as np
import faiss
import ollama
import logging

from data import b
from utils import clean_text
from vector_db import index
from model_loader import embedding_model

SYSTEM_PROMPT = """
You are a strict comments classifier

classify the comment into only ONE category:
abusive
spam
normal

Rules:
reply in one word
NO explanation
NO punctuation
"""

def llm_decision(text):

    try:
        response = ollama.chat(
            model="llama3",
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": text
                }
            ]
        )

        output = response["message"]["content"].lower()

        if "abusive" in output:
            return "abusive"

        elif "spam" in output:
            return "spam"

        return "normal"

    except Exception as e:
        print("LLM Error:", e)
        return "normal"


def check_comment(comment):

    clean_comment = clean_text(comment)

    embedding = embedding_model.encode(clean_comment)

    embedding = np.array([embedding]).astype("float32")

    faiss.normalize_L2(embedding)

    scores, indices = index.search(embedding, k=1)

    best_score = scores[0][0]

    best_index = indices[0][0]

    if best_score > 0.75:

        final_label = b[best_index]["label"]

    else:

        final_label = llm_decision(clean_comment)

    logging.info(f"Comment: {comment}")
    logging.info(f"Label: {final_label}")

    return {
        "input_comment": comment,
        "similarity_score": float(best_score),
        "final_label": final_label
    }