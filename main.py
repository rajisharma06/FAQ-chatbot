"""
FAQ Chatbot — NLP-based console application.
"""
import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import string
import re

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

class FAQChatbot:
    def __init__(self, faq_path="faq.csv", threshold=0.35):
        self.faq_path = faq_path
        self.threshold = threshold
        self.df = None
        self.vectorizer = None
        self.faq_vectors = None
        self._load_faqs()
        self._build_vectorizer()

    def _load_faqs(self):
        if not os.path.exists(self.faq_path):
            raise FileNotFoundError(f"FAQ file not found: {self.faq_path}")
        self.df = pd.read_csv(self.faq_path)
        if "question" not in self.df.columns or "answer" not in self.df.columns:
            raise ValueError("faq.csv must have 'question' and 'answer' columns")

    def _preprocess(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r"[\r\n]+", " ", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _build_vectorizer(self):
        corpus = [self._preprocess(q) for q in self.df["question"].astype(str).tolist()]
        self.vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words="english")
        self.faq_vectors = self.vectorizer.fit_transform(corpus)

    def answer(self, user_query, top_k=1):
        q = self._preprocess(user_query)
        if q == "":
            return ("", 0.0)
        q_vec = self.vectorizer.transform([q])
        sims = cosine_similarity(q_vec, self.faq_vectors)[0]
        best_idx = np.argmax(sims)
        best_score = float(sims[best_idx])
        if best_score < self.threshold:
            return ("", best_score)
        return (self.df.iloc[best_idx]["answer"], best_score)

def main():
    print("FAQ Chatbot (type 'exit' or 'quit' to stop)\n")
    bot = FAQChatbot(faq_path="faq.csv", threshold=0.35)

    while True:
        try:
            user = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\\nGoodbye!")
            break
        if user.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if user == "":
            print("Bot: Please type a question (or 'exit' to stop).")
            continue
        answer, score = bot.answer(user)
        if answer:
            print(f"Bot (score={score:.2f}): {answer}")
        else:
            print(f"Bot (score={score:.2f}): Sorry, I don't know the answer to that. Try rephrasing or check our FAQ page.")

if __name__ == "__main__":
    main()
