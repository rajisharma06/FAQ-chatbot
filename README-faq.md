# FAQ Chatbot (NLP-based, Console)

A simple **NLP-based FAQ chatbot** implemented in Python for console use.  
It uses TF-IDF + cosine similarity to match user queries to FAQ entries.

## Features
- Loads FAQs from `faq.csv`.
- Uses `scikit-learn`'s `TfidfVectorizer` and cosine similarity for retrieval.
- Console interactive loop with confidence score and fallback response.
- Easy to extend: update `faq.csv` with more Q&A pairs.

## Files
- `main.py` — main console chatbot program.
- `faq.csv` — sample FAQ dataset (question,answer).
- `requirements.txt` — Python dependencies.
- `README.md` — this file.

## Usage
1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the chatbot:
```bash
python main.py
```

Type your question and press Enter. Type `exit` or `quit` to end.

## Notes
- The similarity threshold is adjustable in `main.py` (default: 0.35).
- Replace or expand `faq.csv` with your own dataset for production use.

Enjoy! 🚀
