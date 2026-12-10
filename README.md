# SkinSense AI 🧴

**AI-Powered Skincare Ingredient Analysis**

SkinSense AI is an intelligent skincare ingredient analysis application that uses Computer Vision, Natural Language Processing (NLP), and semantic search techniques to extract, identify, and understand ingredients from skincare product labels.

## Key Features

- **Image-Based Ingredient Extraction:** Extracts text from skincare product images using OCR.
- **Computer Vision:** Processes uploaded product-label images for text extraction.
- **OCR Text Processing:** Cleans extracted text and identifies ingredient sections.
- **NLP-Based Text Normalization:** Standardizes ingredient names by handling spelling variations, formatting differences, and alternative names.
- **Ingredient Entity Matching:** Identifies ingredients using INCI names, common names, and aliases.
- **Semantic Search:** Uses embedding-based similarity to retrieve potential ingredient matches.
- **Ambiguity Detection:** Identifies cases where multiple ingredients could match the same input.
- **Human-in-the-Loop Verification:** Requests user confirmation for ambiguous ingredient matches instead of automatically accepting uncertain results.
- **Ingredient Knowledge Base:** Uses a structured dataset containing ingredient information and alternative names.

## AI/ML Techniques

| Technique | Purpose |
|---|---|
| Optical Character Recognition (OCR) | Extract text from product images |
| Image Processing | Handle uploaded product images |
| Natural Language Processing | Clean and normalize ingredient text |
| Text Normalization | Standardize ingredient names |
| Text Embeddings | Represent ingredient names as numerical vectors |
| Semantic Similarity | Retrieve potential matching ingredients |
| Entity Matching | Identify ingredients against the knowledge base |
| Human-in-the-Loop | Verify ambiguous predictions |

## Tech Stack

- **Language:** Python
- **Backend:** FastAPI
- **Computer Vision:** Pillow
- **OCR:** Tesseract, Pytesseract
- **NLP / Embeddings:** Sentence Transformers (embedding integration)
- **Data Processing:** NumPy
- **Knowledge Base:** JSON
- **Testing:** Python unittest

## Project Structure

```text
SkinSense/
├── backend/
│   ├── app/
│   │   ├── database/
│   │   ├── models/
│   │   ├── routes/
│   │   ├── services/
│   │   ├── config.py
│   │   └── main.py
│   ├── tests/
│   └── requirements.txt
├── data/
│   └── ingredients_kb.json
├── products/
└── README.md
```

## Setup

```bash
git clone https://github.com/Priyam-1407/SkinSense-AI.git
cd SkinSense
```

Create and activate a virtual environment:

```powershell
python -m venv backend/venv
.\backend\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r backend/requirements.txt
```

Install the Tesseract OCR executable separately and ensure it is available in the system PATH.

Run the backend:

```bash
uvicorn app.main:app --reload --app-dir backend
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application welcome endpoint |
| GET | `/health` | Health check |
| POST | `/upload` | Upload and validate a product image |

API documentation: `http://127.0.0.1:8000/docs`

## Run Tests

```bash
python -m unittest discover -s backend/tests -v
```

