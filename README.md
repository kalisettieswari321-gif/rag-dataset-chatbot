# RAG Dataset Chatbot

Greenfield Institute of Technology (GIT) FAQ chatbot. A question is embedded, matched against the FAQ dataset with FAISS, and answered by Groq only from the records that pass the similarity threshold.

All college details are fictional and were created for demonstration. They are not official information about a real institution.

## Features

- Answers are limited to the local FAQ dataset.
- Questions below the similarity threshold return a fixed fallback sentence and do not call the language model.
- The Streamlit page shows the retrieved records, their scores, and whether each record was used.
- Automated checks cover factual questions, paraphrases, and questions that are outside the dataset.

## Tech stack

- Python 3.10, 3.11, or 3.12. This environment was created with Python 3.12.
- pandas, sentence-transformers, FAISS, Groq, Streamlit, python-dotenv, and NumPy.

## Project structure

```text
rag-dataset-chatbot/
├── data/
│   ├── college_faq.csv
│   ├── documents.json
│   ├── embeddings.npy
│   └── embedding_metadata.json
├── faiss_index/
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   └── chatbot.py
├── app.py
├── run_tests.py
├── requirements.txt
├── test_report.md
├── .env.example
└── .gitignore
```

## Installation

Create and activate the virtual environment from the project folder.

PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Command Prompt:

```bat
venv\Scripts\activate.bat
```

Install the packages inside the virtual environment. Do not install them globally.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Environment variables

Copy `.env.example` to `.env`.

- `GROQ_API_KEY` is required.
- `GROQ_MODEL` is optional. When it is omitted, the app uses the model named in `src/config.py`.

`.env` is listed in `.gitignore` and must not be committed.

## Build the dataset index

Run these commands in order with the project virtual environment. The first command prepares documents, the second creates embeddings, and the third builds the FAISS index.

```powershell
.\venv\Scripts\python.exe -m src.preprocessing
.\venv\Scripts\python.exe -m src.embeddings
.\venv\Scripts\python.exe -m src.vector_store
```

## Run the app

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

## Run the tests

```powershell
.\venv\Scripts\python.exe run_tests.py
```

The script writes `test_report.md`. Factual and paraphrased questions pass when the answer is not the fallback sentence and the top record has an expected category. Out-of-dataset questions pass only when the answer is exactly: `I could not find this information in the provided dataset.`

## Sample questions

These should be answered from the dataset:

- What courses are offered?
- How do I get admitted to the college?
- Does the college provide hostel facilities?
- Does the institution help students find jobs?

These are outside the dataset and should return the fallback sentence:

- What is the hostel fee?
- What is the weather today?
- Who won the cricket match yesterday?

## How it works

1. The user question is turned into a normalized embedding.
2. FAISS returns the top-k FAQ records by cosine similarity.
3. Records below the similarity threshold are ignored.
4. If no record passes, the chatbot returns the fallback sentence and does not call Groq.
5. If one or more records pass, Groq writes a short answer using only those records.
