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

## Deploy on Streamlit Community Cloud

Create the app with `app.py` as the entry point and select Python 3.12. Add
`GROQ_API_KEY` in the app's Streamlit Cloud **Settings > Secrets**; do not
commit a `.env` file or credentials. `GROQ_MODEL` is optional.

The FAISS index is ignored by Git. When it is not present, the app builds it
in memory from the committed `data/embeddings.npy` and `data/documents.json`.
No local index file or embedding-model download is needed to initialize the
index.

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

## Known limitations

The test question “Which academic programs can students study?” fails: its top three matches are source IDs 6, 30, and 61 (Courses, Scholarships, and Campus), scoring 0.3679, 0.3376, and 0.3198, and none contains the programs list; the chatbot safely returns the exact fallback instead of inventing an answer. The retriever also confirms that “What courses are offered?” matches source IDs 3, 6, and 4 (master’s programs, electives, and class times; scores 0.4258, 0.3939, and 0.3690) but not the undergraduate-branches records (source IDs 1 and 5), so its answer can be incomplete. This likely happens because dataset questions are specific and each document is embedded as category + question + answer, allowing short generic queries to match weakly. The threshold remains 0.30: missing-fact queries for hostel fee, examination fee, bus fee, and international-student admission retrieved related records scoring 0.4032, 0.4534, 0.3374, and 0.3402 respectively. The first two scores exceed the failing paraphrase’s top score; the latter two are comparable but lower. Lowering the threshold would not fix ranking and could weaken protection; the strict grounding prompt returns the exact fallback for these cases.

- Embed question text only or use multi-vector retrieval.
- Add query expansion.
- Add more paraphrased questions to the dataset.
