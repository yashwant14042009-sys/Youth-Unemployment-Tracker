# Access the full project

Open the **project root folder** in your editor or file browser:

```text
C:\Users\YASHWANT S\Desktop\AAA
```

This folder is a guide to the project root; the application files remain in the root and their data and models are organized in subfolders.

## Run the complete application locally

Open PowerShell in the project root, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python main.py
```

Open `http://127.0.0.1:8001/` (or run `start_ycp.bat` from the project root). If port 8001 is already being used, run `$env:YCP_PORT = "8002"` before `python main.py`. The browser frontend and API run together. Open `/docs` for API documentation and `/api/health` for backend and model status. Do not open the HTML file directly.

## Where project files live

| Folder or file | What it contains |
| --- | --- |
| `Youth Career Platform — Alvance.html` | Browser frontend, including the NLP Text Lab and the in-app architecture view |
| `main.py` | FastAPI routes for the frontend, NLP, ML, accounts, camera, and speech features |
| `ml_engine.py` | Ridge regression, logistic regression, K-Means, and corpus-backed NLP preprocessing/similarity |
| `ai_models.py` | Separately trained model classes, including interview answer accuracy |
| `data/` | CSV datasets. `nlp_training_dataset.csv` is the synthetic NLP corpus; other CSV files supply jobs, courses, analytics, and model examples |
| `data/youth_career_readiness_sample.csv` | Small synthetic sample dataset with candidate features, readiness scores, and outcome labels |
| `models/` | Saved model weights and training metrics |
| `ycp_platform.db` | Local SQLite database; its location can be changed with `YCP_DB_PATH` in `.env` |
| `ARCHITECTURE.md` | Full technical architecture and data-flow diagram |
| `deployment/README.md` | Docker setup, deployment configuration, and database persistence guidance |

## Generate the NLP corpus CSV

The included `data/nlp_training_dataset.csv` contains synthetic sample text for fitting TF-IDF vocabulary/IDF values and the skill phrase list. Recreate only that file without replacing the other datasets with:

```powershell
python generate_datasets.py --nlp-only
```

Open **NLP Text Lab** in the student navigation to inspect normalization, tokens, removed stopwords, Porter stems, bigrams, TF-IDF terms, skills, and cosine similarity.

## Architecture diagram

Open [architecture_diagram.svg](../architecture_diagram.svg) from the project root for the visual application and data-flow diagram.

Email addresses are checked for valid syntax during sign-up and login. There is no email ownership verification step yet, so the app cannot confirm that a mailbox exists or belongs to the user.
