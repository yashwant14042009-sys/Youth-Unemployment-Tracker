# Youth Career Platform

A FastAPI web application for youth career readiness, skill-gap review, interview practice, job matching, course discovery, and employment analytics. The backend serves the bundled browser frontend, API routes, AI models, charts, and SQLite database.

## Local setup on Windows

Open PowerShell and run these commands from the project folder:

```powershell
cd "C:\Users\YASHWANT S\Desktop\AAA"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If the trained weights in `models/` are missing, train them once:

```powershell
python train_feature_models.py
```

Start the site and API together with the Windows launcher:

```powershell
.\start_ycp.bat
```

It starts the backend if needed and opens the app in Chrome when installed. The frontend and API use the same local server.

To start it manually:

```powershell
python main.py
```

Open [http://127.0.0.1:8001](http://127.0.0.1:8001). If that port is already in use, set a different local port before starting and use that same URL in Chrome:

```powershell
$env:YCP_PORT = "8002"
python main.py
```

Do not open the bundled `.html` file directly. Use the launcher or the local server URL so login, saved profiles, and backend features all use the same app instance.

The browser application is at `/`, the interactive API reference is at `/docs`, and the health/model status is at `/api/health`. Stop the local server with **Ctrl+C**.

## Data and storage

- `data/` contains the CSV data used for jobs, courses, candidate analytics, training, and charts. Jobs and courses seed SQLite when their tables are empty.
- `data/youth_career_readiness_sample.csv` is a 20-row synthetic example dataset with readiness inputs and sample outcome labels; see [`data/README.md`](data/README.md) for its columns and intended use.
- `data/nlp_training_dataset.csv` is the synthetic text corpus used to fit the NLP vocabulary and inverse document frequencies. It also supplies the corpus skill phrases.
- `ycp_platform.db` is the local SQLite database by default. Set `YCP_DB_PATH` in `.env` to move it.
- `models/` contains trained model weights and the training report.
- The browser no longer stores account passwords. Sign-up and login use the SQLite account table; stored passwords use salted PBKDF2 hashes. Older demo SHA-256 hashes upgrade to PBKDF2 after a successful login.
- Each account's dashboard, skills, course progress, projects, and other personal app state is saved under that account in the SQLite `user_app_state` table. Login uses a revocable, expiring session token; the browser stores the token, not a shared sample profile. A new account starts with an empty profile, and saved profile state loads again after refresh or a later login.
- The sample training datasets are synthetic. Their reported scores do not measure real-world accuracy. See [AI_MODEL_DATA.md](AI_MODEL_DATA.md).

## Algorithms

The student dashboard sends profile features to `POST /api/ml/readiness`; the live predictions use Ridge linear regression, logistic regression, and K-Means. The NLP Text Lab and `/api/nlp/analyze-text` use text normalization, sentence splitting, NLTK tokenization (with fallback), stopword removal, Porter stemming, unigram/bigram TF-IDF, cosine similarity, and skill phrase extraction. Resume and mock-interview routes use the same text-processing concepts. The interactive architecture view lists these NLP steps. To create only the NLP corpus CSV, run `python generate_datasets.py --nlp-only`; it writes `data/nlp_training_dataset.csv`. For answer-accuracy training, run `python generate_datasets.py --interview-accuracy-only`, then `python train_feature_models.py`. See [ARCHITECTURE.md](ARCHITECTURE.md) for the full data flow and [`project_access/README.md`](project_access/README.md) for the complete project map.

## Deployment

The root contains a `Dockerfile`, `docker-compose.yml`, and `.dockerignore`. Deployment and local container instructions are in [`deployment/README.md`](deployment/README.md). The Compose setup persists the SQLite database in a named volume. Keep that volume when replacing the container.

This repository is a deployable prototype. Before accepting real public users, complete the public-launch checklist in the deployment guide, especially server-side authorization for protected account, employer, mentor, and candidate data. Google sign-in is not configured, and the browser voice features use browser-provided speech APIs.

Email fields are validated for a conventional address format in both the browser and API. The app does not currently send a verification email, so it cannot confirm that someone controls the mailbox.

## Architecture diagram

See the standalone [architecture diagram](architecture_diagram.svg) for the application flow, ML algorithms, NLP pipeline, training data, saved models, and database. The detailed notes are in [ARCHITECTURE.md](ARCHITECTURE.md).
