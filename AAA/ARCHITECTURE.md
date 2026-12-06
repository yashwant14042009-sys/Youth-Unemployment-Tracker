# System architecture

## Algorithms in the project

The presentation names regression and classification as the main readiness and placement methods. The project implements both in `ml_engine.py`; its primary AI API also loads separately trained neural network models from `ai_models.py`.

| Algorithm | Where it is implemented | Input and output | How the application uses it |
| --- | --- | --- | --- |
| Ridge linear regression | `ml_engine.py`, `MLEngine._train_all()` | Seven candidate features → readiness score (0–100) | Used by the live dashboard through `POST /api/ml/readiness`. It standardizes features and solves the regularized least-squares equation shown below. |
| Logistic regression | `ml_engine.py`, `MLEngine._train_all()` | Seven candidate features → placement probability | Used by the same live dashboard endpoint. It learns weights by L2-regularized gradient descent and returns a sigmoid probability. |
| K-Means clustering | `ml_engine.py`, `MLEngine._train_all()` | Standardized candidate features → one of three readiness groups | Used by the live endpoint to group the submitted profile as needs upskilling, developing, or job ready. |
| Text normalization and sentence splitting | `ml_engine.py`, `NLPTextProcessor` | Raw text → lowercase, cleaned text and sentence segments | Prepares resume, role and interview text before feature extraction. |
| Tokenization, stopword removal, Porter stemming | `ml_engine.py`, `NLPTextProcessor` | Text → tokens, filtered tokens and word stems | Uses NLTK tokenization with a regex fallback when tokenizer data is not installed. |
| Unigram and bigram features | `ml_engine.py`, `NLPTextProcessor` | Stem sequence → single-word and adjacent-word terms | Adds short phrases to the text representation so matching can use terms such as `spring boot`. |
| Corpus-fitted TF-IDF and cosine similarity | `ml_engine.py`, `NLPTextProcessor` | Resume/answer and target text → weighted similarity | Builds inverse document frequency from `data/nlp_training_dataset.csv`; used for resume relevance, answer feedback, and the NLP Text Lab. |
| Skill/key-phrase extraction | `ml_engine.py`, `NLPTextProcessor` | Text plus a skill list → matched and missing skill phrases | Uses boundary-aware phrase matching from the corpus skill lexicon and role skill list. |
| Answer accuracy classifier | `ai_models.py`, `InterviewAccuracyClassifier` | Question, answer, reference answer/key concepts → correct, partially correct, incorrect | Uses reference coverage, answer precision, keyword coverage, TF-IDF similarity, Jaccard overlap, length ratio, and negation mismatch. It returns `not_scored` without a usable reference. |
| Neural network models | `ai_models.py` | Per-feature CSV/JSON/NPZ data → readiness, placement, job-match, answer, and camera scores | The primary `/api/ai/*` endpoints load saved weights in `models/`. These use small project-trained networks. |

Ridge regression solves for weights \(w\) using the training feature matrix \(X\), target scores \(y\), and regularization value \(\lambda\):

\[
w = (X^T X + \lambda I)^{-1} X^T y
\]

The intercept is not regularized. Logistic regression maps its weighted input through \(\sigma(z)=1/(1+e^{-z})\). K-Means repeatedly assigns each row to its nearest centroid and updates each centroid to its cluster mean.

`ml_engine.py` trains these three classical algorithms from `data/candidates_dataset.csv` when the backend imports. The student dashboard sends its current profile features to `/api/ml/readiness` and displays all three predictions. `/api/ai/full-prediction` also returns classical ML results alongside the separate neural predictions. The corpus-backed NLP processor reads `data/nlp_training_dataset.csv` when the app starts. The NLP Text Lab exposes normalization, tokenization, stopword filtering, stemming, n-grams, TF-IDF, cosine similarity, and skill extraction. `train_feature_models.py` trains and saves the eight feature models. The included NLP corpus and supervised labels are synthetic, so their scores describe the examples only. See [AI model data notes](AI_MODEL_DATA.md) before using scores as evidence of real performance.

## Runtime and data flow

```mermaid
flowchart LR
    U["Student / Employer / Mentor"] --> FE["Browser frontend\nHTML, CSS, JavaScript"]
    FE --> API["FastAPI\nmain.py"]

    subgraph Runtime["Backend runtime"]
      API --> CUSTOM["AIModelSuite\nai_models.py\n8 saved feature models"]
      API --> CLASSICAL["Classical ML\nml_engine.py\nRidge regression, Logistic classification, K-Means"]
      API --> NLP["NLPTextProcessor\nNormalization · sentences · tokens\nStopwords · Porter stems · n-grams\nCorpus TF-IDF · cosine · skill extraction"]
      API --> VISION["OpenCV face detection\nvision_proctor.py"]
      API --> CHARTS["Matplotlib analytics\nanalytics_charts.py"]
      API <--> DB[("SQLite\nycp_platform.db")]
    end

    subgraph Files["Project data and model files"]
      CSV1["candidates_dataset.csv\nyouth_unemployment_trends.csv"]
      CSV2["jobs_dataset.csv\ncourses_dataset.csv"]
      CSV3["readiness, job-match,\ninterview, camera, accuracy datasets"]
      CSV4["speech_stt_dataset.npz\ntts_lexicon.json"]
      CSV5["nlp_training_dataset.csv\nsynthetic text corpus + skill labels"]
      TRAIN["train_feature_models.py"]
      WEIGHTS["models/*.pkl\ntraining_report.json"]
    end

    CSV1 --> CLASSICAL
    API -->|POST /api/ml/readiness| CLASSICAL
    FE -->|Profile features| API
    CLASSICAL -->|Regression score, class probability, cluster| API
    API -->|POST /api/nlp/analyze-text| NLP
    CSV1 --> CHARTS
    CSV2 -->|Seed empty tables at startup| DB
    CSV3 -->|training data| TRAIN
    CSV4 -->|training data| TRAIN
    CSV5 -->|fit corpus IDF + skill vocabulary| NLP
    TRAIN -->|writes trained weights| WEIGHTS
    WEIGHTS -->|loaded at startup| CUSTOM
    DB -->|candidate, account, job, and log records| API
```

## Main request paths

1. The browser requests `/` and receives the bundled web frontend. It calls the API on the same origin.
2. Sign-up and login are checked by FastAPI. Account records and password hashes are stored in SQLite. Jobs and courses seed from CSV when their database tables are empty.
3. The student dashboard sends its skill, course, project, interview, and portfolio features to `/api/ml/readiness`. Ridge regression predicts readiness, logistic regression estimates placement probability, and K-Means assigns a readiness group; all three results appear in the dashboard.
4. `/api/ai/readiness` and `/api/ai/placement` run the separate neural models. `/api/ai/full-prediction` returns those outputs alongside classical ML results for comparison.
5. `/api/nlp/analyze-text` runs the inspectable NLP pipeline. `/api/nlp/resume` and resume upload return skill matches and corpus TF-IDF similarity. `/api/nlp/evaluate-answer` runs interview quality scoring and the synthetic-data `InterviewAccuracyClassifier`; it compares against a known question reference, supplied reference answer, or expected concepts, and marks unreferenced questions as not scored.
6. `/api/ai/job-match` runs the job matching ranker.
7. `/api/vision/gaze` checks a submitted image with OpenCV Haar face detection. The separate neural gaze model has a feature-vector endpoint at `/api/ai/gaze`.
8. Analytics endpoints read the CSV datasets and return charts embedded as data URLs.

## Data folders

- `data/`: CSV and feature datasets. Jobs and courses seed the database; the NLP corpus fits text IDF and skill terms; model training and analytics also read datasets here.
- `models/`: saved weights and the most recent training report.
- `deployment/`: local setup, Docker, and deployment instructions.
- `persistence/`: container database volume mount. Keep this volume attached and backed up when redeploying.
- `ycp_platform.db`: default local SQLite database. Set `YCP_DB_PATH` to move it.

## Scope

The slides also describe features beyond the current implementation, such as real Google OAuth, a production job board, and a production audio recognition model. The sign-in screen labels Google sign-in as not configured; speech recognition in the browser remains a browser-provided service. Do not infer that every proposed slide feature is implemented just because it appears in the project plan.

## Visual overview

Open the standalone [architecture diagram](architecture_diagram.svg) for a visual summary of the application, algorithms, NLP pipeline, model training data, and persistence.
