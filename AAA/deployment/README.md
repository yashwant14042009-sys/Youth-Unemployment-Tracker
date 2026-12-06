# Local access and deployment

This folder contains deployment instructions. The deployable frontend and backend are one FastAPI service: opening the site at `/` also gives the browser same-origin access to its `/api/*` endpoints.

## Run locally without Docker

Follow [the root README](../README.md#local-setup-on-windows). The short version is:

```powershell
cd "C:\Users\YASHWANT S\Desktop\AAA"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python main.py
```

Open `http://127.0.0.1:8001/`. If another app already uses port 8001, run `$env:YCP_PORT = "8002"` before `python main.py`, then open `http://127.0.0.1:8002/`. Use `/docs` for the API reference and `/api/health` to check whether the trained models loaded. The server prints a startup message confirming model loading.

## Run with Docker Compose

Install Docker Desktop, then from the project root run:

```powershell
Copy-Item .env.example .env
docker compose up --build -d
docker compose ps
```

Open `http://127.0.0.1:8000/`. Compose binds to loopback by default. View application logs with `docker compose logs -f ycp`. Stop the service with `docker compose down`. The named `ycp_data` volume keeps SQLite data across container rebuilds and replacements; `docker compose down -v` deletes that data volume.

### Database backup

Use SQLite's online backup API while the app is running, then copy the backup to the host:

```powershell
New-Item -ItemType Directory -Force .\backups | Out-Null
docker compose exec ycp python -c "import sqlite3; source=sqlite3.connect('/app/persistence/ycp_platform.db'); target=sqlite3.connect('/app/persistence/backup.db'); source.backup(target); target.close(); source.close()"
docker compose cp ycp:/app/persistence/backup.db .\backups\ycp_platform.db
docker compose exec ycp python -c "from pathlib import Path; Path('/app/persistence/backup.db').unlink(missing_ok=True)"
```

Keep backups somewhere private and outside the container volume. Test restore steps before relying on a backup.

## Deploy the container to a hosting provider

1. Push the project to a private Git repository or build the container and publish it to a private container registry.
2. Create a web service from this `Dockerfile` or published image. The container listens on `0.0.0.0` and uses the platform-provided `PORT` environment variable.
3. Configure the platform health check as `/api/health`.
4. Attach persistent storage mounted at `/app/persistence` and set `YCP_DB_PATH=/app/persistence/ycp_platform.db`. Without persistent storage, SQLite data can disappear when an instance is replaced.
5. Keep a single application instance while using SQLite. Set `YCP_CORS_ORIGINS` only if a separately hosted frontend needs cross-origin API access; list exact HTTPS origins separated by commas.
6. Terminate HTTPS at the hosting provider's supported proxy, configure backups, and keep `.env` and database files out of Git and container images.

The included Docker files make the app portable, but the current database is SQLite and suits a single instance. A multi-instance deployment needs a shared production database and a migration plan.

## Public-launch checklist

This repo is a school/project prototype, not a complete public production service. Before collecting real user information or exposing it broadly:

- Add server-side authentication sessions and enforce authorization on every private or write API route. The current UI login checks account credentials, but account roles alone do not secure the other API routes.
- Add account recovery and rate limits. Google OAuth is not implemented; its button explains that it is unavailable.
- Review privacy, consent, retention, and deletion for accounts, uploaded resumes, camera frames, and proctor logs. Do not use synthetic model scores to make hiring decisions.
- Replace demonstration CSV rows with verified data under suitable licenses. Run security and accessibility reviews and test database backups and recovery.
- Use a production database before scaling beyond one instance. Set exact CORS origins if the frontend is hosted separately.

Do not put real applicant or student data into the public demo until those items are addressed.
