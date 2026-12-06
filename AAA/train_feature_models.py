"""Train the project's separate feature models and write a provenance report.

This command uses datasets already present in data/. It never generates or
overwrites datasets; run generate_datasets.py separately for synthetic data.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from ai_models import train_all_models

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPORT = ROOT / "models" / "training_report.json"

REQUIRED = {
    "readiness_dataset.csv": "readiness and placement models",
    "job_matching_dataset.csv": "job matching model",
    "interview_qa_dataset.csv": "interview answer model",
    "interview_accuracy_dataset.csv": "synthetic answer accuracy classifier",
    "camera_gaze_dataset.csv": "camera attention model",
    "speech_stt_dataset.npz": "speech word classifier prototype",
    "tts_lexicon.json": "formant speech synthesis prototype",
}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    missing = [f"{name} ({purpose})" for name, purpose in REQUIRED.items()
               if not (DATA / name).is_file()]
    if missing:
        raise SystemExit(
            "Training data is missing:\n  - " + "\n  - ".join(missing)
            + "\nGenerate the new interview accuracy fallback by running "
            "python generate_datasets.py --interview-accuracy-only. For other "
            "missing datasets, run python generate_datasets.py, "
            "then rerun this command. The generator overwrites its output files."
        )

    metrics = train_all_models()
    report = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_files": list(REQUIRED),
        "data_notice": (
            "The checked-in datasets are synthetic/demo data. The trainer does "
            "not verify provenance if files are replaced. Metrics measure fit "
            "to the loaded files only, not real-world performance."
        ),
        "models": metrics,
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Training complete. Provenance and metrics: {REPORT}")


if __name__ == "__main__":
    main()
