# Project datasets

This folder contains the CSV, JSON, and NPZ data used by the Youth Career Platform. Most included model examples are synthetic; use them to explore the software and model pipeline, not as evidence of real-world employment outcomes.

## Sample career readiness CSV

`youth_career_readiness_sample.csv` contains 20 illustrative synthetic rows. The feature columns align with the platform's readiness inputs. `readiness_score` is a sample target from 0 to 100, and `placed` is a synthetic binary outcome label (0 or 1). `sample_id` is an artificial row ID; there is no personal information in this sample.

Open the CSV in a spreadsheet program, or read it in Python:

```python
import pandas as pd

data = pd.read_csv("data/youth_career_readiness_sample.csv")
print(data.head())
```

The primary model-training inputs are documented in the root `AI_MODEL_DATA.md`. For example, `readiness_dataset.csv` is the training data for the readiness and placement models; this small sample file is provided for convenient inspection and exploration.
