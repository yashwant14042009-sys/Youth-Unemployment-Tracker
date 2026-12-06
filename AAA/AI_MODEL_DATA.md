# AI feature models: data, training, and readiness

The project has separate model classes and training datasets for its features. “Own model” here means the project trains and stores its own weights; it does not mean the current demo models can understand real camera or audio input reliably. The present datasets are synthetic, small, and designed to exercise the training code.

## Current feature inventory

| Feature | Current model and data | Current limitation | Data needed for a useful model |
| --- | --- | --- | --- |
| NLP text analysis | `NLPTextProcessor`; `data/nlp_training_dataset.csv`; normalization, sentence splitting, NLTK tokenization, stopword removal with negation preservation, Porter stemming, unigram/bigram TF-IDF, cosine similarity, phrase matching | 24 synthetic career text examples create the vocabulary and inverse document frequency; exact phrase extraction can miss synonyms and unseen skills | Licensed, representative resumes and job/course text with reviewed skill labels; version the corpus and test matching across varied writing styles |
| Interview answer feedback | `InterviewNLPModel`; `data/interview_qa_dataset.csv`; TF-IDF inputs and a small neural regressor | 6 authored question templates expanded with wording noise; scores are synthetic labels; lexical overlap can miss correct paraphrases | A varied, consented set of question/answer pairs with rubric-based scores from multiple reviewers; separate train/validation/test sets by person and question |
| Answer accuracy | `InterviewAccuracyClassifier`; `data/interview_accuracy_dataset.csv`; 3-class logistic regression over reference-answer similarity and concept-coverage features | Synthetic correct/partial/incorrect answers for a limited set of questions; it needs a reference answer or key concepts and cannot establish correctness for open-ended behavioral answers | Independently written reference answers, multiple accepted explanations, expert-labeled correct/partial/incorrect samples, and held-out question tests; provide human review and let users see the reference used |
| Camera attention | `GazeAttentionNet`; `data/camera_gaze_dataset.csv`; head/face geometry classifier | Geometry values are simulated; the live camera endpoint uses OpenCV face position and does not run this neural network; face position alone is not eye gaze | Opt-in, diverse camera examples labeled for face visible/head direction, with camera/device and lighting variation; avoid inferring honesty, focus, or interview quality from gaze |
| Speech to text | `SpeechRecognizerModel`; `data/speech_stt_dataset.npz`; 540 synthetic 16-value word vectors | Not an audio recognizer. `/api/ai/stt` accepts text and simulates classification; the browser's Web Speech API handles actual interview dictation | Recorded, transcribed speech with speaker consent, varied accents/noise/microphones, aligned audio and text, and a held-out speaker test set. A practical acoustic model needs audio sequences and decoding, not one synthetic vector per word |
| Text to speech | `TextToSpeechModel`; `data/tts_lexicon.json`; hand-set formant table and additive synthesis | Rule-based robotic audio, not a neural model trained on paired speech | Licensed/consented recordings paired with text and phoneme alignments, speaker/style labels, plus listening tests and pronunciation coverage. Keep browser TTS as the usable baseline until this exists |

The project also has separate readiness, placement, and job-matching models. Their generated target labels come from formulas in `generate_datasets.py`, so high metrics can only show that the models learned those formulas.

## Training workflow

1. Review the source and consent for each dataset. Keep raw recordings private and outside the repository unless there is a clear need to check them in.
2. Put data in the documented format expected by the relevant model. Do not mix synthetic rows into real evaluation data.
3. If no data is available yet, create demo fallback datasets by running `python generate_datasets.py`. This replaces the generated CSV/NPZ/JSON files in `data/`; back up collected data first. To generate only the answer-accuracy data, use `python generate_datasets.py --interview-accuracy-only`.
4. Train and save all eight models with `python train_feature_models.py`.
5. Review `models/training_report.json`. Treat its metrics as synthetic-demo fit until a real, person-separated held-out evaluation is available.
6. Start the app with `python main.py`; the backend loads the saved weights at startup.

## Before calling a feature production-ready

- Keep independent train, validation, and test splits. For interview and speech, split by person and prompt so similar samples cannot leak across splits.
- Report task metrics that match the feature: interview score error and reviewer agreement; camera false-warning rates across lighting, camera positions, and skin tones; speech word error rate by speaker/accent/noise; TTS pronunciation and human listening quality.
- Store dataset source, license/consent status, collection date, preprocessing version, and split IDs with each model release.
- Let people review or correct interview feedback and speech transcripts. Camera attention should be an optional convenience signal and must not be used to judge honesty or employability.
- Treat synthetic answer-accuracy labels as feedback hints. Validate against expert-labeled answers and accepted paraphrases before relying on the score; never use it as an automated hiring decision.
- Keep sensitive media local where possible, ask before capture, and provide a clear delete path.

These are necessary next steps, not results already achieved by the current demo models.
