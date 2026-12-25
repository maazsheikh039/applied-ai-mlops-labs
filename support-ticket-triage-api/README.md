# Support-Ticket Triage & Hybrid NLP Service

## Objectives
Build an end-to-end NLP triage pipeline for support tickets: entity- and negation-preserving preprocessing, corpus auditing and duplicate-leakage checks, TF-IDF vs. sentence-embedding retrieval, tuned scikit-learn classification, hybrid spaCy NER (`EntityRuler` + statistical NER), offline DistilBERT sentiment scoring, and priority-routed FastAPI serving inside a non-root Docker container.

## Tools Used
- **NLP & ML:** Python 3.12, NLTK, spaCy (`en_core_web_sm`), scikit-learn, joblib, PyTorch (`cpu`), Transformers, sentence-transformers, NumPy, pandas
- **Serving & Ops:** FastAPI, Uvicorn, Pydantic, Docker, `curl`, `jq`

## Key Skills Demonstrated
- Leakage-aware train/test splitting and stratified cross-validation with `GridSearchCV`
- Entity-ruler precedence over statistical NER with case-insensitive regex/token matching
- Vocabulary-mismatch diagnosis comparing sparse TF-IDF against dense semantic embeddings
- Offline model packaging, exact library-version alignment, input validation, and container smoke testing

## Troubleshooting Log
- Fixed malformed regex anchors, spaCy `.label_` usage, `Pipeline` double-underscore grid keys, `Dockerfile` copy/build context flags, and `validate_lab.sh` syntax errors from the lab sheet.
- Installed CPU PyTorch wheels first and pinned `huggingface_hub==0.23.4` for `sentence-transformers==2.7.0` compatibility.
