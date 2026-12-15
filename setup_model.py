"""Execute the project's existing notebook when required artifacts are absent."""
from pathlib import Path
import subprocess, sys
ROOT=Path(__file__).resolve().parent
required=["tfidf_vectorizer.pkl","label_encoder.pkl","logistic_regression.pkl","multinomial_nb.pkl","tokenizer.pkl","gru_model.h5"]
missing=[name for name in required if not (ROOT/"models"/name).is_file()]
if not missing:
    print("Required artifacts already exist; no training needed.")
    raise SystemExit(0)
dataset=ROOT/"data"/"dataset.csv"
if not dataset.is_file() or dataset.stat().st_size<10:
    raise SystemExit("Training cannot start: data/dataset.csv is empty or missing. Add the original labelled dataset first; the notebook is configured to read this relative path.")
subprocess.run([sys.executable,"-m","jupyter","nbconvert","--to","notebook","--execute","--inplace","notebooks/Code.ipynb"],cwd=ROOT,check=True)
remaining=[name for name in required if not (ROOT/"models"/name).is_file()]
if remaining: raise SystemExit("Notebook finished but these artifacts are still missing: "+", ".join(remaining))
print("Notebook training completed and model artifacts are available.")
