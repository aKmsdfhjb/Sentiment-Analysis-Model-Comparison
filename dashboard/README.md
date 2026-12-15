# Sentiment Analysis Dashboard

Plain HTML, CSS and JavaScript served by Node.js. A small Python adapter loads the existing scikit-learn/Keras artifacts; there is no separate Python web server.

## Run

```bash
python -m pip install -r requirement.txt
python -m pip install jupyter nbconvert
node dashboard/server.js
```

Open http://localhost:3000.

The dashboard supports single-review inference and CSV/TSV batch input with downloadable CSV output. The text column may be named `Review`, `review`, `text`, or `clean_review`.

## Missing artifacts

The existing notebook is configured to save relative paths. If the saved preprocessing/model files are missing and `data/dataset.csv` contains the original labelled dataset, the server invokes `python setup_model.py` to execute `notebooks/Code.ipynb`. If the dataset is empty, training stops with a clear error; no fake predictions are returned.

Some models require additional artifacts: TF-IDF vectorizer for classical models; tokenizer and GRU weights for the GRU model. Model confidence scores are exposed only where the estimator provides them.
