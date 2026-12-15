"""Inference adapter for the artifacts produced by notebooks/Code.ipynb."""
import json, re, string, sys
from pathlib import Path
import joblib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def clean_text(value):
    text=str(value).lower()
    try:
        import emoji
        text=emoji.demojize(text)
    except ImportError:
        pass
    text=text.replace("_"," ")
    text=re.sub(r"http\S+","",text)
    text=re.sub(r"\d+","",text)
    text=text.translate(str.maketrans("","",string.punctuation))
    return re.sub(r"\s+"," ",text).strip()

def main():
    payload=json.load(sys.stdin); items=payload.get("items",[])
    model_name=payload.get("model","logistic_regression")
    model_files={"logistic_regression":"logistic_regression.pkl","multinomial_nb":"multinomial_nb.pkl","svm":"svm.pkl","random_forest":"random_forest.pkl"}
    if model_name=="gru":
        needed=["tokenizer.pkl","label_encoder.pkl","gru_model.h5"]
    else:
        needed=["tfidf_vectorizer.pkl","label_encoder.pkl",model_files.get(model_name,"")]
    missing=[x for x in needed if not x or not (ROOT/"models"/x).is_file()]
    if missing:
        raise RuntimeError("Required model artifacts missing: "+", ".join(missing)+". Restore the dataset in data/dataset.csv, then run python setup_model.py to execute the existing notebook.")
    encoder=joblib.load(ROOT/"models/label_encoder.pkl")
    texts=[clean_text(x.get("text","")) for x in items]
    if model_name=="gru":
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        tokenizer=joblib.load(ROOT/"models/tokenizer.pkl")
        model=load_model(ROOT/"models/gru_model.h5")
        X=pad_sequences(tokenizer.texts_to_sequences(texts),maxlen=100)
        scores=model.predict(X,verbose=0)
        ids=np.argmax(scores,axis=1)
    else:
        vectorizer=joblib.load(ROOT/"models/tfidf_vectorizer.pkl")
        model=joblib.load(ROOT/"models"/model_files[model_name])
        X=vectorizer.transform(texts)
        ids=model.predict(X)
        scores=model.predict_proba(X) if hasattr(model,"predict_proba") else None
    results=[]
    for i,(item,label_id) in enumerate(zip(items,ids)):
        label=str(encoder.inverse_transform([int(label_id)])[0])
        row={"index":i,"text":item.get("text",""),"prediction":label}
        if scores is not None: row["class_scores"]={str(encoder.inverse_transform([j])[0]):float(v) for j,v in enumerate(scores[i])}
        results.append(row)
    print(json.dumps({"model":model_name,"count":len(results),"results":results},ensure_ascii=False))

if __name__=="__main__":
    try: main()
    except Exception as exc:
        print(json.dumps({"error":str(exc)}))
