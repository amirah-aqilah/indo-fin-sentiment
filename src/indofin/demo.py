"""Inference and static export for the three-model study."""
import json
from hashlib import sha256
from io import BytesIO
from functools import lru_cache
import torch
import numpy as np
from indofin import study as st
from indofin.routing import WEB

NAMES=("TF-IDF","BiLSTM","FinBERT")


@lru_cache
def saved():
    return {name:json.loads((st.OUT/(name+".json")).read_text()) for name in NAMES}


def page(offline=False):
    df,sectors=st.load_frame()
    results=saved()
    payload=dict(rows=df.sort_values(["date","id"],ascending=False).to_dict("records"),
                 sectors=sectors,risks=st.RISKS,results=results,offline=offline)
    return ((WEB/"study.html").read_text()
            .replace("/*CSS*/",(WEB/"edition.css").read_text()+(WEB/"study.css").read_text())
            .replace("/*JS*/",(WEB/"study.js").read_text())
            .replace("/*DATA*/",json.dumps(payload,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")))



def checkpoint(name):
    """Prefer local training output. The published FinBERT file ships in numbered parts."""
    path = st.OUT / (name + ".pt")
    if path.exists() or name != "FinBERT":
        return path
    parts = path.with_suffix(".parts")
    data = b"".join((parts / f"{i:02d}").read_bytes() for i in range(8))
    if sha256(data).hexdigest() != "6362d1d4ca67cd4cbaa765b3c8831397dbcd6d81c911162c35f44ef0c6bef5a6":
        raise ValueError("The published FinBERT weights are incomplete or damaged.")
    return BytesIO(data)


@lru_cache
def assets(name):
    torch.set_num_threads(4)
    df,sectors=st.load_frame()
    if name=="TF-IDF":
        vector = st.vectorizer().fit(df.loc[df.split == "train", "headline"])
        net = st.LinearModel(len(vector.get_feature_names_out()), len(sectors), len(st.RISKS))
        net.load_state_dict(torch.load(st.OUT/"TF-IDF.pt", map_location="cpu", weights_only=True))
        return vector, net.eval()
    if name=="BiLSTM":
        vocab=json.loads((st.OUT/"vocab.json").read_text())
        net=st.BiLSTM(len(vocab)+2,len(sectors))
        encode=lambda texts:st.sequence(texts,vocab)
    else:
        tok,bert,block=st.encoder()
        net=st.FinBERT(block,len(sectors))
        encode=lambda texts:st.contextual(texts,tok,bert)
    net.load_state_dict(torch.load(checkpoint(name), map_location="cpu", weights_only=True))
    return net.eval(),encode


def predict(text):
    _,sectors=st.load_frame()
    answer={}
    for name in NAMES:
        try:
            if name=="TF-IDF":
                vector,linear=assets(name)
                x=vector.transform([text])
                p,q=linear.probabilities(x)
            else:
                model,encode=assets(name)
                p,q=st.infer(model,encode([text]))
            threshold=saved()[name]["best"]["threshold"]
            answer[name]=[sectors[np.argmax(p[0])],[k for k,v in zip(st.RISKS,q[0]) if v>=threshold]]
        except (OSError,RuntimeError,ValueError) as exc:
            if name!="FinBERT":
                raise
            answer[name]=["Checkpoint unavailable. See README",[]]
    return answer

