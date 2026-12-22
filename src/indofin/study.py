"""Single-sector and multilabel financial exposure study. Run with python -m indofin.study."""
from __future__ import annotations

import argparse
import json
import re
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer
from indofin.linear import LinearModel, sparse_tensor
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import (confusion_matrix, multilabel_confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from indofin.config import DATA, RESULTS, MODELS, SEED

OUT = RESULTS / "study"
REV = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
MODEL = "ProsusAI/finbert"
RISKS = ["Credit", "Liquidity", "Market", "Operational", "Compliance", "Strategic"]
FILE = DATA / "english/study.csv"
MAX_LEN = 40


def load_frame():
    df = pd.read_csv(FILE, keep_default_na=False, dtype={"id":str})
    sectors = sorted(df.sector.unique())
    df["risks"] = df.risks.apply(lambda x: x.split("|") if x else [])
    assert len(df)==1000 and df.id.is_unique and df.url.is_unique
    assert df.headline.str.lower().is_unique and df.sector.ne("").all()
    assert df.split.value_counts().to_dict()=={"train":800,"validation":100,"test":100}
    assert all(set(v) <= set(RISKS) for v in df.risks)
    return df, sectors


def labels(df, sectors):
    return (np.array([sectors.index(v) for v in df.sector]),
            np.asarray([[int(r in v) for r in RISKS] for v in df.risks]))


def report(y, z, sectors):
    sector, risk = y
    sp, rp = z
    def collect(a,b,classes,kwargs):
        p,r,f,s=precision_recall_fscore_support(a,b,zero_division=0,**kwargs)
        return dict(precision=p.mean(),recall=r.mean(),macroF1=f.mean(),
                    perClass={k:dict(precision=p[i],recall=r[i],f1=f[i],n=int(s[i]))
                              for i,k in enumerate(classes)})
    a=collect(sector,sp,sectors,{"labels":range(len(sectors))})
    a["accuracy"]=(sector==sp).mean()
    a["matrix"]=confusion_matrix(sector,sp,labels=range(len(sectors))).tolist()
    b=collect(risk,rp,RISKS,{})
    b["matrix"]=multilabel_confusion_matrix(risk,rp).tolist()
    b["microF1"]=f1_score(risk,rp,average="micro",zero_division=0)
    b["exact"]=(risk==rp).all(1).mean()
    return dict(sector=a,risk=b,joint=((sector==sp)&(risk==rp).all(1)).mean())


def choose(y, probs, sectors):
    sp=probs[0].argmax(1)
    f=f1_score(y[0],sp,average="macro",labels=range(len(sectors)),zero_division=0)
    grid=[.5,.45,.55,.4,.6,.35,.65,.3,.7,.25,.2,.15,.1]
    score,t=max(((f1_score(y[1],probs[1]>=t,average="macro",zero_division=0),t)
                 for t in grid),key=lambda item:item[0])
    return {"objective":float((f+score)/2),"sector":float(f),"risk":float(score),"threshold":t}


def vectorizer():
    return FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 min_df=2, sublinear_tf=True)),
    ])


def baseline(train, y, val, target, sectors):
    features = vectorizer()
    x = sparse_tensor(features.fit_transform(train))
    xv = features.transform(val)
    history = []
    best_score = -1
    for c in [.5, 2, 8]:
        net = LinearModel(x.shape[1], len(sectors), len(RISKS)).fit(x, y, c)
        scores = choose(target, net.probabilities(xv), sectors)
        history.append(dict(C=c, **scores))
        if scores["objective"] > best_score:
            best_score = scores["objective"]
            best = net
    return (features, best), history


def words(t):
    return re.findall(r"[a-z]+|[0-9]+%?",t.lower())


def sequence(texts,vocab):
    ids=torch.zeros(len(texts),MAX_LEN,dtype=torch.long)
    for j,t in enumerate(texts):
        seq=[vocab.get(w,1) for w in words(t)][:MAX_LEN] or [1]
        ids[j,:len(seq)]=torch.tensor(seq)
    return (ids,)


class BiLSTM(nn.Module):
    def __init__(self,n_vocab,n_sectors):
        super().__init__()
        self.embedding=nn.Embedding(n_vocab,64,padding_idx=0)
        self.lstm=nn.LSTM(64,48,batch_first=True,bidirectional=True)
        self.dropout=nn.Dropout(.25)
        self.sector=nn.Linear(96,n_sectors)
        self.risk=nn.Linear(96,len(RISKS))

    def forward(self,ids):
        lengths=(ids!=0).sum(1)
        packed=nn.utils.rnn.pack_padded_sequence(self.embedding(ids),lengths,batch_first=True,enforce_sorted=False)
        seq,_=self.lstm(packed)
        hidden,_=nn.utils.rnn.pad_packed_sequence(seq,batch_first=True,padding_value=-1e6)
        x=self.dropout(hidden.amax(1))
        return self.sector(x),self.risk(x)


def encoder():
    from transformers import BertModel, AutoTokenizer
    local=MODELS/"finbert-base"
    src=local if (local/"pytorch_model.bin").is_file() or (local/"model.safetensors").is_file() else MODEL
    opts={} if src==local else dict(revision=REV)
    tokenizer=AutoTokenizer.from_pretrained(src,**opts)
    bert=BertModel.from_pretrained(src,**opts)
    block=bert.encoder.layer[-1]
    bert.encoder.layer=bert.encoder.layer[:-1]
    bert.requires_grad_(False).eval()
    return tokenizer,bert,block


@torch.no_grad()
def contextual(texts,tokenizer,bert):
    # Cache the frozen prefix once, before the trainable twelfth attention block.
    batches=[]; masks=[]
    for start in range(0,len(texts),32):
        tok=tokenizer(texts[start:start+32],padding="max_length",max_length=MAX_LEN,
                      truncation=True,return_tensors="pt")
        batches.append(bert(**tok).last_hidden_state)
        masks.append(tok.attention_mask)
    return torch.cat(batches),torch.cat(masks)


class FinBERT(nn.Module):
    def __init__(self,block,n_sectors):
        super().__init__()
        self.block=block
        self.dropout=nn.Dropout(.2)
        self.sector=nn.Linear(768,n_sectors)
        self.risk=nn.Linear(768,len(RISKS))

    def forward(self,hidden,mask):
        bias=(1-mask[:,None,None,:].float())*-1e4
        h=self.block(hidden,attention_mask=bias)
        if isinstance(h,tuple):
            h=h[0]
        x=self.dropout((h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True))
        return self.sector(x),self.risk(x)


@torch.no_grad()
def infer(model,x):
    model.eval()
    s=[]; r=[]
    for i in range(0,len(x[0]),32):
        a,b=model(*(t[i:i+32] for t in x))
        s.append(a.softmax(1));r.append(b.sigmoid())
    return torch.cat(s).numpy(),torch.cat(r).numpy()


def train_net(model,x,train_idx,val_idx,y,sectors):
    transformer=isinstance(model,FinBERT)
    if transformer:
        initial=model.block.attention.self.query.weight.detach().clone()
        params=[dict(params=model.block.parameters(),lr=5e-5),
                dict(params=list(model.sector.parameters())+list(model.risk.parameters()),lr=.0015)]
    else:
        params=[dict(params=model.parameters(),lr=.004)]
    opt=torch.optim.AdamW(params,weight_decay=.01)
    a,b=torch.as_tensor(y[0]),torch.tensor(y[1],dtype=torch.float32)
    pos=b[train_idx].sum(0).clamp(min=1)
    ce=nn.CrossEntropyLoss(weight=a[train_idx].bincount().float().rsqrt())
    bce=nn.BCEWithLogitsLoss(pos_weight=((len(train_idx)-pos)/pos).sqrt())
    history=[]; best=-1
    for epoch in range(7 if transformer else 16):
        model.train()
        total=0
        for idx in torch.as_tensor(train_idx)[torch.randperm(len(train_idx))].split(32):
            opt.zero_grad()
            s,r=model(*(v[idx] for v in x))
            loss=ce(s,a[idx])+bce(r,b[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=loss.item()*len(idx)
        val_probs=infer(model,tuple(t[val_idx] for t in x))
        scores=choose(tuple(v[val_idx] for v in y),val_probs,sectors)
        row=dict(epoch=epoch+1,loss=total/len(train_idx),**scores)
        history.append(row)
        print(type(model).__name__,row,flush=True)
        if scores["objective"]>best:
            best=scores["objective"]
            state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    if transformer:
        query = model.block.attention.self.query.weight
        assert torch.equal(initial, query) == (not query.requires_grad)
    return history


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--only",choices=["TF-IDF","BiLSTM","FinBERT","FrozenFinBERT"])
    args=parser.parse_args()
    df,sectors=load_frame()
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    texts=df.headline.tolist()
    y=labels(df,sectors)
    ti,vi,hi=[np.flatnonzero(df.split==k) for k in ["train","validation","test"]]
    for name in ([args.only] if args.only else ["TF-IDF","BiLSTM","FinBERT","FrozenFinBERT"]):
        torch.manual_seed(SEED)
        if name=="TF-IDF":
            (features,linear),history=baseline(df.headline.iloc[ti],tuple(v[ti] for v in y),
                                          df.headline.iloc[vi],tuple(v[vi] for v in y),sectors)
            xt=features.transform(texts)
            prob=linear.probabilities(xt)
            torch.save(linear.state_dict(), OUT/"TF-IDF.pt")
        else:
            if name=="BiLSTM":
                vocab={w:i+2 for i,w in enumerate(sorted({w for t in df.headline.iloc[ti] for w in words(t)}))}
                (OUT/"vocab.json").write_text(json.dumps(vocab))
                model=BiLSTM(len(vocab)+2,len(sectors))
                x=sequence(texts,vocab)
            else:
                tok,bert,block=encoder()
                model=FinBERT(block,len(sectors))
                if name == "FrozenFinBERT":
                    # Same dropout and minibatches. Only the two output heads update.
                    model.block.requires_grad_(False)
                x=contextual(texts,tok,bert)
            history=train_net(model,x,ti,vi,y,sectors)
            prob=infer(model,x)
            state = model.state_dict()
            if name == "FrozenFinBERT":
                state = {k:v for k,v in state.items() if not k.startswith("block.")}
            torch.save(state, OUT/(name+".pt"))
        best=max(history,key=lambda s:s["objective"])
        sp=prob[0].argmax(1)
        rp=prob[1]>=best["threshold"]
        predictions={r.id:[sectors[sp[i]],[k for k,on in zip(RISKS,rp[i]) if on]]
                     for i,r in enumerate(df.itertuples())}
        groups={"all":hi,"random":hi[df.iloc[hi].position.to_numpy()<50],
                "enriched":hi[df.iloc[hi].position.to_numpy()>=50]}
        metrics={k:report(tuple(v[ix] for v in y),(sp[ix],rp[ix]),sectors) for k,ix in groups.items()}
        saved=dict(history=history,best=best,metrics=metrics,predictions=predictions)
        (OUT/(name+".json")).write_text(json.dumps(saved,allow_nan=False))
        print(name,"test",metrics["all"]["sector"]["macroF1"],metrics["all"]["risk"]["macroF1"])


if __name__=="__main__":
    main()
