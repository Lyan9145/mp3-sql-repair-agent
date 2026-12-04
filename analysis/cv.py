"""Grouped (by database) CV over train+validation for ranker design choices."""
import sys, pickle, json; sys.path.insert(0,"analysis")
import numpy as np
from sklearn.linear_model import LogisticRegression
from oracle import read_jsonl, DATA
d=pickle.load(open("/tmp/feat.pkl","rb"))
db={}
for s in ["train","validation"]:
    for r in read_jsonl(DATA/f"{s}.jsonl"): db[r["id"]]=r["db_id"]
tasks=[(tid,v) for s in ["train","validation"] for tid,v in d[s].items()]
names=sorted(tasks[0][1][0]["post"])
def X(v,kind="post"): return np.array([[c[kind][n] for n in names] for c in v])
dbs=sorted(set(db.values())); rng=np.random.RandomState(0); rng.shuffle(dbs)
fold={b:i%5 for i,b in enumerate(dbs)}
def listwise(train, l2=0.01, iters=300, lr=0.5):
    w=np.zeros(len(names))
    data=[(X(v),np.array([c["ok"] for c in v],float)) for _,v in train if any(c["ok"] for c in v)]
    for it in range(iters):
        g=l2*w
        for x,y in data:
            s=x@w; p=np.exp(s-s.max()); p/=p.sum()
            q=p*y; q/=q.sum()
            g-= (q-p)@x / len(data)
        w-=lr*g
    return w
def lr_fit(train,C=0.1,only=None):
    xs=[];ys=[]
    for _,v in train:
        for c in v:
            if only and not only(c): continue
            xs.append([c["post"][n] for n in names]); ys.append(c["ok"])
    m=LogisticRegression(C=C,max_iter=5000,fit_intercept=False).fit(np.array(xs),np.array(ys)); return m.coef_[0]
res={}
for method in sys.argv[1:]:
    tot=0
    for f in range(5):
        tr=[t for t in tasks if fold[db[t[0]]]!=f]; te=[t for t in tasks if fold[db[t[0]]]==f]
        if method.startswith("lr"): w=lr_fit(tr,float(method[2:] or 0.1))
        elif method.startswith("list"): w=listwise(tr,float(method[4:] or 0.01))
        elif method.startswith("two"):
            w=lr_fit(tr,0.1,only=lambda c:c["post"]["m1"]+c["post"]["m05"]>0)
        for _,v in te:
            s=X(v)@w
            if method.startswith("two"):
                s=s+10*np.array([c["post"]["m1"]+0.5*c["post"]["m05"] for c in v])
            tot+=v[int(np.argmax(s))]["ok"]
    print(method, tot, "/", len(tasks), "oracle", sum(any(c["ok"] for c in v) for _,v in tasks), flush=True)

if "--show" in sys.argv[1:2] or True:
    pass
