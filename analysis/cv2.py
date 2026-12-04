import sys, pickle; sys.argv=[sys.argv[0]]+sys.argv[1:]; sys.path.insert(0,"analysis")
exec(open("analysis/cv.py").read().split("res={}")[0])
from sklearn.ensemble import GradientBoostingClassifier
for cfg in [(100,3,0.1),(200,3,0.05),(300,2,0.1),(150,4,0.05)]:
    tot=0
    for f in range(5):
        tr=[t for t in tasks if fold[db[t[0]]]!=f]; te=[t for t in tasks if fold[db[t[0]]]==f]
        Xtr=np.vstack([X(v) for _,v in tr]); ytr=np.array([c["ok"] for _,v in tr for c in v])
        m=GradientBoostingClassifier(n_estimators=cfg[0],max_depth=cfg[1],learning_rate=cfg[2],subsample=0.8,random_state=0).fit(Xtr,ytr)
        for _,v in te: tot+=v[int(np.argmax(m.decision_function(X(v))))]["ok"]
    print("gbm",cfg,tot,flush=True)
