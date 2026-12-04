import sys, json, pickle; sys.path.insert(0,"analysis")
from train_ranker import fit
C=float(sys.argv[1]) if len(sys.argv)>1 else 0.1
d=pickle.load(open("/tmp/feat.pkl","rb"))
cfg={"description":"Linear candidate ranker weights fitted on the TRAIN split only (logistic regression, C=%g)."%C,
     "reserve":0, "always_schema": True, "value_link": bool(__import__("os").environ.get("VALUES")), "depth": int(__import__("os").environ.get("DEPTH","1")),
     "weights":{"prior":{k:round(v,6) for k,v in fit(d["train"],"prior",C).items()},
                "posterior":{k:round(v,6) for k,v in fit(d["train"],"post",C).items()}}}
cfg["qmodel"]=d.get("qmodel")
json.dump(cfg,open("submission/config.json","w"),indent=1)
print(json.dumps(cfg["weights"]["posterior"],indent=0)[:3000])
