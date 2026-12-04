"""Label-free diagnostic: how often no executed candidate matches the public example."""
import sys, json; sys.path.insert(0,"submission")
from repair_agent.features import compare
for path in sys.argv[1:]:
    doc=json.load(open(path)); rows={json.loads(l)["id"]:json.loads(l) for l in open(f"mp3_sql/data/{doc['split']}.jsonl")}
    none=half=0; ids=[]
    for p in doc["predictions"]:
        r=rows[p["id"]]
        ms=[compare(e["observation"],r["example"],r["ordered"]) for e in p["trace"] if e["tool"]=="execute"]
        if max(ms,default=0)==0: none+=1; ids.append(p["id"])
        elif max(ms)==0.5: half+=1
    print(path, "n",len(doc["predictions"]),"no-match",none,"only-0.5",half)
    if len(sys.argv)>1 and "test" in path: json.dump(ids,open("/tmp/nomatch_test.json","w"))
