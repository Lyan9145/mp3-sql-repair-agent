"""Run the agent on one task with official tools and show pool + prior/posterior scores."""
import sys, json; sys.path.insert(0,"submission")
from mp3_sql.common import load_bank
from mp3_sql.environment import Tools, Episode
from submission import create_agent
from repair_agent.features import featurize, score
split, needle = sys.argv[1], sys.argv[2]
rows, manifest, folder = load_bank(split)
tools = Tools(folder, manifest)
row = [r for r in rows if needle.lower() in r["question"].lower()][0]
agent = create_agent("submission/config.json"); ep = Episode(row, tools)
while ep.submitted is None:
    a = agent.act(ep.observation()); ep.step(a)
    print(">>", a["tool"], a.get("sql","")[:140].replace("\n"," "))
task={"question":row["question"],"example":row["example"],"ordered":row["ordered"]}
for it in sorted(agent.items, key=lambda it:-score(featurize(it,task,agent.items),agent.posterior)):
    print("%+.2f prior=%+.2f m=%s %s %s"%(score(featurize(it,task,agent.items),agent.posterior), score(featurize(dict(it,match=None,key=None),task,agent.items),agent.prior), it.get("match"), sorted(it["tags"]), it["sql"][:150].replace("\n"," ")))
