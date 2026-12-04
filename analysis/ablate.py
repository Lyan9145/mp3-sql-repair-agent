"""Write ablation configs derived from submission/config.json into /tmp/abl/."""
import json, copy, os
base = json.load(open("submission/config.json")); os.makedirs("/tmp/abl", exist_ok=True)
hand = {"bias": 0.0, "m1": 3.0, "m05": 1.5, "m0": -3.0, "err": -1.0, "votes": 1.0, "is_hint": 0.5, "mut": -0.3, "mut2": -0.3, "tag_aligned": 0.2}
variants = {"full": {}, "no_value_link": {"value_link": False}, "no_mutation": {"depth": 0},
            "no_align": {"align": False}, "no_derive_verify": {"derive": False, "verify": False},
            "lazy_schema": {"always_schema": False},
            "hand_ranker": {"weights": {"prior": {k: v for k, v in hand.items() if not k.startswith("m")} | {"mut": -0.3}, "posterior": hand}}}
for name, change in variants.items():
    cfg = copy.deepcopy(base); cfg.update(change)
    json.dump(cfg, open(f"/tmp/abl/{name}.json", "w"))
print(" ".join(variants))
