"""Підбір ваг евристики Scoring на навчальних послідовностях (seed 1–10).
Запуск із кореня репозиторію: python3 src/tune.py"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import itertools, json, numpy as np, table_sim as ts
res = {}
grid = list(itertools.product([0.25, 0.5, 1, 2, 4], [0, 0.5, 1, 2, 4]))
data = {(h, p, s): (ts.make_hall(h), None) for h in 'SML' for p in ['0.6','0.9','1.2'] for s in range(1, 11)}
inst = {}
for (h, p, s) in data:
    t = ts.make_hall(h); inst[(h, p, s)] = (t, ts.gen_requests(t, p, 'A', s))
for w1, w2 in grid:
    vals = []
    for (h, p, s), (t, r) in inst.items():
        o = ts.run_online(ts.Scoring, t, r, w=(w1, w2, 0.2))
        vals.append(o['served'] / o['guests'])
    res[(w1, w2)] = np.mean(vals)
best = sorted(res.items(), key=lambda kv: -kv[1])
for k, v in best[:8]: print(k, round(v, 4))
print('w2=0 best', max((v, k) for k, v in res.items() if k[1] == 0))
json.dump({f"{k[0]},{k[1]}": v for k, v in res.items()}, open('tuning.json', 'w'))
