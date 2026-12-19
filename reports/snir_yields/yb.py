"""Replay both RF settings from the 1S,3R report."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

root = Path(__file__).resolve().parent
data = root / "yb"
focus = "L175A/M245A"
expected = {("base",70):(21.68,20,36), ("base",75):(22.06,15,30),
            ("tuned",70):(22.57,5,10), ("tuned",75):(23.49,2,6)}

def identity(name):
    return tuple(sorted(name.split("/")))

def main():
    roster = pd.read_csv(data/"roster.csv")
    assert roster.Mutations.map(identity).nunique() == len(roster) == 171
    results = []
    for n in (70,75):
        train = pd.read_csv(data/f"train{n}.csv",float_precision="round_trip")
        z = np.load(data/f"features{n}.npz")
        np.testing.assert_array_equal(z["names"],train.Mutations)
        seen = set(train.Mutations.map(identity))
        assert len(seen)==n and identity(focus) not in seen
        for name,params in [("base",json.loads((root/"params.json").read_text())["rf"]),
                            ("tuned",json.loads((data/"tuned.json").read_text()))]:
            model = RandomForestRegressor(**params)
            model.fit(z["x"],train[["Y_A","Y_B","Y_C_plus_D"]].values)
            pool = roster.assign(Y_B=model.predict(z["q"])[:,1])
            pool = pool[~pool.Mutations.map(identity).isin(seen)]
            for sites,size in [(7,127),(9,163)]:
                t = pool if sites==9 else pool[~pool.site.isin(["T123","L225"])]
                t = t.sort_values(["Y_B","Mutations"],ascending=[False,True]).copy()
                t["rank"] = t.Y_B.rank(method="min",ascending=False).astype(int)
                t["holdout"] = t.Mutations.eq(focus)
                row, = t[t.holdout].itertuples()
                target = expected[name,n]
                assert len(t)==size and row.rank==target[1 if sites==7 else 2]
                assert round(row.Y_B,2)==target[0]
                print(name,n,size,row.rank,row.Y_B)
                results.append(t.assign(model=name,training=n,sites=sites))
    pd.concat(results).to_csv(root/"generated_yb.csv",index=False)

if __name__=="__main__":
    main()
