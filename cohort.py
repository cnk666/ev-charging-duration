"""Reproduce the ID=0 contrast without changing the locked 44-feature model."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "LightGBM_811_C"))


def load_config(path):
    try:
        cfg = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取模型配置 {path}") from exc
    if cfg.get("rounds") != 542 or len(cfg.get("features", [])) != 44:
        raise ValueError("模型版本不符，请核对 selected.json")
    return cfg


class CohortExperiment:
    def __init__(self, cfg):
        self.cols = cfg["features"]
        self.params = cfg["params"]
        self.rounds = cfg["rounds"]

    def matrix(self, frame, shared):
        x = frame[self.cols].copy()
        if not shared:
            cols = x.filter(regex="^usr").columns
            assert len(cols) == 20
            x.loc[frame.UserID == 0, cols] = np.nan
        return x

    def predict(self, train, test, shared):
        import lightgbm as lgb
        if train.End.max() >= test.Start.min():
            raise ValueError("训练标签跨越预测起点")
        x = self.matrix(train, shared)
        z = self.matrix(test, shared)
        data = lgb.Dataset(x, label=train.y, categorical_feature=["loc"])
        model = lgb.train(self.params, data, self.rounds)
        return model.predict(z, num_threads=5)


def main():
    cfg = load_config(ROOT / "LightGBM_811_C" / "selected.json")
    import common as c
    assert cfg["features"] == c.features
    experiment = CohortExperiment(cfg)
    a, b = c.prepare()
    months = c.later.Start.dt.to_period("M").dt.to_timestamp()
    extra = pd.concat([c.make(g, c.tr[c.tr.End < m]) for m,g in c.later.groupby(months)])
    fit = pd.concat([a,b,extra]).sort_values("row")
    test = c.make(c.te,c.d[c.d.End < c.t2])
    folder = ROOT / "零号用户处理依据"
    saved = pd.read_csv(folder / "comparison.csv")
    records = []
    for split, train, batch in [("validation",a,b), ("test",fit,test)]:
        estimates = batch[["row", "y", "known", "ChargerID"]].copy()
        for name, shared in [("A",False), ("fill20",True)]:
            estimates[name] = experiment.predict(train, batch, shared)
            for group, sub in [("all",estimates),("ID0",estimates[estimates.known == 0])]:
                err = (sub[name]-sub.y).abs()
                ref = saved[(saved.split==split)&(saved.group==group)&(saved.model==name)].iloc[0]
                hits = (err<=30+1e-8).sum()
                assert abs(ref.mae-err.mean())<1e-5 and ref.hit30==hits
                records.append([split,group,name,len(err),err.mean(),hits])
        locked = pd.read_csv(c.P / (split+"_predictions.csv"))
        np.testing.assert_array_equal(estimates.row,locked.row)
        np.testing.assert_allclose(estimates.fill20,locked.C,rtol=0,atol=1e-8)
        if split=="test":
            q = estimates[estimates.known==0]
            gain = (q.A-q.y).abs()-(q.fill20-q.y).abs()
            g = gain.groupby(q.ChargerID).agg(["sum","size"]).to_numpy()
            rng = np.random.default_rng(c.seed)
            totals = np.vstack([g[rng.integers(len(g),size=(100,len(g)))].sum(1) for _ in range(30)])
            print("ID0",len(g),gain.mean(),np.quantile(totals[:,0]/totals[:,1],[.025,.975]))
    result = pd.DataFrame(records,columns=["split","group","model","n","mae","hit30"])
    result.to_csv(folder / "recheck.csv",index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
