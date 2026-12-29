"""Run from repository root. Never writes to the legacy results."""
import hashlib
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MODES = ("standard", "optimized")


def read(mode):
    path = REPO_ROOT / "Data" / f"HRSS_anomalous_{mode}.csv"
    d = pd.read_csv(path)
    assert d.shape[1] == 20 and list(d.columns[:2]) == ["Timestamp", "Labels"]
    assert np.isfinite(d.values).all() and set(d.Labels) == {0, 1}
    g = d.Timestamp.diff().lt(0).cumsum()
    assert d.Timestamp[g.ne(g.shift())].eq(0).all()
    e = (g.ne(g.shift()) | d.Labels.ne(d.Labels.shift())).cumsum()
    return dict(x=d.iloc[:, 2:].values.astype(float), y=d.Labels.values.astype(int),
                t=d.Timestamp.values, g=g.values, e=e.values,
                sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                lf=hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest())


def partitions(a, random):
    splitter = (StratifiedKFold(5, shuffle=True, random_state=SEED) if random
                else GroupKFold(5, shuffle=True, random_state=SEED))
    folds = [test for _, test in splitter.split(a["x"], a["y"], None if random else a["g"])]
    for i, test in enumerate(folds):
        val = folds[(i+1) % 5]
        train = np.setdiff1d(np.arange(len(a["y"])), np.r_[test, val])
        yield train, val, test


def cutoff(y, scores):
    p, r, t = m.precision_recall_curve(y, scores)
    return t[np.argmax((2*p*r / np.maximum(p+r, 1e-15))[:-1])]


def metrics(y, scores, threshold, events):
    pred = scores >= threshold
    tn, fp, fn, tp = m.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(ap=m.average_precision_score(y, scores), auc=m.roc_auc_score(y, scores),
                precision=m.precision_score(y, pred, zero_division=0), recall=m.recall_score(y, pred),
                f1=m.f1_score(y, pred), accuracy=(tp+tn)/len(y), tn=tn, fp=fp, fn=fn, tp=tp,
                fpr=fp/(fp+tn), threshold=threshold,
                segments=len(np.unique(events[y==1])), hits=len(np.unique(events[(y==1)&pred])))


def augment(x, y, events, method):
    rng = np.random.default_rng(SEED)
    pos = x[y == 1]
    ids = events[y == 1]
    count = len(x)-2*len(pos)
    if method == "under":
        keep = np.r_[np.flatnonzero(y), rng.choice(np.flatnonzero(y==0), len(pos), replace=False)]
        return x[keep], y[keep], {}
    if method == "smote":
        neighbors = NearestNeighbors(n_neighbors=5).fit(pos).kneighbors(return_distance=False)
        i = rng.integers(len(pos), size=count)
        j = neighbors[i, rng.integers(5, size=count)]
        new = pos[i] + rng.random((count, 1))*(pos[j]-pos[i])
        info = dict(cross_segment=np.mean(ids[i]!=ids[j]))
    else:
        assert method == "blocks"
        blocks = [pos[ids==i] for i in np.unique(ids)]
        chosen, size = [], 0
        while size < count:
            b = blocks[rng.integers(len(blocks))]
            chosen.append(b)
            size += len(b)
        new = np.vstack(chosen)[:count]
        info = {}
    def states(z):
        return (z[:, 1::3]!=0).astype(int) @ (2**np.arange(6))
    info.update(added=count, fractional=np.any(np.abs(new-new.round())>1e-8, axis=1).mean(),
                unseen_power_mask=(~np.isin(states(new), states(x))).mean())
    return np.vstack([x, new]), np.r_[y, np.ones(count, int)], info


def fit(name, x, y, z):
    if name.startswith("RF"):
        clf = RandomForestClassifier(n_estimators=100, n_jobs=3, random_state=SEED,
                                     class_weight="balanced" if name=="RF_weight" else None)
    elif name == "XGB":
        from xgboost import XGBClassifier
        clf = XGBClassifier(n_estimators=100, random_state=SEED, n_jobs=2)
    elif name == "LGB":
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(n_estimators=100, random_state=SEED, n_jobs=2, verbosity=-1)
        x, z = pd.DataFrame(x), pd.DataFrame(z)
    elif name == "Cat":
        from catboost import CatBoostClassifier
        clf = CatBoostClassifier(iterations=100, random_seed=SEED, thread_count=2,
                                 verbose=False, allow_writing_files=False)
    else:
        normal = x[y==0]
        scaler = StandardScaler().fit(normal)
        u, v = scaler.transform(normal), scaler.transform(z)
        if name == "AE":
            ae = MLPRegressor(hidden_layer_sizes=(16, 4, 16), random_state=SEED,
                              max_iter=1000, early_stopping=True).fit(u, u)
            return ((ae.predict(v)-v)**2).mean(axis=1)
        detector = {"IF": IsolationForest(random_state=SEED),
                    "OCSVM": OneClassSVM(nu=.05),
                    "LOF": LocalOutlierFactor(novelty=True)}[name]
        return -detector.fit(u).score_samples(v)
    return clf.fit(x, y).predict_proba(z)[:, 1]



def history(data, ix):
    g, x = data["g"], data["x"]
    starts = np.flatnonzero(np.r_[True, np.diff(g)!=0])
    cols = [x[ix]]
    for lag in [1, 4, 15]:
        prev = np.maximum(ix-lag, starts[g[ix]])
        assert np.isin(prev, ix).all()
        cols.append(x[ix]-x[prev])
    return np.hstack(cols)


def run(out, names):
    out.mkdir(exist_ok=False)
    results, segments, manifest = [], [], {}
    for mode in MODES:
        a = read(mode)
        other = read(MODES[1-MODES.index(mode)])
        frac = np.any(a["x"]!=a["x"].round(), axis=1)
        manifest[mode] = dict(sha256=a["sha"], sha256_lf=a["lf"], rows=len(frac), positives=int(a["y"].sum()),
                              groups=int(a["g"].max()+1), fractional=int(frac.sum()),
                              fractional_positive=int(a["y"][frac].sum()))
        for event in np.unique(a["e"][a["y"]==1]):
            ix = np.flatnonzero(a["e"]==event)
            times = a["t"][ix]
            segments.append(dict(mode=mode, group=a["g"][ix[0]], first=ix[0], last=ix[-1],
                                 start=times[0], end=times[-1], span=times[-1]-times[0]))
        for protocol in ("group", "transfer", "row"):
            if protocol=="row" and "RF" not in names:
                continue
            for fold, (tr, va, te) in enumerate(partitions(a, protocol=="row")):
                b = a
                if protocol=="transfer":
                    if fold:
                        break
                    tr = np.sort(np.r_[tr, te])
                    b = other
                    te = np.arange(len(b["y"]))
                x, y = a["x"][tr], a["y"][tr]
                v, t = a["y"][va], b["y"][te]
                z = np.vstack((a["x"][va], b["x"][te]))
                train_rows = set(map(tuple, x))
                overlap = np.mean([tuple(row) in train_rows for row in b["x"][te]])
                key = f"{mode}_{protocol}_{fold}"
                print(key, flush=True)
                trace = dict(train=tr, val=va, test=te)
                for name in (["RF"] if protocol=="row" else names):
                    u, w, info = x, y, {}
                    if name in ("RF_smote", "RF_blocks", "RF_under"):
                        u, w, info = augment(x, y, a["e"][tr], name[3:])
                    if name=="RF_delta":
                        scores = fit(name, history(a, tr), y, np.vstack([history(a, va), history(b, te)]))
                    elif name=="LSTM":
                        from temporal import predict
                        scores = predict(a, b, tr, va, te)
                    elif name=="RF_round":
                        scores = fit(name, x.round(), y, z.round())
                    else:
                        scores = fit(name, u, w, z)
                    assert np.isfinite(scores).all()
                    trace[name] = scores
                    threshold = cutoff(v, scores[:len(v)])
                    stats = metrics(t, scores[len(v):], threshold, b["e"][te])
                    if protocol=="row":
                        stats.update(segments=None, hits=None)
                    normal_only = name in ["AE", "IF", "OCSVM", "LOF"]
                    results.append(dict(source=mode, protocol=protocol, fold=fold, model=name,
                                        train=len(y), train_pos=y.sum(), val=len(v), val_pos=v.sum(),
                                        test=len(t), test_pos=t.sum(), overlap=overlap,
                                        fit_n=int((w==0).sum()) if normal_only else len(w),
                                        fit_pos=0 if normal_only else w.sum(), **stats, **info))
                np.savez_compressed(out/f"{key}.npz", **trace)
                pd.DataFrame(results).to_csv(out/"split_metrics.csv", index=False)
    pd.DataFrame(segments).to_csv(out/"split_segments.csv", index=False)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]), sys.argv[2:] or
        "RF RF_weight RF_round RF_under RF_smote RF_blocks XGB LGB Cat IF OCSVM LOF AE RF_delta LSTM".split())
