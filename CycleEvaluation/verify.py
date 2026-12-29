"""Verify each model's saved out-of-sample scores and summarize a complete run."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import read, MODES, metrics, cutoff

root = Path(sys.argv[1])
df = pd.read_csv(root/"split_metrics.csv")
manifest = json.loads((root/"manifest.json").read_text())
models = set("RF RF_weight RF_round RF_under RF_smote RF_blocks XGB LGB Cat IF OCSVM LOF AE RF_delta LSTM".split())
assert len(df)==190 and not df.duplicated(["source","protocol","fold","model"]).any()
for mode in MODES:
    a = read(mode)
    assert a["lf"] == manifest[mode]["sha256_lf"], "Check CSV content and checkout line endings"
    for protocol in ["row","group","transfer"]:
        b = a if protocol!="transfer" else read(MODES[1-MODES.index(mode)])
        part = df[(df.source==mode)&(df.protocol==protocol)]
        seen = []
        for fold, rows in part.groupby("fold"):
            assert set(rows.model)==({"RF"} if protocol=="row" else models)
            data = np.load(root/f"{mode}_{protocol}_{fold}.npz")
            tr, va, te = [data[k] for k in ["train","val","test"]]
            seen.extend(te)
            source = np.r_[tr, va] if protocol=="transfer" else np.r_[tr, va, te]
            np.testing.assert_array_equal(np.sort(source), np.arange(len(a["y"])))
            if protocol!="row":
                groups = [set(a["g"][i]) for i in [tr, va, *([] if protocol=="transfer" else [te])]]
                assert sum(map(len, groups))==len(set.union(*groups))
            for r in rows.itertuples():
                assert (r.train,r.val,r.test)==(len(tr),len(va),len(te))
                assert r.test_pos==b["y"][te].sum()
                if r.model in ["AE","IF","OCSVM","LOF"]:
                    assert r.fit_pos==0 and r.fit_n==r.train-r.train_pos
                s = data[r.model]
                threshold = cutoff(a["y"][va], s[:len(va)])
                for k,value in metrics(b["y"][te],s[len(va):],threshold,b["e"][te]).items():
                    if protocol!="row" or k not in ["hits","segments"]:
                        np.testing.assert_allclose(getattr(r,k), value, atol=1e-9)
        np.testing.assert_array_equal(np.sort(seen), np.arange(len(b["y"])))
print("Verified all 190 evaluations")
summary = df.groupby(["source","protocol","model"]).agg(
    folds=("ap","size"), ap=("ap","mean"), ap_sd=("ap","std"), f1=("f1","mean"),
    f1_sd=("f1","std"), auc=("auc","mean"), recall=("recall","mean"),
    precision=("precision","mean"), fpr=("fpr","mean"), overlap=("overlap","mean"),
    hits=("hits","sum"), segments=("segments","sum")).reset_index()
summary.loc[summary.protocol=="row",["hits","segments"]] = np.nan
print(summary.round(4).to_string(index=False))
if (root/"split_summary.csv").exists():
    pd.testing.assert_frame_equal(pd.read_csv(root/"split_summary.csv"), summary)
else:
    summary.to_csv(root/"split_summary.csv", index=False)
