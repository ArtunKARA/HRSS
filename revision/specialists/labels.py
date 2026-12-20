"""Forensic audit using exact decimal CSV values. Not imported by any model."""
from decimal import Decimal
from pathlib import Path
import csv
import sys


def groups(path):
    runs=[]
    with path.open(newline="",encoding="utf-8-sig") as f:
        reader=csv.reader(f)
        assert next(reader)[:2]==["Timestamp","Labels"]
        for row in reader:
            t,y,*x=map(Decimal,row)
            if not runs or t<runs[-1][-1][0]:
                assert t==0
                runs.append([])
            runs[-1].append((t,int(y),tuple(x)))
    return runs


def main(out):
    rows=[]
    for mode in ("standard","optimized"):
        normal,anomaly=[groups(Path(f"Data/HRSS_{kind}_{mode}.csv")) for kind in ("normal","anomalous")]
        assert len(normal)==len(anomaly)
        for i,(ref,obs) in enumerate(zip(normal,anomaly)):
            y=[r[1] for r in obs]
            d=[int(j>=len(ref) or (r[0],r[2])!=(ref[j][0],ref[j][2])) for j,r in enumerate(obs)]
            x=[int(j>=len(ref) or r[2]!=ref[j][2]) for j,r in enumerate(obs)]
            def errors(seq):
                return sum(a!=b for a,b in zip(seq,y,strict=True))
            rows.append(dict(mode=mode,group=i,n=len(y),positive=sum(y),same_row=errors(d),
                             prior_sensor=errors([0]+x[:-1]),prior_all=errors([0]+d[:-1])))
        subset=[r for r in rows if r["mode"]==mode]
        print(mode,{k:sum(r[k] for r in subset) for k in list(rows[0])[2:]})
    with out.open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
