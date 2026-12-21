from common_np import *
from train_cost import score,Network,ARCHS,torch
torch.set_num_threads(2)
out=DEST/'transfer'
out.mkdir(exist_ok=False)
for m in MODES:
    a,n=read(m),normal(m)
    name,tr,va,te=next(plan(a))
    assert name=='block4'
    ref=training(a,n,tr)
    raw=n['x'][np.isin(n['g'],a['g'][tr])]
    models=[]
    for arch,states in zip(ARCHS,torch.load(WORK/'scores'/f'{m}.pt',map_location='cpu',weights_only=True)):
        bank={}
        for j,state in states.items():
            net=Network(arch,35)
            net.load_state_dict(state)
            bank[j]=net.eval()
        models.append(bank)
    for part,chunk in enumerate(np.array_split(np.unique(a['g'][te]),4)):
        u,h,_=loaded_series(n,chunk,raw,SEED_NP+part)
        np.savez_compressed(out/f'{m}_{part}.npz',pred=score(u,h,ref,models))
