from common import *
import contextlib,io
sys.path.insert(0,str(UP/'tab-ddpm'))
if not hasattr(torch.jit,"script"): torch.jit.script=lambda fn:fn
from tab_ddpm import MLPDiffusion,GaussianMultinomialDiffusion

def generate(x,y,g,count):
    net=MLPDiffusion(18,2,True,dict(d_layers=[256,256,256],dropout=0.),dim_t=128)
    model=GaussianMultinomialDiffusion(np.array([0]),18,net,num_timesteps=64)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    losses=[]
    for _ in range(STEPS):
        ix=torch.randint(len(y),(BATCH,))
        opt.zero_grad()
        loss=sum(model.mixed_loss(x[ix],{'y':y[ix]}))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    with torch.no_grad(),contextlib.redirect_stdout(io.StringIO()):
        sample,condition=model.sample(count,torch.tensor([0.,1.]))
    assert (condition['y']==1).all()
    return sample,losses,{}
if __name__=='__main__':
    run('TabDDPM_run',generate)


