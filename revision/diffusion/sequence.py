from common import *
import contextlib,io
sys.path.insert(0,str(UP/'Diffusion-TS'))
from Models.interpretable_diffusion.gaussian_diffusion import Diffusion_TS

def generate(x,y,g,count):
    length=16
    indices=np.lib.stride_tricks.sliding_window_view(np.arange(len(g)),length)
    keep=(g[indices[:,0]]==g[indices[:,-1]])&(y.numpy()[indices]==1).all(1)
    ix=indices[keep].copy()
    assert len(ix)>0 and (g[ix]==g[ix[:,0:1]]).all()
    series=x[ix]
    net=Diffusion_TS(seq_length=length,feature_size=18,n_layer_enc=1,n_layer_dec=1,d_model=32,
                     timesteps=64,sampling_timesteps=16,n_heads=4,mlp_hidden_times=2,
                     kernel_size=1,padding_size=0)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    losses=[]
    for _ in range(STEPS):
        opt.zero_grad()
        loss=net(series[torch.randint(len(ix),(BATCH,))])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        losses.append(loss.item())
    net.eval()
    with torch.no_grad(),contextlib.redirect_stderr(io.StringIO()):
        samples=net.generate_mts(batch_size=(count+length-1)//length)
    return samples,losses,dict(window_starts=ix[:,0])
if __name__=='__main__':
    run('DiffusionTS',generate)
