"""Use DGOT upstream networks and posterior, with a fixed training budget."""
from common import *
from types import SimpleNamespace
sys.path.insert(0,str(UP/'DGOT'))
from models.Generator import Unet
from models.DC_Discriminator import discriminator
from models.GaussionDiffusion import Diffusion_Coefficients,Posterior_Coefficients,q_sample_pairs,sample_posterior
import torch.nn.functional as F

def generate(x,y,g,count):
    args=SimpleNamespace(num_timesteps=4,beta_min=.1,beta_max=20.,use_geometric=False)
    G=Unet(in_ch=1,out_ch=1,init_dim=18,nz=52,init_ch=16,ch_mult=[1,2,2],resnet_block_groups=4).to(x.device)
    D=discriminator(nc=2,ndf=32,init_ch=16,time_dime=32,act=torch.nn.LeakyReLU(.2),out_class=2).to(x.device)
    go=torch.optim.RMSprop(G.parameters(),lr=.005,alpha=.9,capturable=True)
    do=torch.optim.RMSprop(D.parameters(),lr=.002,alpha=.8,capturable=True)
    c=Diffusion_Coefficients(args,x.device)
    c.a_s_cum=torch.cumprod(c.a_s,0)
    c.sigmas_cum=torch.sqrt(1-c.a_s_cum**2)
    post=Posterior_Coefficients(args,x.device)
    weights=1/(1+torch.log1p(post.alphas_cumprod/(1-post.alphas_cumprod)))
    def sample(noisy,t,label):
        cond=torch.cat([torch.randn(len(label),50,device=x.device),F.one_hot(label,2).float()],1)
        return sample_posterior(post,G(noisy,t,cond),noisy,t)
    losses=[]
    def step():
        ix=torch.randint(len(y),(BATCH,),device=x.device)
        label=y[ix]
        def objective(current,target):
            logits,real=D(current,t,noisy)
            ce=-F.one_hot(label,2)*torch.log(F.softmax(logits,1)+1e-10)
            loss=(weights[t,None]*ce+F.softplus(target*real)).mean()
            return loss,real
        D.requires_grad_(True)
        do.zero_grad()
        t=torch.randint(4,(BATCH,),device=x.device)
        clean,noisy=q_sample_pairs(c,x[ix,None,:],t)
        clean.requires_grad_()
        real,score=objective(clean,-1)
        grad=torch.autograd.grad(score.sum(),clean,create_graph=True)[0]
        fake,_=objective(sample(noisy,t,label).detach(),1)
        dl=real+fake+.025*grad.square().flatten(1).sum(1).mean()
        dl.backward()
        do.step()
        D.requires_grad_(False)
        go.zero_grad()
        t=torch.randint(4,(BATCH,),device=x.device)
        _,noisy=q_sample_pairs(c,x[ix,None,:],t)
        gl,_=objective(sample(noisy,t,label),-1)
        gl.backward()
        go.step()
        return torch.stack([gl.detach(),dl.detach()])
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(8): losses.append(step())
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            pair=step()
        for _ in range(STEPS-8):
            graph.replay()
            losses.append(pair.clone())
    torch.cuda.current_stream().wait_stream(stream)
    G.eval()
    with torch.no_grad():
        batches=[]
        for z in torch.randn(count,1,18,device=x.device).split(512):
            for step in reversed(range(4)):
                z=sample(z,torch.full((len(z),),step,device=x.device),torch.ones(len(z),device=x.device,dtype=torch.long))
            batches.append(z[:,0])
    return torch.cat(batches),torch.stack(losses).cpu().numpy(),{}

