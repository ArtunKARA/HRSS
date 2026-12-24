"""Training-only sensitivity control for the high TabDDPM clipping rate."""
import tabular
from common import *
from sklearn.preprocessing import QuantileTransformer
tabular.STEPS=2048
def generate(x,y,g,count):
    transform=QuantileTransformer(n_quantiles=1000,output_distribution='normal',random_state=42)
    q=torch.tensor(transform.fit_transform(x.numpy()),dtype=torch.float32)
    z,loss,_=tabular.generate(q,y,g,count)
    return torch.tensor(transform.inverse_transform(z.numpy())),loss,dict(latent_tail=(z.abs()>5.2).float().mean().item())
if __name__=='__main__':
    run('TabQuantile',generate)
