import numpy as np, torch, torch.nn as nn
class Net(nn.Module):
    def __init__(s,h=128,n=176):
        super().__init__(); s.inp=nn.Sequential(nn.Dropout(0.2),nn.Linear(n,h)); s.g=nn.GRU(h,h,2,batch_first=True,dropout=0.2); s.o=nn.Linear(h,7)
    def forward(s,x,h0=None):
        y,h=s.g(torch.relu(s.inp(x)),h0); return s.o(y),h
def norm_stats(calib):
    mu=calib.mean(0); sd=calib.std(0)+0.05
    return mu.astype(np.float32),sd.astype(np.float32)
def normalize(s,mu,sd,dead=None):
    x=np.clip((s-mu)/sd,-6,6).astype(np.float32)
    if dead is not None: x[:,dead]=0
    return x
