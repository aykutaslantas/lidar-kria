import numpy as np
from ptload import load_pt
def conv(x, w):                      # x (N,C,H,W), w (O,C,3,3), pad 1
    N,C,H,W=x.shape; xp=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
    cols=np.stack([xp[:,:,i:i+H,j:j+W] for i in range(3) for j in range(3)],2)   # N,C,9,H,W
    return np.einsum('bckhw,ock->bohw', cols, w.reshape(w.shape[0],C,9))
def bn(x,sd,p): return (x-sd[p+'.running_mean'][None,:,None,None])/np.sqrt(sd[p+'.running_var'][None,:,None,None]+1e-5)*sd[p+'.weight'][None,:,None,None]+sd[p+'.bias'][None,:,None,None]
def pool(x): N,C,H,W=x.shape; return x.reshape(N,C,H//2,2,W//2,2).max((3,5))
class Net:
    def __init__(s,path): s.sd=load_pt(path)
    def prob(s,X):
        sd=s.sd; x=X.astype(np.float32)
        for i,(c,b) in enumerate([(0,1),(4,5),(8,9),(12,13)]):
            x=np.maximum(bn(conv(x,sd[f'features.{c}.weight']),sd,f'features.{b}'),0)
            if i<3: x=pool(x)
        x=x.reshape(len(x),-1)
        x=np.maximum(x@sd['classifier.1.weight'].T+sd['classifier.1.bias'],0)
        z=x@sd['classifier.3.weight'].T+sd['classifier.3.bias']
        e=np.exp(z-z.max(1,keepdims=True)); return (e/e.sum(1,keepdims=True))[:,1]
