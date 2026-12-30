import sys,numpy as np,cv2
q=sys.argv[1]
_a=sys.argv;sys.argv=['x',q,'none']
src=open("d2_lib%d.py"%(4 if q=="m" else 3)).read().split("\nif __name__")[0];exec(src)
cc,k,K=prep()
def piel(p):
    d=des(p);rgb=d[...,:3].astype(np.float32);al=d[...,3];r,g,b=rgb[...,0],rgb[...,1],rgb[...,2];sat=(r-g)/np.maximum(r,1)
    m=(al>250)&(sat>.15)&(sat<.6)&(r>60)&(g>b-5)
    lab=cv2.cvtColor(d[...,:3].copy(),cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab[m].mean(0),lab[m].std(0),int(m.sum())
for n in ('A','B','br','piernas'):
    print(n,*[np.round(x,1) for x in piel(K[n])[:2]],piel(K[n])[2])
