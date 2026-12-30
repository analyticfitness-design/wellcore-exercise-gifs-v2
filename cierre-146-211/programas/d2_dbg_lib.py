import sys,numpy as np
_a=sys.argv;sys.argv=['x','h','none']
src=open("d2_lib2.py").read().split("\nif __name__")[0]
exec(src)
from PIL import Image
cc,k,K=prep()
J=np.array(cc['J'],float)
def show(p):
    x=Image.fromarray(des(p));q=Image.new('RGBA',x.size,(225,222,215,255));q.alpha_composite(x);return q.convert('RGB')
L=[]
for phi in (0,45,74,90):
    r=float(np.clip(phi/170.,0,1));m=float(suav((r-.22)/.56))
    Jf=J*(1-m)+K['piv']*m
    tr=morf(K,m);a1=mov(G_['brazo'](cc,k,phi),tuple(Jf-J))
    L.append((show(tr),show(a1)))
g=Image.new('RGB',(560*4,752*2))
for i,(a,b) in enumerate(L):g.paste(a,(560*i,0));g.paste(b,(560*i,752))
g.resize((1400,940)).save('v/d2_dbg_lib.jpg',quality=90)
