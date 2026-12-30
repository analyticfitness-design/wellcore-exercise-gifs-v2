import sys;sys.argv=['x','m','no']
exec(open('/home/user/w/b1_148.py').read())
from PIL import Image
C=f.C
for k in (12,0):
    bl,el,br,er=C['K'][k];o=np.maximum(tubo(H,W,[el,bl],19),tubo(H,W,[er,br],19))
    print(k,o[251,299],des(f.F[k])[251,299],des(f.F[k])[249:254:2,297:302:2,:].reshape(-1,4)[:4].tolist())
print(4,des(f.F[4])[251,299])
a=des(f.cuadro(4,.34+.6*4/12));print(a[251,299],a[245:258:4,295:304:4].reshape(-1,4).tolist())
x=Image.fromarray(a).crop((270,225,340,295)).resize((420,420),0);q=Image.new('RGBA',x.size,(255,0,255,255));q.alpha_composite(x);q.convert('RGB').save('v/b1_148pz.jpg')
for k in (0,2,4,6,8,10,12):
    d=des(f.F[k]).astype(int)
    r=d[244:260,292:306]
    ref=des(f.F[4]).astype(int)
    ring=(np.hypot(X-307,Y-273)>25)&(np.hypot(X-307,Y-273)<40)&(Y<265)&(ref[...,3]>200)&(d[...,3]>200)
    print(k,r.reshape(-1,4).mean(0).round(),np.abs(d[ring][:,:3]-ref[ring][:,:3]).mean().round(1))
