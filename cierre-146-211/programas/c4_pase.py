"""208 pase de hombros: puño + muñeca + trozo de antebrazo de una sola pieza, con el ancho igualado al brazo (sin muñón).
python3 c4_pase.py h|m [foto [t…]]"""
import sys,json,os,time
import numpy as np,cv2
exec(open('b5_208.py').read().split("if __name__")[0])
VER='c4c'

def suav(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def corrida(a,o,n,D0=0):
    """ancho y centro de la franja opaca que cruza el eje en el punto o (perpendicular n)."""
    ss=np.arange(-20,20.5,.5,np.float32);q=(o[None,:]+ss[:,None]*n[None,:]).astype(np.float32)
    v=cv2.remap(a.astype(np.float32),q[:,0:1],q[:,1:2],cv2.INTER_LINEAR)[:,0]>128
    if not v.any():return None
    R=[];i=0
    while i<len(v):
        if v[i]:
            j=i
            while j+1<len(v) and v[j+1]:j+=1
            R.append((ss[i],ss[j]));i=j+1
        else:i+=1
    a0,b0=min(R,key=lambda r:0 if r[0]<=D0<=r[1] else min(abs(r[0]-D0),abs(r[1]-D0)))
    return float(b0-a0+.5),float((a0+b0)/2)

def manos_fuente(c,M):
    """por mano: textura premultiplicada (puño+antebrazo de la rotación torácica), eje del antebrazo y ancho."""
    fr=carga(c['r'],0);perf=palo_base(c);fr2=sin_madera(c,fr,perf)
    i=c['base'] if c['base'] is not None else 18
    S=np.array(c['S'][0],float);T=manos(c,i,M)[0];u=T-S;u/=np.linalg.norm(u);W0=T-u*34
    g=carga(c['s'],i);a=(np.hypot(X-W0[0],Y-W0[1])<8)&(g[...,3]>230);ref=np.median(g[a][:,:3],axis=0)
    cx,cy=c['C'][0];z=fr[int(cy)+20:int(cy)+34,int(cx)-10:int(cx)+10];mio=np.median(z[z[...,3]>230][:,:3],axis=0)
    gan=np.clip(ref/np.maximum(mio,1),.75,1.25)
    L=[]
    for k in range(len(c['puno'])):
        x,y=c['C'][k];x0,y0=c['caja'][k]
        P=[(x0+(px-c['desf'][k])/8,y0+py/8) for px,py in c['puno'][k]]
        al=fr2[...,3]
        ax=[];yy=(34,56)
        xc=x
        for dy in (22,28,34,40,46,52,56):
            r=corrida(al,np.array((xc,y+dy),np.float32),np.array((1,0),np.float32))
            xc=xc+r[1];ax.append((xc,y+dy,r[0]))
        p34=np.array(ax[2][:2]);p56=np.array(ax[-1][:2]);av=(p56-p34)/np.linalg.norm(p56-p34)
        # antebrazo: franja alrededor del eje, desde el puño hacia abajo
        br=[(ax[0][0]-17,y+14),(ax[0][0]+17,y+14)]+[(q[0]+14,q[1]) for q in ax]+[(ax[-1][0]+14+av[0]*20,y+80),(ax[-1][0]-14+av[0]*20,y+80)]+[(q[0]-14,q[1]) for q in ax[::-1]]
        m=np.maximum(poli(P,.6)*np.clip((y+26-Y)/4,0,1),poli(br,.6))
        t=pre(fr2).astype(np.float32)*m[...,None]
        t[...,:3]=np.minimum(np.clip(t[...,:3]*gan,0,255),t[...,3:])
        O=p34-av*(p34[1]-y)/av[1]
        n=np.array((-av[1],av[0]))
        L.append(dict(t=t,O=O,a=av,n=n,sC=float((np.array((x,y))-O)@n),w=np.mean([q[2] for q in ax[2:6]]),C=np.array((x,y),float)))
    if len(L)==1:
        h=L[0];t=h['t'];cx=c['C'][0][0]+c['C'][1][0]
        t2=warp(t,[[-1,0,cx],[0,1,0]]);mx=lambda p:np.array((cx-p[0],p[1]));mv=lambda v:np.array((-v[0],v[1]))
        a2=mv(h['a']);n2=np.array((-a2[1],a2[0]));O2=mx(h['O']);C2=mx(h['C'])
        L.append(dict(t=t2,O=O2,a=a2,n=n2,sC=float((C2-O2)@n2),w=h['w'],C=C2))
    return L

def pieza(h,D,u,signo,wa,oa):
    """puño rígido con su antebrazo sobre el eje del brazo (D-S), con el ancho del brazo (wa) donde se une."""
    n=np.array((-u[1],u[0]))
    t=(X-D[0])*u[0]+(Y-D[1])*u[1];s=(X-D[0])*n[0]+(Y-D[1])*n[1]
    k=suav((t-16)/22);f=1+(wa/h['w']-1)*k
    ss=signo*(s-oa*k)/f
    mx=(h['O'][0]+h['a'][0]*t+h['n'][0]*ss).astype(np.float32)
    my=(h['O'][1]+h['a'][1]*t+h['n'][1]*ss).astype(np.float32)
    z=cv2.remap(h['t'],mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).clip(0,255)
    z*=np.clip((27+t)/2,0,1)[...,None]*np.clip((30-np.abs(s))/2,0,1)[...,None]
    return z,t,s

def cuadro4(c,q,M,PS,H_,perf,fib,th,v,br=0.):
    D=destino(c,th)
    obj=np.mean([psi(c['S'][k],D[k]) for k in range(2)])
    if obj<c['rigido']:
        g=brazos_rigidos(c,M,D)
        P0=[(232,232),(340,232),(285,225),(250,300),(320,300),(60,60),(500,60),(60,700),(500,700),(285,120),(285,450)]
        if abs(br)>.05:g=deforma(g,P0,[(x,y-br) if 180<=y<=250 else (x,y) for x,y in P0])
    else:
        i=min(PS,key=lambda j:abs(PS[j]-obj));g=mueve(c,i,M,D,br)
    if obj>=c['rigido']:g=mano_fuera(g,c,D)
    if q in PECHO:
        m=sum(poli(p,4) for p in PECHO[q]);g=enciende(g,np.clip(m,0,1),fib,.3+.5*v,.75)
    F=[];G=[]
    for k in range(2):
        S=np.array(c['S'][k],float);ua=S-D[k];ua/=np.linalg.norm(ua);na=np.array((-ua[1],ua[0]))
        h=H_[k]
        r=None
        for tt in (40,44,36,48):
            r=corrida(g[...,3],(D[k]+ua*tt).astype(np.float32),na.astype(np.float32))
            if r:break
        wa,oa=r if r else (h['w'],0.)
        wa=float(np.clip(wa,h['w']*.6,h['w']*1.2));oa=float(np.clip(oa,-7,7))
        signo=1. if ua[1]>=0 else -1.
        z,t,s=pieza(h,D[k],ua,signo,wa,oa)
        kk=suav((t-30)/13)[...,None]
        ar=s-oa
        win=((np.abs(ar)<22)&(t>-4)&(t<56))[...,None]
        fino=np.clip((wa/2+2.2-np.abs(ar))/2,0,1);angosta=(1-(1-fino)*suav((56-t)/10))[...,None]   # fuera el filo viejo de la mano
        zs=(z*(1-kk)).astype(np.float32)
        g=np.where(win,g*angosta*kk+zs,sobre(zs,g)).astype(np.float32)
        g[...,3]=np.minimum(g[...,3],255)
        F.append((z*np.clip((23-t)/6,0,1)[...,None]).astype(np.float32))
        tC=float((h['C']-h['O'])@h['a']);sC=float((h['C']-h['O'])@h['n'])
        G.append(D[k]+ua*tC+na*signo*sC)          # por aquí pasa el palo: el centro del puño
    u=G[1]-G[0];u/=np.linalg.norm(u)
    st=palo(perf,G[0]-u*28,G[1]+u*28)
    if th<=180:o=junta(g,st,F[0],F[1])
    else:o=junta(st,g,F[0],F[1])
    return mov(o,(0,c['dy']))

def go4(q,foto=None):
    c=CFG[q];M=json.load(open(f"v/b5_208_{c['s']}.json"))
    PS={i:np.mean([psi(c['S'][k],manos(c,i,M)[k]) for k in range(2)]) for i in c['cuadros']}
    perf=palo_base(c);H_=manos_fuente(c,M);fib=musculo.fibras((H,W),10,5,1.6,24)
    n=108
    if foto is not None:
        for j,i in enumerate(foto):
            Image.fromarray(fin(cuadro4(c,q,M,PS,H_,perf,fib,*plan(i,n),br=1.3*np.sin(2*np.pi*3*i/n)))).save(f'v/c4_pase_{q}_{j}.png')
        return
    t0=time.time();L=[]
    os.makedirs('v/c4_tmp',exist_ok=True)
    for i in range(n):
        r=f'v/c4_tmp/pase{q}_{VER}_{i}.npy'
        if os.path.exists(r):L.append(np.load(r));continue
        if time.time()-t0>45:print('falta, correr otra vez; voy en',i);return
        o=fin(cuadro4(c,q,M,PS,H_,perf,fib,*plan(i,n),br=1.3*np.sin(2*np.pi*3*i/n)));np.save(r,o);L.append(o)
    if time.time()-t0>25:print('cuadros listos, correr otra vez');return
    guardar(np.stack(L),[42,42,41]*(n//3),f"rN/{c['n']+('' if q=='h' else '-mujer')}.webp",90);print('ok')
from PIL import Image
if __name__=='__main__':go4(sys.argv[1],[int(x) for x in sys.argv[3:]] if len(sys.argv)>2 else None)
