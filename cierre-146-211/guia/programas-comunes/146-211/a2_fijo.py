"""Equipo fijo bajo todos los cuadros. python3 a2_fijo.py patada|hammer [foto]"""
import sys
from a2_lib import *
H,W=752,560;Y,X=np.mgrid[:H,:W].astype(np.float32)
def rect(P,s=.5):
    m=np.zeros((H,W),np.uint8)
    for q in P:cv2.fillPoly(m,[np.round(np.array(q,float)*16).astype(np.int32)],255,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),s)
def carga(n):
    F=verde(leer('g/'+n+'.webp')[0]);o=[]
    for f in F[:17]:
        p=a560(orilla.orilla(f.copy()));z=np.zeros((H,W,4),np.float32);h=min(H,p.shape[0]);z[:h]=p[:h];o.append(z)
    return o
def logo(p,x,y,r,col=(26,26,28)):
    q=p[int(y-r):int(y+r),int(x-r):int(x+r)];d=q[...,:3];m=((d.max(-1)-d.min(-1)<40)&(d.max(-1)>58)&(q[...,3]>150)).astype(np.uint8);m=cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.7)[...,None];q[...,:3]=d*(1-m)+np.float32(col)*m
_f=[None]
def marg(g):g=g.copy();g[:,-3:]=0;g[:,:2]=0;return g
def brillo(g,poly,l,inc=15):
    from musculo import fibras,encender
    from reparar import rojez
    if _f[0] is None:_f[0]=fibras((H,W),inc)
    pi=cv2.GaussianBlur((g[...,0]-g[...,2]>25).astype(np.float32),(0,0),1.);R=rojez(des(g));m=pol(H,W,[poly],3)*pi;l=max(0,l-1.*(R*m).sum()/max(m.sum(),1))
    if l<.03:return g
    g=np.clip(encender((g/255.).astype(np.float32),[(m*(1-.8*R),_f[0],.85)],l),0,1)*255;g[...,:3]=np.minimum(g[...,:3],g[...,3:]);return g
def patada():
    G=carga('patada-de-triceps-con-mancuerna');c=lambda P:[(x/1.489,y/1.489+67.2) for x,y in P]
    B=[c([(28,512),(40,503),(700,503),(711,515),(711,545),(704,571),(688,571),(684,559),(80,559),(52,571),(39,569),(37,545),(29,540)]),c([(57,555),(84,555),(84,686),(103,687),(107,713),(78,735),(76,759),(28,759),(28,735),(57,705)]),c([(655,555),(684,555),(684,706),(707,735),(709,767),(660,767),(658,738),(637,712),(639,690),(655,689)])]
    best=np.zeros((H,W,4),np.float32);a=np.zeros((H,W))-1
    for i in range(0,9):
        q=G[i];L=(q[...,:3].max(-1)*255/np.maximum(q[...,3],1));ok=np.where((sat(q)<22),q[...,3],0)*(1 if i in(5,6,7) else ~((X>165)&(X<330)&(Y<446)));k=ok>a+4;best[k]=q[k];a[k]=ok[k]
    d=des(best).astype(np.float32);d[...,:3][a<60]=(30,30,32);m=rect(B)[...,None];L=np.dstack([np.minimum(d[...,:3],95)*m,m*255]);o=[]
    for i,q in enumerate(G):
        q=q.copy();k=np.clip((q[...,3]-100)/110,0,1);k=np.where(Y>240,k,1);q*=k[...,None];logo(q,(342 if i==0 else 0)/1.489,250/1.489+67,0) if 0 else None
        o.append(q)
    return o,L
def hammer():
    G=carga('hammer-press-acostado-con-mancuerna-mujer');c=lambda P:[(x/1.1914,y/1.1914+134.3) for x,y in P];m=rect([c([(8,110),(60,108),(140,115),(128,200),(290,258),(440,305),(480,330),(592,315),(592,592),(8,592)])],.8)
    q=G[8];f=rect([[(318,352),(400,358),(438,372),(440,402),(425,424),(395,412),(330,382)]],.8)[...,None];return G,sobre(q*m[...,None],np.dstack([np.full((H,W,3),27.,np.float32),np.full((H,W),255.,np.float32)])*f)
if __name__=='__main__':
    w=sys.argv[1]
    G,L=patada() if w=='patada' else hammer()
    if w=='patada':
        K=[0,1,2,3,4,5,6,7,8,9,10,11,12,14,16];c=lambda P:[(x/1.489,y/1.489+67.2) for x,y in P];PB={0:c([(425,205),(440,235),(440,270),(424,285),(408,262),(410,230)]),6:c([(425,160),(460,165),(498,205),(490,225),(450,215),(425,190)])}
        LG={}
        def fin(i):
            p=G[i].copy()
            # logo del pecho
            b=(X>205)&(X<250)&(Y>205)&(Y<250);t=(b&(p[...,:3].max(-1)-p[...,:3].min(-1)<30)&(p[...,:3].max(-1)>70)&(p[...,3]>200)).astype(np.uint8);LG[i]=int(t.sum());t=cv2.GaussianBlur(cv2.dilate(t,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.6)[...,None];p[...,:3]=p[...,:3]*(1-t)+np.float32([25,25,27])*t
            wb=((((X>203)&(X<242)&(Y>391)&(Y<415))|((X>300)&(X<360)&(Y>285)&(Y<345)))&(p[...,:3].min(-1)>135)&(sat(p)<26)).astype(np.float32);p=p*(1-cv2.GaussianBlur(cv2.dilate(wb,np.ones((3,3))),(0,0),.5))[...,None]
            z=sobre(p,L)
            if i<6:z=brillo(z,inter([0,6],[PB[0],PB[6]],i),.45+.05*i)
            return np.round(pre(mayor(des(z))))
        n=108;r=recorrido(n,.45,.05,.48);ruta='patada-de-triceps-con-mancuerna'
    else:
        K=[0,1,2,3,4,5,6,7,8,9,10,11,12,14,16]
        def fin(i):
            p=G[i].copy();z=sobre(p,L)
            b=((X<200)&(Y>380))|((Y>210)&(Y<300)&(X>200)&(X<330));u=z[...,:3];t=(b&(u.max(-1)-u.min(-1)<26)&(u.max(-1)>85)&((X>150)|(Y<300))&(z[...,3]>200)).astype(np.uint8);n_,l,st,_=cv2.connectedComponentsWithStats(cv2.dilate(t,np.ones((3,3),np.uint8)));t=np.isin(l,[j for j in range(1,n_) if st[j,4]<150])
            t=cv2.GaussianBlur(t.astype(np.float32),(0,0),.6)[...,None];z[...,:3]=u*(1-t)+np.float32([27,27,29])*t
            if i>8:dn=[-13,-6,-2,0][i-9];df=[5,2,1,0][i-9];z=brillo(brillo(z,[(x+dn,y) for x,y in [(311,300),(309,282),(312,255),(318,228),(322,240),(324,262),(323,284),(317,304)]],.3+.18*(i-9)),[(x+df,y) for x,y in [(396,280),(395,262),(397,240),(401,220),(405,236),(406,256),(404,272),(399,286)]],.3+.18*(i-9))
            return np.round(pre(mayor(des(z))))
        K=[0,1,2,3,4,5,6,7,8,9,10,11,12];n=108;r=recorrido(n,.40,.10,.45);ruta='hammer-press-acostado-con-mancuerna-mujer'
    P=[fin(i) for i in K]
    if len(sys.argv)>2:guardar(np.stack([des(P[j]) for j in (0,2,4,6,8,9,10,12)]),100,f'va2/fj_{w}.webp');sys.exit()
    Q,_=cuadros(P,r);guardar(np.stack([marg(des(g)) for g in Q]),[42,42,41]*(n//3),f'rB/{ruta}.webp',90)
