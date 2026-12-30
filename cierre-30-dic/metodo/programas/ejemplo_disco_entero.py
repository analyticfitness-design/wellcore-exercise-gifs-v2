"""pull over de mujer: quita solo las manchas claras, baja el halo y repone el disco cortado con uno entero del mismo ciclo"""
import io, subprocess, numpy as np, cv2
from PIL import Image, ImageSequence
from scipy import ndimage
b=subprocess.check_output(['git','-C','/home/user/wellcore-exercise-gifs-v2','show','origin/main:pullover-con-barra-mujer.webp'])
F,D=[],[]
for f in ImageSequence.Iterator(Image.open(io.BytesIO(b))): F.append(np.array(f.convert('RGBA')).astype(np.float32));D.append(f.info.get('duration',125))
H,W=F[0].shape[:2]
def limpia(a):
    a=a.copy();rgb=a[...,:3];al=a[...,3];mn=rgb.min(-1);mx=rgb.max(-1);sat=(mx-mn)/np.maximum(mx,1)
    roi=np.zeros(al.shape,bool);roi[255:420,335:525]=True
    claro=(sat<.24)&(al>0)&((mn>160)|((al<200)&(mn>115)))
    nucleo=ndimage.binary_opening(claro&roi,structure=np.ones((3,3)))
    lab,n=ndimage.label(nucleo)
    if n:
        ar=ndimage.sum(nucleo,lab,range(1,n+1));nucleo=np.isin(lab,1+np.where(ar>=22)[0])
    q=ndimage.binary_dilation(nucleo,iterations=2)&(sat<.28)&(al>0)&((mn>150)|((al<200)&(mn>110)))
    bajo=np.zeros(al.shape,bool);bajo[396:418,215:305]=True
    q|=(sat<.28)&((mn>128)|((al<252)&(mn>.70*al)))&bajo&(al>0)
    al[q]=0
    # halo claro del recorte: mismo alfa, color del interior
    lum=rgb@np.array([.299,.587,.114],np.float32)
    dist=ndimage.distance_transform_edt(al>20)
    inner=(al>245)&(dist>=4)
    dd,(iy,ix)=ndimage.distance_transform_edt(~inner,return_indices=True)
    cin=rgb[iy,ix];lin=cin@np.array([.299,.587,.114],np.float32)
    fl=(al>0)&(dist<=3.2)&(sat<.30)&(lum>85)&(lum-lin>40)&(dd<=7)
    rgb[fl]=cin[fl]
    tenue=(al>0)&(dist<=4)&(sat<.22)&(lum>95)&(lum-lin>18)&(dd<=9)&roi
    rgb[tenue]=cin[tenue]
    al[tenue&(al<235)]*=.55
    velo=(al>0)&(al<205)&(sat<.22)&(mn>70)&roi
    al[velo]*=.2
    al[al<22]=0
    return a,int(q.sum())
L=[limpia(a) for a in F];C=[x for x,_ in L]
# plantillas: cuadros donde el disco de adelante está entero
def plato(i,cx,cy,rx=37.0,ry=39.0):
    R=44;yy,xx=np.mgrid[-R:R+1,-R:R+1]
    pad=np.zeros((H+2*R,W+2*R,4),np.float32);pad[R:R+H,R:R+W]=C[i]
    x0,y0=int(round(cx)),int(round(cy));t=pad[y0:y0+2*R+1,x0:x0+2*R+1].copy()
    e=np.hypot(xx/(rx+2.0),yy/(ry+2.0))
    t[...,3]*=np.clip((1-e)*rx/1.5+1,0,1)
    return t
def centro_entero(i,guess):
    a=C[i][...,3]>100;gx,gy=guess
    cols=a[int(gy)-50:int(gy)+51,int(gx)-10:int(gx)+52].any(0);xr=int(gx)-10+np.where(cols)[0].max()
    rows=a[int(gy)-50:int(gy)+51,xr-50:xr-18];ys=np.where(rows.any(1))[0];bot=int(gy)-50+ys.max()
    return xr-35.0,bot-38.0
T={}
for i,g in ((7,(520,290)),(18,(522,437)),(19,(521,440)),(25,(517,325)),(6,(510,270))):
    cx,cy=centro_entero(i,g);T[i]=(plato(i,cx,cy),cx,cy)
guia={8:(526,306),9:(530,327),10:(533,350),11:(534,368),12:(535,380),13:(535,394),14:(533,406),15:(531,417),16:(530,425),17:(527,433),18:(523,437),22:(526,422),23:(527,390),24:(525,357)}
out=[]
R=44;yy,xx=np.mgrid[-R:R+1,-R:R+1];cuerpo=np.hypot(xx/34.0,yy/36.0)<=1
for i,a in enumerate(C):
    X=np.zeros((H,W+40,4),np.float32);X[:,:W]=a
    if i in guia and i!=18:
        gx,gy=guia[i];best=None
        pad=np.zeros((H+2*R,W+2*R+40,4),np.float32);pad[R:R+H,R:R+W]=a
        dentro=np.zeros((H+2*R,W+2*R+40),bool);dentro[R:R+H,R:R+W-3]=True
        for k,(t,_,_) in T.items():
            m=cuerpo&(t[...,3]>200)
            tl=t[...,:3]
            for x0 in range(int(gx)-7,int(gx)+8):
                for y0 in range(int(gy)-7,int(gy)+8):
                    w=pad[y0:y0+2*R+1,x0:x0+2*R+1];v=m&dentro[y0:y0+2*R+1,x0:x0+2*R+1]
                    s=(np.abs(w[...,:3]-tl)[v].mean())+.35*(np.abs(w[...,3]-t[...,3])[v].mean())
                    if best is None or s<best[0]: best=(s,k,x0,y0)
        s,k,cx,cy=best;t=T[k][0]
        big=np.zeros((H+2*R,W+2*R+40,4),np.float32);big[cy:cy+2*R+1,cx:cx+2*R+1]=t;t2=big[R:R+H,R:R+W+40]
        ta=t2[...,3:]/255;ba=X[...,3:]/255;oa=ta+ba*(1-ta)
        X[...,:3]=(t2[...,:3]*ta+X[...,:3]*ba*(1-ta))/np.maximum(oa,1e-6);X[...,3:]=oa*255
        print(i,'plantilla',k,'centro',cx,cy,'dif',round(float(s),1))
    out.append(X)
s=0.95;dx,dy=4,19;fin=[]
for X in out:
    g=Image.fromarray(X.clip(0,255).astype(np.uint8),'RGBA').convert('RGBa')
    g=g.resize((round(g.width*s),round(g.height*s)),Image.LANCZOS).convert('RGBA')
    c=Image.new('RGBA',(W,H),(0,0,0,0));c.paste(g,(dx,dy));fin.append(c)
# sobre fondo claro: fuera los píxeles tenues sueltos; el borde suave queda de un píxel
for n,f in enumerate(fin):
    a=np.array(f);z=a[180:470,290:560];al=z[...,3]
    solido=al>=200
    lab,k=ndimage.label(solido)
    if k:
        ar=ndimage.sum(solido,lab,range(1,k+1));solido=np.isin(lab,1+np.where(ar>=40)[0])
    d=ndimage.distance_transform_edt(~solido)
    al[d>1.5]=0;al[(al>=200)&~solido]=0
    z[...,3]=al;a[180:470,290:560]=z;fin[n]=Image.fromarray(a,'RGBA')
u=np.max([np.array(f)[...,3] for f in fin],axis=0)>40;ys,xs=np.where(u);print('márgenes x',xs.min(),W-1-xs.max(),'quitado',[n for _,n in L])
fin[0].save('/root/w/t3/g11/w/pull-over-con-barra-mujer.webp',save_all=True,append_images=fin[1:],duration=D,loop=0,quality=92,method=4)
