import numpy as np,cv2
from PIL import Image
def ncon(v,w,s):
    num=cv2.GaussianBlur((v*(w[...,None] if v.ndim==3 else w)).astype(np.float32),(0,0),s)
    den=cv2.GaussianBlur(w.astype(np.float32),(0,0),s)
    return num/np.maximum(den[...,None] if v.ndim==3 else den,1e-4)
def rojez(f):
    r,g,b=[f[...,i].astype(np.float32) for i in range(3)]
    return np.clip((.53-g/np.maximum(r,1))/.13,0,1)*np.clip((r-g-30)/25,0,1)*np.clip((r-95)/35,0,1)
def desrojo(f,polys,s=13,det=.85,extra=0):
    """f RGBA uint8 (560). Vuelve piel lo rojo dentro de polys, conservando el relieve."""
    H,W=f.shape[:2];z=np.zeros((H,W),np.float32)
    for p in polys:cv2.fillPoly(z,[np.array(p,np.int32)],1.)
    z=cv2.GaussianBlur(z,(0,0),2.5)
    R=rojez(f);red=cv2.dilate((R>.2).astype(np.uint8),np.ones((5+extra,5+extra),np.uint8)).astype(np.float32)
    w=cv2.GaussianBlur(red,(0,0),2.2);w=np.clip(w*1.5,0,1)*z
    c=f[...,:3].astype(np.float32);a=f[...,3]
    sat=c[...,0]-c[...,2]
    skin=((a>250)&(red<.5)&(sat>28)&(sat<120)&(c[...,0]>85)&(c[...,1]>45)&(c[...,0]<235)).astype(np.float32)
    skin=cv2.erode(skin,np.ones((3,3),np.uint8))
    fill=ncon(c,skin,s);fill2=ncon(c,skin,s*3);k=cv2.GaussianBlur(skin,(0,0),s)[...,None]
    q=np.clip(k*8,0,1);fill=fill*q+fill2*(1-q)
    L=c@np.array([.45,.4,.15],np.float32)
    zred=((R>.2)&(a>200)).astype(np.float32)
    Lb=ncon(L,np.maximum(zred,.02*(a>200)),s*.8)
    d=np.clip((L+10)/(Lb+10),.55,1.55)**det
    nuevo=np.clip(fill*d[...,None]*np.array([1,1,1],np.float32),0,255)
    w=w*np.clip((c@np.array([.45,.4,.15],np.float32)-24)/20,0,1)
    o=f.copy();o[...,:3]=(c*(1-w[...,None])+nuevo*w[...,None]).round().astype(np.uint8)
    return o
def ver(ims,ruta,bg=(150,200,150),z=2.0,caja=None):
    S=[]
    for im in ims:
        x=Image.fromarray(im) if isinstance(im,np.ndarray) else im
        if caja:x=x.crop(caja)
        x=x.resize((int(x.width*z),int(x.height*z)),Image.LANCZOS);q=Image.new('RGBA',x.size,bg+(255,));q.alpha_composite(x.convert('RGBA'));S.append(q.convert('RGB'))
    G=Image.new('RGB',(sum(q.width for q in S)+6*len(S),max(q.height for q in S)),(0,0,0));X=0
    for q in S:G.paste(q,(X,0));X+=q.width+6
    G.save(ruta,quality=92)
def rej(items,ruta,caja,k=4.0,cols=2,paso=10):
    from PIL import ImageDraw
    S=[]
    for nom,im in items:
        x=Image.fromarray(im) if isinstance(im,np.ndarray) else im
        x=x.crop(caja);x=x.resize((int(x.width*k),int(x.height*k)),Image.LANCZOS);q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x.convert('RGBA'));d=ImageDraw.Draw(q,'RGBA')
        for v in range(caja[0]//paso*paso+paso,caja[2],paso):X=(v-caja[0])*k;d.line([(X,0),(X,q.height)],fill=(0,0,255,90 if v%50 else 255));d.text((X+2,2),str(v),fill=(0,0,0))
        for v in range(caja[1]//paso*paso+paso,caja[3],paso):Y=(v-caja[1])*k;d.line([(0,Y),(q.width,Y)],fill=(0,0,255,90 if v%50 else 255));d.text((2,Y+1),str(v),fill=(0,0,0))
        d.text((40,14),nom,fill=(200,0,0));S.append(q.convert('RGB'))
    w,h=S[0].size;r=-(-len(S)//cols);G=Image.new('RGB',((w+6)*cols,(h+6)*r))
    for i,q in enumerate(S):G.paste(q,(i%cols*(w+6),i//cols*(h+6)))
    G.save(ruta,quality=92)
def abanico(centro,sem=4,paso=2.2,largo=30.,H=752,W=560):
    """fibras que se juntan hacia centro (inserción del músculo)."""
    Y,X=np.mgrid[:H,:W].astype(np.float32);dx,dy=X-centro[0],Y-centro[1];r=np.hypot(dx,dy);a=np.arctan2(dy,dx)
    g=np.random.default_rng(sem).normal(size=(256,4096)).astype(np.float32)
    g=cv2.GaussianBlur(g,(0,0),1.0)
    u=((a+np.pi)*(90./paso)).astype(np.float32);v=(r/largo*3).astype(np.float32)
    o=cv2.remap(g,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);return (o-o.mean())/o.std()
