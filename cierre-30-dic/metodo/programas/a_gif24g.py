"""Como a_gif24.py, con colores propios para lo gris (el metal salía café): python3 a_gif24g.py CARPETA_WEBP CARPETA_GIF"""
import sys,io,numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
A=sys.argv[1].rstrip('/')+'/';O=sys.argv[2].rstrip('/')+'/' # carpeta con los .webp aprobados y carpeta de salida
def uno(s):
    w=Image.open(A+s+'.webp');P=[];D=[]
    fr=[]
    for i in range(w.n_frames): w.seek(i);fr.append(w.convert('RGBA'));D.append(w.info['duration'])
    # paleta única para que no titile
    h=[f.resize((f.width//3,f.height//3)) for f in fr[::max(1,len(fr)//8)]];m=Image.new('RGB',(h[0].width,h[0].height*len(h)),(120,90,70))
    for i,x in enumerate(h): m.paste(x.convert('RGB'),(0,i*x.height),x)
    # que el rojo del músculo y los brillos de la piel tengan sus propios colores
    X=np.concatenate([np.array(f)[np.array(f)[...,3]>200][:,:3] for f in fr[::3]]).astype(int)
    R,G,B=X[:,0],X[:,1],X[:,2]
    rojo=X[(R>150)&(R-G>90)];piel=X[(R>90)&(R-G>30)&(G>=B)&~((R>150)&(R-G>90))]
    def franja(P,n):
        P=P[np.linspace(0,len(P)-1,n).astype(int)] if len(P) else np.zeros((n,3),int)+128
        return P.reshape(-1,m.width,3).astype(np.uint8)
    gris=X[(X.max(1)-X.min(1))<16]; gris=gris[np.argsort(gris.sum(1))]
    W_=m.width;total=W_*m.height
    m=Image.fromarray(np.vstack([np.array(m),franja(rojo,(total//6//W_)*W_),franja(piel,(total//3//W_)*W_),franja(gris,(total//3//W_)*W_)]))
    pal=m.quantize(255,method=Image.MEDIANCUT,dither=0)
    for f in fr:
        a=np.array(f)[...,3];r=Image.new('RGB',f.size,(40,40,40));r.paste(f.convert('RGB'),(0,0),Image.fromarray(((a>127)*255).astype('uint8')))
        q=np.array(r.quantize(palette=pal,dither=Image.Dither.FLOYDSTEINBERG));q[a<=127]=255;z=Image.fromarray(q,'P');p=pal.getpalette()[:765];z.putpalette(p+[0]*(768-len(p)));P.append(z)
    P[0].save(O+s+'.gif',save_all=True,append_images=P[1:],duration=[10*(int(round(sum(D[:k+1])/10))-int(round(sum(D[:k])/10))) for k in range(len(D))],loop=0,transparency=255,disposal=2,background=255,optimize=False)
    g=Image.open(O+s+'.gif');return s,w.size,len(fr),sum(D),g.n_frames,round(len(open(O+s+'.gif','rb').read())/1e6,1)
if __name__=='__main__':
    import os;os.makedirs(O,exist_ok=True);L=sorted(x[:-5] for x in os.listdir(A) if x.endswith('.webp'))
    with ProcessPoolExecutor(4) as X:
        for r in X.map(uno,L): print(*r)
    S=Image.new('RGB',(max(1,len(L))*170,2*228),(17,17,20))
    for i,s in enumerate(L):
        for j,p in enumerate((A+s+'.webp',O+s+'.gif')):
            w=Image.open(p);w.seek(w.n_frames//2);a=w.convert('RGBA').resize((170,228));S.paste(a,(i*170,j*228),a)
    S.save('comparar-gif.png')
