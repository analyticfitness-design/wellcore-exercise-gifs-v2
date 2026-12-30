"""amplia zonas de un webp terminado: python3 d4_zzw.py ruta salida x0:y0:x1:y1 ... -- i i i"""
import sys
from PIL import Image,ImageDraw
r=sys.argv[1];out=sys.argv[2];k=sys.argv.index('--')
B=[tuple(map(int,a.split(':'))) for a in sys.argv[3:k]];I=list(map(int,sys.argv[k+1:]))
im=Image.open(r);R=[]
for b in B:
    S=[]
    for j,i in enumerate(I):
        im.seek(i%im.n_frames);a=im.convert('RGBA').crop(b);z=min(400/a.width,400/a.height);a=a.resize((int(a.width*z),int(a.height*z)),Image.LANCZOS)
        q=Image.new('RGBA',a.size,(205,205,205,255) if j%2==0 else (24,24,26,255));q.alpha_composite(a);ImageDraw.Draw(q).text((3,3),str(i),fill=(255,0,0));S.append(q.convert('RGB'))
    G=Image.new('RGB',(sum(q.width+4 for q in S),S[0].height),(255,0,255));x=0
    for q in S:G.paste(q,(x,0));x+=q.width+4
    R.append(G)
T=Image.new('RGB',(max(g.width for g in R),sum(g.height+4 for g in R)),(255,0,255));y=0
for g in R:T.paste(g,(0,y));y+=g.height+4
T.save(out,quality=93)
