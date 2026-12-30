import sys;from PIL import Image
from reparar import leer
# salida nombre:cuadros(coma) ...  una fila por fuente
R=[]
for a in sys.argv[2:]:
    r,fs=a.rsplit(':',1);F,_=leer(r);S=[]
    for f in map(int,fs.split(',')):
        x=Image.fromarray(F[min(f,len(F)-1)]).convert('RGBA')
        x=x.resize((420,round(x.height*420/x.width)),Image.LANCZOS)
        q=Image.new('RGBA',x.size,(225,222,215,255));q.alpha_composite(x);S.append(q.convert('RGB'))
    g=Image.new('RGB',(420*len(S),S[0].height),(225,222,215))
    for i,q in enumerate(S):g.paste(q,(420*i,0))
    R.append((g,len(F),x.width))
    print(r,len(F),F[0].shape)
G=Image.new('RGB',(max(g.width for g,_,_ in R),sum(g.height for g,_,_ in R)),(225,222,215));y=0
for g,_,_ in R:G.paste(g,(0,y));y+=g.height
G.save(sys.argv[1],quality=90)
