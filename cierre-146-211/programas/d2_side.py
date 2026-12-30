import sys;from PIL import Image
from reparar import leer
# salida ruta:cuadro ... lado a lado, escalados a 560 de ancho, fondo claro
S=[]
for a in sys.argv[2:]:
    r,f=a.rsplit(':',1);F,_=leer(r);x=Image.fromarray(F[int(f)]).convert('RGBA')
    if x.width!=560:x=x.resize((560,round(x.height*560/x.width)),Image.LANCZOS)
    q=Image.new('RGBA',x.size,(225,222,215,255));q.alpha_composite(x);S.append(q.convert('RGB'))
G=Image.new('RGB',(560*len(S),max(s.height for s in S)),(225,222,215))
for i,q in enumerate(S):G.paste(q,(560*i,0))
G.save(sys.argv[1],quality=93)
