from PIL import Image
from reparar import leer
S=[]
for r in ('t6/sentadilla-profunda-sostenida.webp','rQ/sentadilla-profunda-sostenida.webp','t6/sentadilla-profunda-sostenida-mujer.webp','rQ/sentadilla-profunda-sostenida-mujer.webp'):
    F,_=leer(r)
    x=Image.fromarray(F[60]).convert('RGBA');q=Image.new('RGBA',x.size,(225,222,215,255));q.alpha_composite(x)
    S.append(q.crop((110,300,450,720)).convert('RGB'))
G=Image.new('RGB',(1390,420),'magenta')
for i,s in enumerate(S):G.paste(s,(350*i,0))
G.save('v/d2_cmp3.png')
