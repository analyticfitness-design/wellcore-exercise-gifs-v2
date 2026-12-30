import sys
from PIL import Image
from reparar import leer
# out archivo cuadros(6, coma) caja... ; filas = cajas, columnas = cuadros (claro/oscuro alternados)
F,_=leer(sys.argv[2]);fs=list(map(int,sys.argv[3].split(',')))
R=[]
for b in sys.argv[4:]:
    box=tuple(map(int,b.split(',')));k=300/(box[2]-box[0]);w,h=300,round((box[3]-box[1])*k);row=Image.new('RGB',(306*len(fs),h),(255,0,255))
    for j,i in enumerate(fs):
        x=Image.fromarray(F[i]).convert('RGBA');q=Image.new('RGBA',x.size,(225,222,215,255) if j%2==0 else (26,26,28,255));q.alpha_composite(x)
        row.paste(q.crop(box).resize((w,h),Image.LANCZOS).convert('RGB'),(306*j,0))
    R.append(row)
g=Image.new('RGB',(R[0].width,sum(r.height+6 for r in R)),(255,0,255));y=0
for r in R:g.paste(r,(0,y));y+=r.height+6
g.save(sys.argv[1],quality=92)
