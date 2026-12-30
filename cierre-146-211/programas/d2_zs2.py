import sys
from PIL import Image
from reparar import leer
# out archivo x0,y0,x1,y1 cuadros...
F,_=leer(sys.argv[2]);box=tuple(map(int,sys.argv[3].split(',')));fs=list(map(int,sys.argv[4:]))
z=4;w,h=(box[2]-box[0])*z,(box[3]-box[1])*z
g=Image.new('RGB',(w*3+20,h*((len(fs)+2)//3)+10),(255,0,255))
for k,i in enumerate(fs):
    x=Image.fromarray(F[i]).convert('RGBA');q=Image.new('RGBA',x.size,(225,222,215,255) if k%2==0 else (26,26,28,255));q.alpha_composite(x)
    g.paste(q.crop(box).resize((w,h),Image.LANCZOS).convert('RGB'),((w+10)*(k%3),(h+10)*(k//3)))
g.save(sys.argv[1])
