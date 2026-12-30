import sys;J=eval(sys.argv[2]);x0,y0,x1,y1=eval(sys.argv[3]);sys.argv=['x',sys.argv[1],'no']
exec(open('/home/user/w/b1_148.py').read())
from PIL import Image
k=4;w,h=(x1-x0)*k,(y1-y0)*k;G=Image.new('RGB',(w*len(J),h*2))
for j,i in enumerate(J):
    for r,a in enumerate((des(f.cuadro(i,.34+.6*i/(f.C['n']-1))),des(f.F[i]))):
        x=Image.fromarray(a).crop((x0,y0,x1,y1)).resize((w,h),3);q=Image.new('RGBA',x.size,(120,190,120,255));q.alpha_composite(x);G.paste(q.convert('RGB'),(j*w,r*h))
G.save('/home/user/w/v/b1_148c.jpg',quality=92)
