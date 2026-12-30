import sys;from PIL import Image
# salida archivo x0 y0 x1 y1 esc cuadros...
a=sys.argv;im=Image.open(a[2]);c=list(map(int,a[3:7]));e=float(a[7]);K=list(map(int,a[8:]));w,h=int((c[2]-c[0])*e),int((c[3]-c[1])*e);S=Image.new('RGB',(w*len(K),h))
for j,k in enumerate(K):
    im.seek(k);x=im.convert('RGBA').crop(c).resize((w,h));b=Image.new('RGBA',x.size,(150,200,150,255));b.alpha_composite(x);S.paste(b.convert('RGB'),(w*j,0))
S.save(a[1])
