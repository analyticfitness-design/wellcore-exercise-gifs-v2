import sys
from PIL import Image
# c4_vz.py salida escala x0 y0 x1 y1 archivo...
out=sys.argv[1];e=float(sys.argv[2]);box=tuple(int(v) for v in sys.argv[3:7]);S=[]
for f in sys.argv[7:]:
    x=Image.open(f).convert('RGBA').crop(box);bg=Image.new('RGBA',x.size,(150,200,150,255));bg.alpha_composite(x)
    S.append(bg.convert('RGB').resize((int(x.width*e),int(x.height*e)),3))
G=Image.new('RGB',(sum(s.width for s in S)+6*len(S),S[0].height),(255,0,255));u=0
for s in S:G.paste(s,(u,0));u+=s.width+6
G.save(out,quality=94)
