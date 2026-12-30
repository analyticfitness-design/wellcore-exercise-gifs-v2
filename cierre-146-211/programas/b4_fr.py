import sys
from PIL import Image, ImageDraw
def fr(p):
    im=Image.open(p);o=[]
    for i in range(getattr(im,'n_frames',1)):im.seek(i);o.append(im.convert('RGBA').copy())
    return o
if __name__=='__main__':
    # out file cols idx...
    F=fr(sys.argv[2]);C=int(sys.argv[3]);J=[int(x) for x in sys.argv[4:]]
    W,H=F[0].size;R=-(-len(J)//C);g=Image.new('RGB',(W*C,H*R),(120,190,120))
    for k,i in enumerate(J):
        bg=Image.new('RGBA',(W,H),(120,190,120,255));bg.alpha_composite(F[min(i,len(F)-1)]);d=ImageDraw.Draw(bg);d.text((6,6),f'c{i}',fill=(0,0,0))
        for x in range(0,W,50):d.text((x,H-12),str(x),fill=(0,0,0))
        for y in range(50,H,50):d.text((2,y),str(y),fill=(0,0,0))
        g.paste(bg.convert('RGB'),((k%C)*W,(k//C)*H))
    g.save(sys.argv[1])
