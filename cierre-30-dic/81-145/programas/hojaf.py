from comun import *
import sys
e=sys.argv[1]; F=np.load(f'out/{e}.npy'); ph=np.load(f'out/{e}-fase.npy')
idx=[int(x) for x in sys.argv[2].split(',')]; out=sys.argv[3]; cols=int(sys.argv[4])
box=tuple(map(int,sys.argv[5].split(','))) if len(sys.argv)>5 else (0,0,F.shape[2],F.shape[1])
esc=float(sys.argv[6]) if len(sys.argv)>6 else 1
ims=[]
from PIL import ImageDraw
for k in idx:
    c=Image.fromarray(sobre(F[k])[box[1]:box[3],box[0]:box[2]]); c=c.resize((int(c.width*esc),int(c.height*esc)),Image.LANCZOS)
    ImageDraw.Draw(c).text((4,4),f'{k} f={ph[k]:.2f}',fill=(0,0,200)); ims.append(c)
w,h=ims[0].size; rows=(len(ims)+cols-1)//cols
S=Image.new('RGB',(cols*(w+4),rows*(h+4)),(200,0,200))
for n,c in enumerate(ims): S.paste(c,((n%cols)*(w+4),(n//cols)*(h+4)))
S.save(out)
