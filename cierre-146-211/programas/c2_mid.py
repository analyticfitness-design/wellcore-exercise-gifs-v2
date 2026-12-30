import numpy as np,glob,sys
from PIL import Image,ImageDraw
from pose import des
files=[]
for a,b,paso in [(5,6,6),(7,9,10),(9,10,6)]:
    fs=sorted(glob.glob(f'v/c2_tm_M{a}_*.npy'));files+=['v/c2_tm_P%d.npy'%a]+fs+['v/c2_tm_P%d.npy'%b]
S=[]
for f in files:
    x=Image.fromarray(des(np.load(f))).crop((120,60,320,380));q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);ImageDraw.Draw(q).text((3,3),f[8:-4],fill=(0,0,0));S.append(q.convert('RGB'))
C=9;G=Image.new('RGB',(C*203,((len(S)+C-1)//C)*323),(255,0,255))
for n,x in enumerate(S):G.paste(x,(n%C*203,n//C*323))
G.save('v/c2_tm_mid.jpg',quality=92);print(len(S))
