import sys
from PIL import Image
q=sys.argv[1];y0,y1=dict(h=(230,510),m=(190,580))[q]
S=[]
for k in range(4):
    x=Image.open(f'v/c4_nino_{q}_{k}.png').convert('RGBA');bg=Image.new('RGBA',x.size,(150,200,150,255));bg.alpha_composite(x)
    S.append(bg.crop((0,y0,560,y1)).resize((840,int((y1-y0)*1.5)),3))
w,h=S[0].size;G=Image.new('RGB',(w*2,h*2))
for k,s in enumerate(S):G.paste(s.convert('RGB'),((k%2)*w,(k//2)*h))
G.save(f'v/c4_nino_{q}.jpg',quality=93)
