import sys;from PIL import Image,ImageDraw
S=[]
for j in (2,3,4):
    x=Image.open(f'v/c4_libro_{j}.png').convert('RGBA').crop((300,320,480,500)).resize((720,720),3)
    bg=Image.new('RGBA',x.size,(150,200,150,255));bg.alpha_composite(x);S.append(bg)
G=Image.new('RGB',(2160,720))
for k,s in enumerate(S):G.paste(s.convert('RGB'),(k*720,0))
G.save('v/c4_libro2.jpg',quality=93)
