import sys;from PIL import Image,ImageDraw
ids=[int(x) for x in sys.argv[1].split(',')];x0,y0,w,h,k,C=[int(v) for v in sys.argv[3:9]];S=[]
for i in ids:
    x=Image.open(f'v/c2_th_p{i}.png').crop((x0,y0,x0+w,y0+h)).resize((w*k,h*k),3);q=Image.new('RGBA',x.size,(150,200,150,255));q.alpha_composite(x);ImageDraw.Draw(q).text((3,3),str(i),fill=(0,0,0));S.append(q.convert('RGB'))
G=Image.new('RGB',(C*(w*k+4),((len(S)+C-1)//C)*(h*k+4)),(255,0,255))
for n,x in enumerate(S):G.paste(x,(n%C*(w*k+4),n//C*(h*k+4)))
G.save(sys.argv[2],quality=93)
