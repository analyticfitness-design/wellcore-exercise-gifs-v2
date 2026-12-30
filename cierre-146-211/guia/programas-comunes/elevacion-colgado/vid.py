"""vid.py salida titulo etiquetaA webpA etiquetaB webpB [claro|osc] : 12 s, dos figuras lado a lado"""
import subprocess,sys,numpy as np
from PIL import Image,ImageDraw,ImageFont
o,t,ea,a,eb,b=sys.argv[1:7];B='/root/w/aud/r/';G=ImageFont.truetype(B+'g.ttf',46);E=ImageFont.truetype(B+'g.ttf',30);W,H=1440,1130
def carga(r):
    im=Image.open(r);F=[];D=[]
    for i in range(im.n_frames): im.seek(i);F.append(im.convert('RGBA').resize((700,940),3));D.append(im.info['duration'])
    return F,np.cumsum(D)
A,da=carga(a);N,dn=carga(b);C=[(238,236,232),(17,17,20)]
p=subprocess.Popen(f'ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r 24 -i - -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart {o}.mp4'.split(),stdin=subprocess.PIPE)
for k in range(288):
    m=int(k>=192);s=Image.new('RGB',(W,H),C[m]);d=ImageDraw.Draw(s);d.text((40,30),t,font=G,fill=(245,)*3 if m else (20,)*3)
    for x,e in((370,ea),(1070,eb)): d.text((x,130),e,font=E,fill=(220,38,38) if e in('Ahora',) else ((170,)*3 if m else (90,)*3),anchor='mm')
    ms=k*1000/24+1e-3
    for x,F,q in((20,A,da),(720,N,dn)): im=F[int(np.searchsorted(q,ms%q[-1],'right'))];s.paste(im,(x,170),im)
    p.stdin.write(s.tobytes())
    if k==46: s.save(o+'.jpg',quality=90)
p.stdin.close();p.wait()
