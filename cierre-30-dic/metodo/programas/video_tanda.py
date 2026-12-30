"""Antes y después de toda la tanda: dos ejercicios por pantalla, 4 s cada una."""
import subprocess,sys,numpy as np
from PIL import Image,ImageDraw,ImageFont
def F(t,w):
    x=ImageFont.truetype('/root/w/t2/aa.ttf',t)
    try:
        ax=x.get_variation_axes();x.set_variation_by_axes([w if a['maximum']>=700 else 125 for a in ax])
    except Exception as e:print(e)
    return x
N={l.split('|')[0]:l.split('|')[1] for l in open('N.txt').read().split('\n') if '|' in l};L=[s for s in open('L.txt').read().split('\n') if s];a,b=int(sys.argv[1]),int(sys.argv[2]);T,E,P=F(34,800),F(26,600),F(28,500);W,H=1080,1350
def carga(r,n):
    im=Image.open(r);f=[];D=[]
    for i in range(im.n_frames):
        im.seek(i);im.load();D.append(im.info['duration']);g=im.convert('RGBA');g.thumbnail((500,540));f.append(g)
    return f,np.cumsum(D)
for g in range(a,b):
    par=L[2*g:2*g+2];X=[(carga(f'g/{s}.webp',s),carga(f'r/{s}.webp',s)) for s in par];p=subprocess.Popen(f'ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r 24 -i - -c:v libx264 -crf 19 -pix_fmt yuv420p v{g:02d}.mp4'.split(),stdin=subprocess.PIPE);C=(236,234,230) if g%2==0 else (17,17,20);ink=(20,20,22) if g%2==0 else (244,244,244)
    for k in range(96):
        S=Image.new('RGB',(W,H),C);d=ImageDraw.Draw(S)
        for j,s in enumerate(par):
            y=j*670;d.text((40,y+30),N[s],font=T,fill=ink);d.text((290,y+92),'Antes',font=E,fill=(140,140,140),anchor='mm');d.text((790,y+92),'Ahora',font=E,fill=(220,38,38),anchor='mm')
            for x,(fr,q) in zip((290,790),X[j]):
                im=fr[min(int(np.searchsorted(q,(k*1000/24)%q[-1],'right')),len(fr)-1)];S.paste(im,(x-im.width//2,y+116+(540-im.height)//2),im)
        d.text((1040,1330),f'{g+1} de {-(-len(L)//2)}',font=P,fill=(140,140,140),anchor='rs');p.stdin.write(S.tobytes())
    p.stdin.close();p.wait()
