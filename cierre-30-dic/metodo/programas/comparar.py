import subprocess,json,os
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
os.makedirs('v',exist_ok=True); os.makedirs('rep/www/a',exist_ok=True); os.makedirs('rep/www/n',exist_ok=True)
a=Image.open('rep/www/actual.webp'); d=[]
for i in range(a.n_frames): a.seek(i); a.convert('RGBA').save(f'rep/www/a/{i}.png'); d.append(a.info['duration'])
for i in range(49): Image.open(f'cuadros/{i:02d}.png').resize((560,752),Image.LANCZOS).save(f'rep/www/n/{i:02d}.png')
json.dump(d,open('v/act.json','w'))
subprocess.run(['node','rep/www/video.cjs',os.path.abspath('v')],check=True)
tot=sum(d); ac=[sum(d[:i+1]) for i in range(len(d))]
def cual(t): t%=tot; return next(i for i,x in enumerate(ac) if t<x)
p=subprocess.Popen('ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s 1656x1792 -r 24 -i - -c:v libx264 -crf 17 -preset medium -pix_fmt yuv420p -movflags +faststart comparacion.mp4'.split(),stdin=subprocess.PIPE)
C={}
def g(n,i):
    if (n,i) not in C: C[n,i]=Image.open(f'v/{n}/{i}.jpg').convert('RGB')
    return C[n,i]
for f in range(384):
    m='osc' if f<192 else 'cla'; s=Image.new('RGB',(1656,1792)); s.paste(g('actual-'+m,cual(f*1000/24)),(0,0)); s.paste(g('nuevo-'+m,f%96),(828,0)); p.stdin.write(s.tobytes())
p.stdin.close(); p.wait()
