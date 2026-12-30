"""96 cuadros (4 s, 24 por segundo) -> WebP animado con transparencia y video de muestra. La bajada recorre el mismo camino de la subida."""
from remo import *
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
import os,time
def uno(i):
    x=cuadro(fase(i)); a=x[...,3:]; o=np.dstack([np.where(a>1e-3,x[...,:3]/np.maximum(a,1e-3),0),a]); Image.fromarray((o*255+.5).clip(0,255).astype(np.uint8),'RGBA').save(f'cuadros/{i:02d}.png',compress_level=1)
if __name__=='__main__':
    cv2.setNumThreads(1); os.makedirs('cuadros',exist_ok=True); t=time.time()
    with ProcessPoolExecutor(4) as p: list(p.map(uno,range(49)))
    print('dibujar',round(time.time()-t)); t=time.time()
    L=[Image.open(f'cuadros/{min(i,96-i):02d}.png') for i in range(96)]; dur=[42,41,42]*32
    def sale(esc,q,n):
        l=[x if esc==1 else x.resize((int(W*esc),int(H*esc)),Image.LANCZOS) for x in L]; l[0].save(n,save_all=True,append_images=l[1:],duration=dur,loop=0,quality=q,method=2,alpha_quality=90,minimize_size=False); print(n,os.path.getsize(n)//1024,'KB',round(time.time()-t))
    sale(.5,78,'remo-trx-app.webp'); sale(1,82,'remo-trx-maestro.webp')
