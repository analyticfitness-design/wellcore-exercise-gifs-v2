"""Corrección de la patada mujer: C retocado; mismo flujo que a2_patada. python3 a2_pat2.py ver|final"""
import re,sys
src=open('a2_patada.py').read()
pre_,main=src.split("if __name__=='__main__':\n")
exec(pre_)
main='\n'.join(l[4:] for l in main.split('\n'))
main=main.replace("C=retoca(pre(mayor(des(C))));","C=retoca(pre(mayor(des(C))));C0=C.copy();C=arregla(C);")
def arregla(C):
    d=des(C).astype(np.float32)
    # 1 axila: piel pareja con sombra bajo el brazo, y borde del top cerrado
    A=[(283,256),(287,249.5),(301,247.5),(313,250.5),(327,254),(325,262),(318,272),(312,277.5),(303,277),(296,274.2),(283,270.8)]
    m=recta(A,.9)*np.clip((X-284.5)/7,0,1);l,r=np.median(d[256:266,279:285,:3].reshape(-1,3),0),np.median(d[262:272,330:336,:3].reshape(-1,3),0);t=np.clip((X-284)/44,0,1)[...,None]
    top=np.interp(X[0],[286,301,313,327],[250,248,251,254.5])[None];dy=Y-top;so=.62+.38*np.clip(dy/11,0,1)**.8;so=so*(1-.16*np.clip((X-306)/18,0,1))*(1+.03*np.sin((X*.5+Y*1.1)*.35))
    f=(l*(1-t)+r*t)*so[...,None]*.97;d[...,:3]=d[...,:3]*(1-m[...,None])+f*m[...,None]
    n=recta([(307,277),(313,275.5),(319,268.5),(323.5,260),(326,255),(328.5,256),(324,266),(317,277),(308,282)],.7)[...,None];d[...,:3]=d[...,:3]*(1-n)+np.float32([18,21,21])*n
    # 2 rodilla: ranura rellena con la piel de los dos lados; mancha gris fuera
    o=d.copy()
    for y in range(394,430):
        c=291.0-(y-400)*.215;a,b=int(round(c-4.5)),int(round(c+4.5));yr=min(y,417);L_=o[yr-1:yr+2,a-2:a+1,:3].mean((0,1)) if y<=417 else o[415:418,281:284,:3].mean((0,1));R_=o[y,b:b+3,:3].mean(0)
        k=np.clip((y-393)/4,0,1);xs=np.arange(275,b+1);cen=xs>=a;u=np.clip((xs-a)/(b-a),0,1)[:,None];u=u*u*(3-2*u);v=L_*(1-u)+R_*u
        for x,q,z in zip(xs,v,cen):
            if z:d[y,x,:3]=o[y,x,:3]*(1-k)+q*k;d[y,x,3]=max(o[y,x,3],255*k)
            elif y>=415:
                w=np.clip((y-414)/4,0,1);e=np.clip(x-(277.2+max(0,y-417)**1.6*.17)+.5,0,1);q=q*(1-.28*np.clip((y-419)/10,0,1));bg=o[y,x,:3] if y>=428 else q
                d[y,x,:3]=o[y,x,:3]*(1-w)+(q*e+bg*(1-e))*w;d[y,x,3]=o[y,x,3]*(1-w)+(255*e+(o[y,x,3] if y>=428 else 0)*(1-e))*w
    # 3 zapato de atras
    z=recta([(405.6,400),(404.3,403),(402.3,410),(400.6,418),(400.1,428),(400.6,436),(402.6,443),(406,450),(408.7,456),(420,456),(420,398)],.5);z=z*np.clip((455-Y)/4,0,1)*np.clip((Y-400)/3,0,1);d[...,3]*=1-z
    w=((d[...,:3].min(-1)>70)&(sat(d)<40)&(X>343)&(X<366)&(Y>421)&(Y<429.5)).astype(np.uint8);w=cv2.GaussianBlur(cv2.dilate(w,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),.5)[...,None];d[...,:3]=d[...,:3]*(1-w)+np.float32([16,16,17])*w
    return pre(d.clip(0,255))
if __name__=='__main__':
    modo=sys.argv[1]
    if modo=='final':sys.argv=['x'];exec(main)
    if modo=='ver':
        from a2_t5 import g
        import pickle
        sys.argv=['x','foto'];exec(main.replace("guardar(np.stack([des(luz(p","0;(np.stack([des(luz(p").replace("sys.exit()","0") .split("    n=96")[0].split("n=96")[0])
        pickle.dump((C0,L),open('/tmp/a2_patC.pkl','wb'))
        cv2.imwrite('va2/k1.jpg',np.hstack([g(C,270,225,345,295,9,5),g(C,268,385,420,455,6,5)[:630] if 0 else g(C,268,385,420,455,9,5)])[...,::-1])
