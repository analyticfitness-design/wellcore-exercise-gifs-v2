"""flexor de cadera (hombre): tronco y brazos de movilidad-de-tobillo (espejado), piernas de la zancada; manos en la rodilla."""
import sys,numpy as np,cv2
from b5_com import *
from d2_m2 import empuja,_R
from d2_fm import sim,mv,corta,ik
def Z(px,py):return (200+px/3.21,120+py/3.21)
def PL(L):return [Z(*p) for p in L]
def fuentes():
    g=carga('movilidad-de-tobillo-rodilla-a-pared',0,False)[:,::-1].copy()
    z=carga('zancada-con-rotacion-toracica',0)
    return pre(g).astype(np.float32),pre(z).astype(np.float32)
S=(254,258);E0=(352,268);W0=(450,236)
# brazo cercano: hombro (deltoide incluido) -> muneca, y la mano aparte
BRAZO=PL([(150,372),(200,362),(262,392),(302,420),(420,422),(520,412),(640,406),(748,388),(802,346),(852,412),(800,438),(778,462),(700,502),(600,542),(488,552),(420,546),(330,540),(262,522),(200,520),(150,488),(118,440),(120,400)])
MANO=PL([(796,346),(810,290),(818,240),(836,188),(846,146),(868,142),(880,170),(882,215),(878,300),(868,372),(850,414),(826,420)])
# todo lo que sale del tronco (los dos brazos)
FUERA=PL([(118,372),(200,350),(262,384),(304,412),(420,412),(640,396),(730,372),(740,330),(752,262),(772,240),(792,250),(800,300),(812,240),(842,138),(874,140),(886,210),(884,330),(866,400),(800,450),(700,515),(600,560),(500,578),(330,575),(300,560),(250,540),(190,525),(146,495),(112,445),(110,400)])
# contorno del tronco sin brazos
TRONCO=[(246,216),(266,222),(274,232),(285,240),(295,250),(301,262),(302,274),(299,286),(297,298),(298,312),(262,318),(236,300),(226,278),(228,250),(236,230)]
def tronco_sin_brazos(g):
    u=des(g).astype(np.float32);rgb=u[...,:3];al=u[...,3]
    quitar=cv2.dilate((poli(FUERA,.8)>.25).astype(np.uint8),np.ones((3,3)))>0
    dentro=poli(TRONCO,.8)
    r,g_,b=rgb[...,0],rgb[...,1],rgb[...,2]
    piel=(~quitar)&(al>250)&(r>70)&(r-b>22)&(X>215)&(X<310)&(Y>214)&(Y<340)
    cp=empuja(rgb,piel)
    g2=lambda x,y,sx,sy:np.exp(-((X-x)/sx)**2-((Y-y)/sy)**2)
    luz=1+.20*g2(276,256,16,12)+.10*g2(258,240,18,10)-.30*g2(283,285,19,6)-.14*g2(297,268,5,22)-.12*g2(248,268,7,20)
    cp=cp*luz[...,None]+_R[...,None]*2.4
    hueco=quitar&(poli(TRONCO,0)>.5)
    w=cv2.GaussianBlur(hueco.astype(np.float32),(0,0),1.3)
    res=rgb*(1-w[...,None])+cp*w[...,None]
    a2=np.where(quitar,255*dentro,al)
    a2=np.where((X>305)&(Y<330),0,a2)          # nada delante del pecho
    a2=np.where((Y>140)&(Y<300)&(X>330),0,a2)
    u[...,:3]=res;u[...,3]=a2
    return pre(u.round().clip(0,255).astype(np.uint8)).astype(np.float32)
# cintura: la zancada se lleva al tamano y lugar del tronco
ESC=73/90.
CZ=np.array((271.,373.));CG=np.array((256.,382.))
MZ=np.float32([[ESC,0,CG[0]-ESC*CZ[0]],[0,ESC,CG[1]-ESC*CZ[1]]])
def zan(p):return tuple(ESC*(np.array(p,float)-CZ)+CG)
def cuerpo():
    g,z=fuentes()
    t=tronco_sin_brazos(g)
    lz=mv(z,MZ)
    # piernas: desde la pretina de la zancada hacia abajo
    abajo=poli([(0,374),(214,375),(256,380),(300,385),(330,380),(560,370),(560,752),(0,752)],1.0)
    arriba=1-poli([(0,384),(214,385),(256,390),(300,394),(330,388),(560,380),(560,752),(0,752)],1.2)
    return sobre((lz*abajo[...,None]).astype(np.float32),(t*arriba[...,None]).astype(np.float32))
def brazos_piezas():
    g,_=fuentes()
    b=corta(g,BRAZO,.8,[(S[0],S[1],25)])
    m=corta(g,MANO,.7,[(W0[0],W0[1],11)])
    return b,m
def brazos(hombro,muneca,giro=72.):
    b,m=brazos_piezas()
    M=sim(S,W0,hombro,muneca)
    br=mv(b,M)
    mm=mv(m,M)
    R=cv2.getRotationMatrix2D((float(muneca[0]),float(muneca[1])),-giro,1.0)
    mm=mv(mm,R.astype(np.float32))
    brazo=sobre(mm,br)
    lejos=mv(brazo,np.float32([[1,0,9],[0,1,-6]]));lejos[...,:3]*=.62
    return lejos,brazo
if __name__=='__main__':
    c=cuerpo();b,m=brazos_piezas();g,z=fuentes()
    t=tronco_sin_brazos(g)
    lj,br=brazos(S,(378,381))
    guardar(np.stack([des(c),des(sobre(br,c)),des(sobre(br,sobre(c,lj)))]),[500]*3,'v/d2_fh.webp',97)
