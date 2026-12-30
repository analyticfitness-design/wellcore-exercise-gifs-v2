import numpy as np;from a3_susp import *;from scipy.interpolate import PchipInterpolator as P;from scipy.optimize import brentq
def ver(q,T,A,cl):
    c=FIG[q];k=T[0];M=lambda z:np.array([z[0]*k+T[1],z[1]*k+T[2]]);cad,K,a=M(c['cad']),M(c['kn']),M(c['an']);pc=P([z[0] for z in cl],np.array([z[1] for z in cl],float));A=np.array(A,float);L=None
    def tob(g,s,dy=0):
        d=(g[:2]+(0,dy))*k;K1=gira([K],cad,g[2],*d)[0];return gira([a],K,s,*(K1-K))[0]
    for x in np.linspace(0,1,9):
        g=pc(x);t=tob(g,g[3]);L=L or np.linalg.norm(t-A);f=lambda s:np.linalg.norm(tob(g,s)-A)-L;h=lambda d:np.linalg.norm(tob(g,g[3],d)-A)-L
        S=[s for s in np.arange(-70,90,1.) if f(s)*f(s+1)<=0];print(q,round(x,2),g.round(),'tob',t.round(),'gs->',S,'o dy->',round(brentq(h,-200,200),1))
ver('h',(.82,10,140),(400,-900),[(0,(16,-4,-56,12,-10)),(.45,(12,-16,-6,-12,-3)),(1,(-14,-30,27,-6,6))])
ver('m',(.82,10,140),(400,-900),[(0,(6,14,-74,8,-16)),(.45,(6,4,-20,-8,-3)),(1,(-10,-14,20,-13,6))])
ver('h',(.82,10,170),(400,-900),[(0,(16,-4,-56,12,-10)),(.5,(8,-45,-36,30,-25)),(1,(-6,-95,-14,52,-38))])
ver('m',(.82,10,170),(400,-900),[(0,(6,14,-74,8,-16)),(.5,(2,-45,-52,28,-32)),(1,(-8,-100,-32,52,-46))])
