from a2_t5 import *
P,E=pickle.load(open('/tmp/a2_163.pkl','rb'));H,W=752,560
s=cv2.SIFT_create(3000,contrastThreshold=.02)
def ft(p,m):return s.detectAndCompute(cv2.cvtColor(p[...,:3].astype(np.uint8),cv2.COLOR_RGB2GRAY),m)
b=np.zeros((H,W),np.uint8);b[250:430,330:480]=255
k1,d1=ft(P[16],b)
for i in(0,2,4,6,8,10,12):
    k0,d0=ft(P[i],b);M=cv2.BFMatcher().knnMatch(d0,d1,k=2);G=[a for a,c in M if a.distance<.78*c.distance]
    A,q=cv2.estimateAffinePartial2D(np.float32([k0[m.queryIdx].pt for m in G]),np.float32([k1[m.trainIdx].pt for m in G]),ransacReprojThreshold=2.5);print(i,len(G),q.sum(),np.round(A,3).tolist())
