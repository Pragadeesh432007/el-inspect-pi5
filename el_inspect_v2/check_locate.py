"""Honest check of the localisation without box labels: hide the box and see if the class score falls more than
when a random box of the same size is hidden (deletion test). Also checks that class scores are unchanged."""
import json, time, sys
import numpy as np, onnxruntime as ort
from locate import Locator, SIZE
d="./"; X=np.load(d+"sample_x.npy"); Y=np.load(d+"sample_y.npy"); C=json.load(open(d+"classes.json")); T=json.load(open(d+"thresholds_int8.json"))
a=ort.InferenceSession(d+"pvel_int8.onnx"); b=ort.InferenceSession(d+"pvel_int8_loc.onnx"); L=Locator(d+"head.npz")
pre=lambda c:((c.astype(np.float32)/255-.449)/.226)[None,None]
sg=lambda z:1/(1+np.exp(-z))
rng=np.random.default_rng(0); diff=0; rows={}; good_fa=0; P=[]
def hide(c,bx):
    c=c.copy(); x0,y0,x1,y1=bx; m=np.ones(c.shape,bool); m[y0:y1,x0:x1]=0
    # fill with the row/column pattern of the rest of the cell, so busbars continue through the patch
    med=np.median(c); col=np.array([np.median(c[m[:,x],x]) if m[:,x].any() else med for x in range(SIZE)]); row=np.array([np.median(c[y,m[y]]) if m[y].any() else med for y in range(SIZE)])
    c[y0:y1,x0:x1]=np.clip(row[y0:y1,None]+col[None,x0:x1]-med,0,255); return c
for i,c in enumerate(X):
    z0=a.run(None,{a.get_inputs()[0].name:pre(c)})[0][0]; z,f=b.run(None,{b.get_inputs()[0].name:pre(c)}); z=z[0]; diff=max(diff,abs(z-z0).max()); p=sg(z); P.append(p)
    for k,n in enumerate(C):
        if Y[i,k] and p[k]>=T[n]:
            bx=L.box(L.heatmap(f,k)); 
            if bx is None: rows.setdefault(n,[]).append((np.nan,)*3); continue
            w,h=bx[2]-bx[0],bx[3]-bx[1]; q=sg(b.run(None,{b.get_inputs()[0].name:pre(hide(c,bx))})[0][0])[k]
            rs=[]
            for _ in range(4):
                x0,y0=rng.integers(0,SIZE-w+1),rng.integers(0,SIZE-h+1); rs.append(sg(b.run(None,{b.get_inputs()[0].name:pre(hide(c,[x0,y0,x0+w,y0+h]))})[0][0])[k])
            rows.setdefault(n,[]).append((p[k]-q,p[k]-np.mean(rs),w*h/SIZE**2))
P=np.array(P); print("max change in class scores:",diff)
out={"score_change":float(diff),"classes":{}}
for n,r in rows.items():
    r=np.array(r); k=C.index(n); s=dict(n=len(r),no_box=int(np.isnan(r[:,0]).sum()),drop_box=round(float(np.nanmean(r[:,0])),3),drop_random=round(float(np.nanmean(r[:,1])),3),box_beats_random=int(np.nansum(r[:,0]>r[:,1])),mean_area=round(float(np.nanmean(r[:,2])),3)); out["classes"][n]=s; print(n,s)
thr=np.array([T[n] for n in C]+[T["DEFECTIVE"]]); hit=(P>=thr); de=hit.any(1); g=Y.sum(1)==0
print("caught",de[~g].sum(),"of",(~g).sum(),"false alarms",de[g].sum(),"of",g.sum()); print("recall per class",{n:f"{(hit[:,k]&(Y[:,k]>0)).sum()}/{Y[:,k].sum()}" for k,n in enumerate(C)})
json.dump(out,open("locate_check.json","w"),indent=1)
