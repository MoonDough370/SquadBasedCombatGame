"""stage 3: bake.py <body|sword> <size> <k> <n> - texels of every k-th piece; bake.py <which> <size> merge"""
import sys,os,glob,numpy as np,time
W=os.environ['SK_WORK']; which,size=sys.argv[1],int(sys.argv[2])
def u8(a): return np.clip(a*255+.5,0,255).astype(np.uint8)
def merge():
    import cv2; col=np.zeros((size*size,3)); nor=np.zeros((size*size,3)); nor[:]=(.5,.5,1); orm=np.zeros((size*size,3)); orm[:]=(1,.8,0); em=np.zeros((size*size,3)); m=np.zeros(size*size,bool)
    for f in glob.glob(f'{W}/bake/{which}_*.npz'):
        d=np.load(f); i=d['i']; col[i]=d['col']/255.; nor[i]=d['nor']/255.; orm[i]=d['orm']/255.; em[i]=d['em']/255.; m[i]=1
    M=m.reshape(size,size).astype(np.uint8); dst,lab=cv2.distanceTransformWithLabels(1-M,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); ys,xs=np.where(M); lut=np.zeros(lab.max()+1,int); lut[lab[ys,xs]]=ys*size+xs; q=np.where((dst<24)|(M>0),lut[lab],-1).ravel(); av=col[m].mean(0)
    os.makedirs(W+'/tex',exist_ok=True)
    for n,a,b in(('color',col,av),('normal',nor,(.5,.5,1)),('orm',orm,(1,.8,0)),('emissive',em,(0,0,0))): a=np.where(q[:,None]>=0,a[np.maximum(q,0)],b).reshape(size,size,3); a=u8(a)[...,::-1]; cv2.imwrite(f'{W}/tex/{which}_{n}.png',a[:size//4] if which=='sword' else a)
    print(which,'merged coverage %.2f'%m.mean())
if sys.argv[3]=='merge': merge(); sys.exit()
from sculpt import *; from atlas import raster; from embreex import rtcore_scene as rs; from embreex.mesh_construction import TriangleMesh; from scipy.spatial import cKDTree
k,N=int(sys.argv[3]),int(sys.argv[4]); t0=time.time(); D=np.load(f'{W}/{which}.npz'); v,n,uv,F,T,sg,pc=(D[a] for a in('v','n','uv','F','T','sg','piece'))
tid=np.full((size,size),-1,np.int32); bc=raster(uv*size,F.astype(np.int64),size,tid); tid=tid.ravel(); bc=bc.reshape(-1,2); own=np.where(tid>=0)[0]; pt=pc[tid[own]]
ids,cn=np.unique(pt,return_counts=True); cost=cn*np.array([.3+len(LIST[i][1].p)**.5 for i in ids]); o=np.argsort(-cost); load=np.zeros(N); mine=[]
for q in o: j=int(load.argmin()); load[j]+=cost[q]; mine+=[ids[q]] if j==k else []
sc=rs.EmbreeScene(); vs,fs_,n0=[],[],0
for f in sorted(glob.glob(W+'/p/*.npz')):
    d=np.load(f); nm=str(d['name']); 
    if (nm in('blade','hilt','grip'))==(which=='sword') and nm!='eyes': vs.append(d['hv']); fs_.append(d['hF']+n0); n0+=len(d['hv'])
TriangleMesh(sc,np.vstack(vs).astype(np.float32),np.vstack(fs_).astype(np.int32)); rng=np.random.default_rng(1+k); NR=40
def occl(p,nn):
    a=np.zeros(len(p)); c=np.zeros(len(p)); t1=nrm_(np.cross(nn,np.where(np.abs(nn[:,2:])<.9,[[0,0,1.]],[[1.,0,0]]))); t2=np.cross(nn,t1); rot_=rng.random(len(p))
    for i in range(NR):
        u=((i+.5)/NR+rot_)%1; r=np.sqrt(u); ph=2*np.pi*((i*.618034+rot_*7.3)%1); d=t1*(r*np.cos(ph))[:,None]+t2*(r*np.sin(ph))[:,None]+nn*np.sqrt(1-u)[:,None]; h=np.asarray(sc.run((p+nn*.0006).astype(np.float32),d.astype(np.float32),query='DISTANCE',dists=np.full(len(p),.30,np.float32)),float); h=np.where((h<=0)|(h>=.2999),9,h)
        a+=np.clip(1-h/.28,0,1)**.7*(h<9); c+=np.clip(1-h/.016,0,1)*(h<9)
    return 1-a/NR,1-c/NR
def nrm_(a): return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
os.makedirs(W+'/bake',exist_ok=True); O=[]
for i in mine:
    nm,S,spec,m=LIST[i]; f=S.done(); c=context(i,nm,m,f); thin=(.0007 if nm[:3] in('uln','rad','fib','mc_','ph_','toe','mt1','mt2','mt3','mt4','mt5') or nm[:3]=='rib' else 0); hi=Field(f.P,f.G,lambda X:mats.disp(c,X,True)-thin,0); lo_=Field(f.P,f.G,lambda X:mats.disp(c,X,False)-thin,0)
    I=own[pt==i]; fa=F[tid[I]]; b=np.stack([1-bc[I].sum(1),bc[I,0],bc[I,1]],1)[...,None].astype(float); p=(v[fa]*b).sum(1); nn=nrm_((n[fa]*b).sum(1)); tt=(T[tid[I]]*b).sum(1); tt=nrm_(tt-nn*(tt*nn).sum(1,keepdims=True)); bt=np.cross(nn,tt)*sg[tid[I],0][:,None]; p0=p.copy()
    for _ in range(4): p=p-nn*np.clip(lo_(p),-.0015,.0015)[:,None]
    far=np.linalg.norm(p-p0,axis=1)>.0045; p[far]=p0[far]; g=grad(hi,p,.00022 if m!='steel' else .0004); bad=(g*nn).sum(1)<.12; g[bad]=nn[bad]
    e=.0022; b0=lo_(p); cur=sum(lo_(p+d)+lo_(p-d) for d in np.eye(3)*e)/6-b0; cur=cur/e*(3.4 if m in('bone','tooth') else 2.4)-(.10 if m=='bone' else .02)
    s=rng.permutation(len(p))[:max(200,len(p)//5)]; a,cv=occl(p[s],nrm_(nn[s]*.5+g[s]*.5)); kd=cKDTree(p[s]+nn[s]*.004); dq,jq=kd.query(p+nn*.004,k=min(5,len(s))); w=1/(dq+2e-4); w/=w.sum(1,keepdims=True); a=(a[jq]*w).sum(1); cv=(cv[jq]*w).sum(1)
    col,ro,me,em=mats.shade(c,p,g,a,cv,cur); ts=np.stack([(g*tt).sum(1),(g*bt).sum(1),(g*nn).sum(1)],1); O.append((I,u8(col),u8(ts*.5+.5),u8(np.stack([np.clip(a*1.08,0,1)*(.6+.4*cv),ro,me],1)),u8(em)))
np.savez(f'{W}/bake/{which}_{k}.npz',**{q:np.concatenate([o[j] for o in O]) for j,q in enumerate(('i','col','nor','orm','em'))}); print(which,k,len(mine),'pieces',sum(len(o[0]) for o in O),'texels %.0fs'%(time.time()-t0))
