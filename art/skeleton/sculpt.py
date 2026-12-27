"""stage 1: sculpt.py <k> <n>  - high mesh, low mesh and weights for every k-th piece of n -> $SK_WORK/p/*.npz"""
import sys,os,numpy as np,time
from gear import *; import surface as mats, fast_simplification as fs
from layout import IX,NAMES
W=os.environ.get('SK_WORK','/tmp/sk'); os.makedirs(W+'/p',exist_ok=True)
TRI=dict(skull=9000,mandible=2200,teeth_u=1300,teeth_l=1250,pelvis=3000,sternum=560,discs=420,eyes=240,pauldron=1700,lame0=480,lame1=520,bracer=1100,bracer_straps=300,greave=1200,greave_straps=300,shinwrap=1300,armwrap=1000,baldric=760,baldric_iron=520,belt=1000,belt_iron=1150,cowl=3000,arrow=60,fletching=150,blade=620,hilt=900,grip=700)
PRE=dict(L=420,T=330,C=300,rib=250,clavicle=170,scapula=720,humerus=560,ulna=360,radius=380,carpus=520,mc=84,ph=78,femur=760,patella=120,tibia=560,fibula=170,tarsus=860,mt=100,toe=150,knee=300,patl=130,hip=200,ankle=220,shoulder=200,elbow=230,wrist=210,membrane=170,masseter=150,nape=240,sacro=140)
def budget(n):
    if n in TRI: return TRI[n]
    k=n.split('_')[0].rstrip('0123456789') if n[0].islower() else n[0]; return PRE[k]
RES=dict(steel=.0006,tooth=.00055,iron=.0009,leather=.0010,rag=.0009,sinew=.0009,cloth=.0012,eye=.0009,wood=.0007)
def res(n,m): return .0009 if m=='bone' and n in('skull','mandible') else .0007 if n[:2] in('mc','ph','to','mt','ca') else .0006 if n=='fletching' else RES.get(m,.0011)
def context(i,n,m,f): a=f.P[f.P[:,1]==0]; q=np.vstack([a[:,3:6]]); q=q-q.mean(0); ax=np.linalg.svd(q,full_matrices=False)[2][0] if len(q)>2 else V(0,0,1); return mats.Ctx(n,m,ax,EYES if n=='skull' else None,0 if n in('skull','mandible') else i%37)
LIST=ALL+SWORD
def weights(spec,p):
    d=spec(p) if callable(spec) else spec; w=np.zeros((len(p),len(NAMES)))
    for b,v in d.items(): w[:,IX[b]]+=v
    i=np.argsort(-w,1)[:,:4]; q=np.take_along_axis(w,i,1); return i.astype(np.uint8),q/q.sum(1,keepdims=True)
if __name__=='__main__':
    k,N=int(sys.argv[1]),int(sys.argv[2]); only=sys.argv[3:]
    for i,(n,S,spec,m) in enumerate(LIST):
        if i%N!=k or (only and n not in only): continue
        t=time.time(); f=S.done(); c=context(i,n,m,f); f.disp=lambda X:mats.disp(c,X,False)-(.0007 if n[:3] in('uln','rad','fib','mc_','ph_','toe','mt1','mt2','mt3','mt4','mt5') or n[:3]=='rib' else 0); f.amp=mats.AMP[m]; v,F=mesh(f,res(n,m),1); v,F=biggest(v,F,.05 if n not in('eyes',) else .01)
        T=budget(n); v2,F2=v,F
        for q in((min(T*6,len(F)-10)),T):
            if len(F2)>q: v2,F2=fs.simplify(v2.astype(np.float32),F2.astype(np.int32),target_count=int(q),agg=3)
        v2=np.asarray(v2,float); F2=np.asarray(F2,int); a=np.linalg.norm(np.cross(v2[F2[:,1]]-v2[F2[:,0]],v2[F2[:,2]]-v2[F2[:,0]]),axis=1); F2=F2[a>1e-11]; u,j=np.unique(F2,return_inverse=True); v2=v2[u]; F2=j.reshape(-1,3); wi,ww=weights(spec,v2)
        hv,hF=v,F
        if len(F)>40000: hv,hF=fs.simplify(v.astype(np.float32),F.astype(np.int32),target_count=40000 if n!='skull' else 120000,agg=5)
        np.savez(f'{W}/p/{i:03d}.npz',v=v2,F=F2,wi=wi,ww=ww,hv=np.asarray(hv,np.float32),hF=np.asarray(hF,np.int32),name=n,mat=m); 
        if len(F2)>T*1.4 or time.time()-t>12: print(n,len(F),'->',len(F2),'target',T,'%.1fs'%(time.time()-t),flush=True)
