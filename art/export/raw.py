"""raw.py [names]: npz/pickle -> raw little endian arrays in game axes (Y up, front +Z) for pack.mjs"""
import sys,json,os,pickle,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../lib')
import quad; from rig import BONES,PAR
W='/home/user/work'; os.makedirs(W+'/raw',exist_ok=True)
ax=lambda p:np.stack([p[...,0],p[...,2],-p[...,1]],-1)
QKIND=dict(horse='horse',warhorse='horse',wolf='wolf',stag='stag',boar='boar',skhorse='horse')
def unit(n):
    d=f'{W}/units/{n}/'; M=np.load(d+'mesh.npz'); m=json.load(open(d+'meta.json')); mt=dict(m['meta']); v,nn=ax(M['v']),ax(M['n']); lo,hi=v.min(0),v.max(0); ext=(hi-lo).max()/65534; q=np.round((v-(lo+hi)/2)/ext/1).astype(np.int16)
    w=M['ww']; b=np.round(w*255).astype(int); b[:,0]+=255-b.sum(1); rest=ax(np.array(mt.pop('rest'))); wi=M['wi']; H=dict(name=n,rig=m['rig'],center=((lo+hi)/2).tolist(),scale=float(ext),lo=lo.tolist(),hi=hi.tolist(),rest=np.round(rest,5).tolist(),par=quad.QP if 'quad' in mt else PAR,meta=mt,nv=len(v))
    if 'quad' not in mt:
        for s,i in(('r',24),('l',25)):
            k=(wi[:,0]==i)&(w[:,0]>.9)
            if k.sum()>3: p=v[k]-rest[i]; H['wpn_'+s]=dict(lo=np.round(p.min(0),3).tolist(),hi=np.round(p.max(0),3).tolist())
        H['height']=float(rest[6][1]+.24*(rest[6][1]/1.6))
    open(f'{W}/raw/{n}.bin','wb').write(b''.join(np.ascontiguousarray(a).tobytes() for a in(np.concatenate([q,np.zeros((len(q),1),np.int16)],1),np.concatenate([np.round(nn*127).astype(np.int8),np.zeros((len(q),1),np.int8)],1),np.round(np.clip(M['uv'],0,1)*65535).astype(np.uint16),wi.astype(np.uint8),b.astype(np.uint8),M['F'].astype(np.uint32)))); H['nf']=len(M['F']); json.dump(H,open(f'{W}/raw/{n}.json','w'))
    nor=cv2.imread(d+'nor.png'); orm=cv2.imread(d+'orm.png'); msk=cv2.imread(d+'msk.png',0); nor[...,0]=orm[...,2]; orm[...,2]=msk; cv2.imwrite(f'{W}/raw/{n}_n.png',nor); cv2.imwrite(f'{W}/raw/{n}_o.png',cv2.resize(orm,(512,512),interpolation=cv2.INTER_AREA)); cv2.imwrite(f'{W}/raw/{n}_c.png',cv2.imread(d+'col.png'))
def clips(f):
    C=pickle.load(open(f'{W}/clips/{f}.pkl','rb')); o=0; H={}; A=[]; T=[]
    for k,c in C.items():
        q=c['q']; q=np.stack([q[...,0],q[...,2],-q[...,1],q[...,3]],-1); t=np.concatenate([ax(c['t'][...,:3]),c['t'][...,3:]],-1); mk={a:(float(b) if not isinstance(b,(list,tuple)) else [float(x) for x in b]) for a,b in c['marks'].items() if a!='loop'} if isinstance(c['marks'],dict) else {}
        H[k]=dict(o=o,n=len(q),dur=round(float(c['dur']),4),loop=int(bool(c['loop'])),**{a:(round(b,4) if not isinstance(b,list) else b) for a,b in mk.items()}); o+=len(q); A.append(np.round(q*32767).astype(np.int16)); T.append(np.round(np.clip(t*8192,-32767,32767)).astype(np.int16))
    open(f'{W}/raw/clip_{f}.bin','wb').write(np.concatenate(A).tobytes()+np.concatenate(T).tobytes()); json.dump(dict(frames=o,clips=H,fps=20),open(f'{W}/raw/clip_{f}.json','w')); print(f,o,'frames',len(H))
if __name__=='__main__':
    for n in sys.argv[1:]: clips(n[5:]) if n.startswith('clip_') else unit(n)
