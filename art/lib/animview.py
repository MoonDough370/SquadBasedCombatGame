"""animview.py out.jpg res per unit@clip[@az] : film strip of frames"""
import sys,cv2,numpy as np,pickle,json
sys.path.insert(0,'/home/user/SquadBasedCombatGame/art/lib')
from rig import *
import quick,quad
from scipy.spatial.transform import Rotation as Ro
W='/home/user/work/units'
TB=[IX[b] for b in('pelvis','wpn_r','wpn_l','aux','prop')]
def pose(rig,c,i,J=None,PAR=PAR,TB=TB):
    pos=J if J is not None else np.array([RIGS[rig].J[b] for b in BONES]); R=Ro.from_quat(c['q'][i]).as_matrix(); A=np.zeros((32,3,4))
    for b in range(32):
        p=PAR[b]; t=pos[b]-(pos[p] if p>=0 else 0); sc=1.
        if b in TB: k=TB.index(b); t=c['t'][i,k,:3]; sc=c['t'][i,k,3]
        if p<0: A[b,:,:3]=R[b]*sc; A[b,:,3]=t
        else: A[b,:,:3]=A[p,:,:3]@R[b]*sc; A[b,:,3]=A[p,:,:3]@t+A[p,:,3]
    S=A.copy(); S[:,:,3]=A[:,:,3]-np.einsum('bij,bj->bi',A[:,:,:3],pos); return S
def skin(name,c,i):
    d=f'{W}/{name}'; M=dict(np.load(d+'/mesh.npz')); m=json.load(open(d+'/meta.json')); S=pose(m['rig'],c,i,np.array(m['meta']['rest']) if 'rest' in m['meta'] else None,*((quad.QP,[1]) if 'quad' in m['meta'] else ())); X=np.einsum('vk,vkij->vij',M['ww'],S[M['wi']]); M['v']=np.einsum('vij,vj->vi',X[:,:,:3],M['v'])+X[:,:,3]; M['n']=np.einsum('vij,vj->vi',X[:,:,:3],M['n']); return M
def f(a):
    n,clip,i,az,sc,tz,res=a; m=json.load(open(f'{W}/{n}/meta.json')); C=pickle.load(open(f'/home/user/work/clips/{"q_"+n if "quad" in m["meta"] else m["rig"]}.pkl','rb'))[clip]; i=int(round(i*(len(C['q'])-1))); return quick.view(n,az,sc,tz,8,res,.85,M=skin(n,C,i))
if __name__=='__main__':
    from multiprocessing import Pool
    out,res,per=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); J=[]
    for a in sys.argv[4:]:
        q=a.split('@'); az=float(q[2]) if len(q)>2 else 40; m=json.load(open(f'{W}/{q[0]}/meta.json')); h=RIGS[m['rig']].J['headtop'][2] if 'quad' not in m['meta'] else m['meta']['saddle'][2]*1.2
        for i in np.linspace(0,1,per): J.append((q[0],q[1],i,az,h*1.75,h*.62,res))
    with Pool(3) as p: ims=p.map(f,J,chunksize=1)
    cv2.imwrite(out,np.vstack([np.hstack(ims[i:i+per]) for i in range(0,len(ims),per)]),[cv2.IMWRITE_JPEG_QUALITY,86])
