"""how far arms push through the front of the shield, per unit and clip"""
import numpy as np,json,glob,sys,pickle
sys.path[:0]=['/home/user/SquadBasedCombatGame/art/lib']
from rig import BONES,RIGS
from animview import pose
W='/home/user/work/'; L=BONES.index('wpn_l'); AR=[BONES.index(b) for b in('hand_l','loarm_l','uparm_l')]
for f in sorted(glob.glob(W+'units/*/meta.json')):
    m=json.load(open(f)); n=m['name']; st=m['meta'].get('style')
    if not m['meta'].get('shield') or 'quad' in m['meta']: continue
    M=np.load(W+f'units/{n}/mesh.npz'); J=np.array([RIGS[m['rig']].J[b] for b in BONES]); C=pickle.load(open(W+f'clips/{m["rig"]}.pkl','rb')); a=np.isin(M['wi'][:,0],AR); v=M['v'][a]; wi,ww=M['wi'][a],M['ww'][a]; vh=np.c_[v,np.ones(len(v))]
    r=[r for r in m['ranges'] if r[0]=='shield' and M['wi'][r[1],0]==L][0]; S=M['v'][r[1]:r[2]]-J[L]; rad=np.hypot(S[:,0],S[:,2]); y0=np.median(S[rad<rad.max()*.5][:,1]); rr=min(np.abs(S[:,0]).max(),np.abs(S[:,2]).max())*.8; out=[]
    for k,c in C.items():
        if not k.startswith(st+':') or k.startswith(('death','mdeath','climb','knock')): continue
        w=0; at=0; g=[]
        for i in range(0,len(c['q']),2):
            A=pose(m['rig'],c,i,J); p=np.einsum('vk,vkij,vj->vi',ww,A[wi],vh); q=(p-(A[L][:,:3]@J[L]+A[L][:,3]))@A[L][:,:3]; ins=np.hypot(q[:,0],q[:,2])<rr; d=(y0-q[ins][:,1]).max() if ins.any() else 0; g.append(d)
            if d>w: w=d; at=i
        if w>.015: out.append((round(w*100,1),k.split(':')[-1],at,len(c['q'])))
    print(n,sorted(out,reverse=True)[:12],len(out))
