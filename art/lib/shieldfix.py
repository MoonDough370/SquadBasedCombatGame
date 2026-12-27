"""shieldfix.py: run after clips.py. Slides the shield off the forearm wherever a swing would push the arm through it."""
import numpy as np,json,glob,os,sys,pickle
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from rig import BONES,RIGS
from animview import pose
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro
W='/home/user/work/'; L=BONES.index('wpn_l'); AR=[BONES.index(b) for b in('hand_l','loarm_l','uparm_l')]; TBL=2; SH=('sword_shield','spear_shield','lance')
def units():
    for f in sorted(glob.glob(W+'units/*/meta.json')):
        m=json.load(open(f))
        if m['meta'].get('shield') and 'quad' not in m['meta']: yield m['name'],m
def depth(M,m,c,J):
    a=np.isin(M['wi'][:,0],AR); vh=np.c_[M['v'][a],np.ones(a.sum())]; wi,ww=M['wi'][a],M['ww'][a]; r=[r for r in m['ranges'] if r[0]=='shieldb'][0]; S=M['v'][r[1]:r[2]]-J[L]; rad=np.hypot(S[:,0],S[:,2]); y0=np.median(S[rad<rad.max()*.6][:,1]); hx,hz=np.abs(S[:,0]).max()*.95,np.abs(S[:,2]).max()*.95; o=[]
    for i in range(len(c['q'])):
        A=pose(m['rig'],c,i,J); p=np.einsum('vk,vkij,vj->vi',ww,A[wi],vh); q=(p-(A[L][:,:3]@J[L]+A[L][:,3]))@A[L][:,:3]; ins=(q[:,0]/hx)**2+(q[:,2]/hz)**2<1; o.append((y0-q[ins][:,1]).max() if ins.any() else 0)
    return np.maximum(np.array(o)+.006,0)
def fix(rig):
    U=[(np.load(W+f'units/{n}/mesh.npz'),m) for n,m in units() if m['rig']==rig]; f=W+f'clips/{rig}.pkl'; C=pickle.load(open(f,'rb')); J=np.array([RIGS[rig].J[b] for b in BONES]); mx=0; U=[({k:M[k] for k in('v','wi','ww')},m) for M,m in U]
    if not U: return
    for k,c in C.items():
        st=k.split(':')[0] if ':' in k else None
        if c.get('sf') or (st and st not in SH) or k in('climb','mdeath'): continue
        V=[u for u in U if not st or u[1]['meta']['style']==st] or U; d=np.max([depth(M,m,c,J) for M,m in V],0); d=np.minimum(d,.17); md='wrap' if c['loop'] else 'nearest'; d=gaussian_filter1d(maximum_filter1d(d,5,mode=md),1.2,mode=md)*(1 if st else .8)
        if c['loop']: d[-1]=d[0]
        c['t'][:,TBL,:3]+=Ro.from_quat(c['q'][:,L]).as_matrix()@np.array([0,-1.,0])*d[:,None]; c['sf']=1; mx=max(mx,d.max())
    if rig=='human':                                                          # the bolt lies in the groove of the crossbow
        p=BONES.index('prop'); dl=np.array(json.load(open(W+'units/ash_xbow/meta.json'))['meta']['rest'])[p]-J[p]
        for k,c in C.items():
            if k.startswith('xbow:') and not c.get('xf'): c['t'][:,4,:3]+=Ro.from_quat(c['q'][:,p]).as_matrix()@dl; c['xf']=1
    pickle.dump(C,open(f,'wb')); print(rig,'largest shift %.3f'%mx)
if __name__=='__main__':
    for r in sys.argv[1:]: fix(r)
