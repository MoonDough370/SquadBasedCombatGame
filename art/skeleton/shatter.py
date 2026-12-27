"""The collapse: a keyed hit, then every bone becomes a rigid body (Bullet, inside Blender) and falls apart. Played backwards with new timing it is the resurrection."""
import bpy,os,numpy as np
from mathutils import Matrix,Quaternion
from layout import *
import motion
W=os.environ.get('SK_WORK','/tmp/sk'); FPS=motion.FPS
BODY={'pelvis':['pelvis','spine1'],'chest':['chest','spine2','clav_l','clav_r'],'neck':['neck'],'head':['head'],'jaw':['jaw'],'wpn_r':['wpn_r']}
for l in 'lr': BODY.update({'uparm_'+l:['uparm_'+l],'loarm_'+l:['loarm_'+l],'hand_'+l:['hand_'+l]+[f'{f}{i}_{l}' for f in FN for i in(1,2,3)],'thigh_'+l:['thigh_'+l],'calf_'+l:['calf_'+l],'foot_'+l:['foot_'+l,'toe_'+l]})
MASS=dict(chest=7,pelvis=5,head=3.2,wpn_r=1.6,jaw=.5,neck=.8,thigh=1.6,calf=1.3,foot=.7,uparm=1.1,loarm=.9,hand=.5)
KEYS=[(0,{}),(.09,dict(sp=(10,-26,6),pr=(-8,-12,0),pv=(0,-.08,-.07),hd=(10,-34,6),hr=(.84,.12,.06),hl=(-.80,.24,.10),cw=1.,jaw=1.2)),(.20,dict(sp=(4,-22,-4),pr=(-10,-9,2),pv=(0,-.10,-.06),hd=(-6,-36,-6),hr=(.86,.08,.10),hl=(-.82,.18,.14),jaw=1.3)),(.30,dict(sp=(8,-24,4),hd=(6,-38,6),pv=(0,-.10,-.055),gr=.7)),(.40,dict(sp=(-2,-20,-3),hd=(-3,-34,-4),pv=(0,-.09,-.07),gr=.35))]
def meshes(D,P):
    z=np.load(W+'/body.npz'); s=np.load(W+'/sword.npz'); V=np.vstack([z['v'],s['v']]); wi=np.vstack([z['wi'],s['wi']]); ww=np.vstack([z['ww'],s['ww']]); dom=np.take_along_axis(wi,ww.argmax(1)[:,None],1)[:,0]; o={}
    for b,m in BODY.items():
        ids=[IX[q] for q in m]; k=np.isin(dom,ids); v=V[k]; d=dom[k]; h=IX[b]; w=np.einsum('vij,vj->vi',D[d],v-HEAD[d])+P[d]; o[b]=(w-P[h])@D[h]         # in the body's own frame, fingers curled as they are; origins sit at the centre of mass
    return o
def simulate(dur=2.9,seed=4):
    c=motion.bake(KEYS,motion.READY,.40,amt=1.5,cloth=False); D0,P0=c['D'],c['P']; n0=len(D0); N=int(dur*FPS)+1; rng=np.random.default_rng(seed); S=bpy.context.scene; S.render.fps=FPS; S.frame_start=1; S.frame_end=N; bpy.ops.rigidbody.world_add(); rw=S.rigidbody_world; col=bpy.data.collections.new('RB'); S.collection.children.link(col); rw.collection=col; cc=bpy.data.collections.new('RC'); S.collection.children.link(cc); rw.constraints=cc; rw.substeps_per_frame=30; rw.solver_iterations=40; rw.point_cache.frame_start=1; rw.point_cache.frame_end=N; O={}; M=meshes(D0[-1],P0[-1]); cen=P0[-1][IX['pelvis']]; CM={b:v.mean(0) for b,v in M.items()}
    def rb(o,kind,mass,shape,fr,bo,ld,ad): bpy.context.view_layer.objects.active=o; o.rigid_body.type=kind; r=o.rigid_body; r.mass=mass; r.collision_shape=shape; r.friction=fr; r.restitution=bo; r.linear_damping=ld; r.angular_damping=ad; r.use_margin=True; r.collision_margin=.002; return r
    me=bpy.data.meshes.new('floor'); me.from_pydata([(-4,-4,-.5),(4,-4,-.5),(4,4,-.5),(-4,4,-.5),(-4,-4,.5),(4,-4,.5),(4,4,.5),(-4,4,.5)],[],[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]); f=bpy.data.objects.new('floor',me); f.location=(0,0,-.5); col.objects.link(f); rb(f,'PASSIVE',1,'BOX',.75,.18,0,0).collision_collections=[True]*20
    for b,v in M.items():
        k_=.94 if b in('head','chest','pelvis','wpn_r') else .86; v=v.mean(0)+(v-v.mean(0))*k_          # parts meet the floor only: neighbours start out interlocked and the solver would throw them apart
        me=bpy.data.meshes.new('rb_'+b); me.from_pydata((v-CM[b])[np.random.default_rng(0).permutation(len(v))[:1500]].tolist(),[],[]); o=bpy.data.objects.new('rb_'+b,me); col.objects.link(o); o.rotation_mode='QUATERNION'; h=IX[b]
        com=P0[-1][h]+D0[-1][h]@v.mean(0); out=(com-cen)*np.array([1,1,0]); out=out/(np.linalg.norm(out)+.12); vel=out*rng.uniform(.25,.85)+np.array([rng.normal(0,.15),.25+rng.normal(0,.15),rng.uniform(-.2,.5)]); w=rng.normal(0,2.2,3)
        if b in('pelvis','chest','neck'): vel=np.array([0,.25,-.3]); w=np.array([-.6,.2,.3])
        if b=='head': vel=np.array([.25,-.55,1.7]); w=np.array([4.5,1.5,2.])
        if b=='jaw': vel=np.array([-.3,-.8,.4]); w=np.array([-5,1,2.])
        if b=='wpn_r': vel=np.array([-.8,-.35,.9]); w=np.array([1.5,2.5,1.])
        if b[:4] in('thig','calf','foot'): vel=vel*.45
        prev=None
        for i in range(n0+2):
            k=min(i,n0-1); R=D0[k][h]; p=P0[k][h]
            if i>=n0: t=(i-n0+1)/FPS; q=motion.axang(w,np.linalg.norm(w)*t); c_=v.mean(0); p=P0[-1][h]+D0[-1][h]@c_+vel*t-q@D0[-1][h]@c_; R=q@R
            Q=Matrix(R.tolist()).to_quaternion()
            if prev is not None and Q.dot(prev)<0: Q.negate()
            prev=Q; o.location=p+R@CM[b]; o.rotation_quaternion=Q; o.keyframe_insert('location',frame=i+1); o.keyframe_insert('rotation_quaternion',frame=i+1)
        r=rb(o,'ACTIVE',MASS.get(b,MASS.get(b.split('_')[0],1)),'CONVEX_HULL',.7,.22,.05,.22); r.collision_collections=[q==len(O) for q in range(20)]; r.kinematic=True; o.keyframe_insert('rigid_body.kinematic',frame=n0+2); r.kinematic=False; o.keyframe_insert('rigid_body.kinematic',frame=n0+3); O[b]=o
        o.animation_data.action.layers[0].strips[0].channelbags[0]
    S.frame_set(1); bpy.context.view_layer.update()
    for a,b,j in(('pelvis','chest','spine2'),('chest','neck','neck')):
        e=bpy.data.objects.new('j_'+j,None); cc.objects.link(e); k=IX[j]; e.location=P0[0][k]; bpy.context.view_layer.objects.active=e; e.select_set(True); 
        if e.rigid_body_constraint is None: bpy.ops.rigidbody.constraint_add(type='POINT')
        q=e.rigid_body_constraint; q.type='POINT'; q.object1=O[a]; q.object2=O[b]; q.disable_collisions=True; e.select_set(False); e.parent=O[a]; e.matrix_parent_inverse=O[a].matrix_world.inverted()
    D=np.tile(np.eye(3),(N,NB_,1,1)); P=np.zeros((N,NB_,3)); rel={x:(D0[-1][IX[b]].T@D0[-1][IX[x]],D0[-1][IX[b]].T@(P0[-1][IX[x]]-P0[-1][IX[b]])) for b,m in BODY.items() for x in m}
    for i in range(N):
        S.frame_set(i+1); dg=bpy.context.evaluated_depsgraph_get()
        if i<n0: D[i],P[i]=D0[i],P0[i]; continue
        for b,m in BODY.items():
            X=np.array(O[b].evaluated_get(dg).matrix_world); R=X[:3,:3]; R=R/np.linalg.norm(R,axis=0)
            for x in m: r,o=rel[x]; D[i,IX[x]]=R@r; P[i,IX[x]]=X[:3,3]+R@(o-CM[b])
        s1,pv,s2=IX['spine1'],IX['pelvis'],IX['spine2']; a=Matrix(D[i,pv].tolist()).to_quaternion(); b_=Matrix(D[i,s2].tolist()).to_quaternion(); D[i,s1]=np.array(a.slerp(b_,.5).to_matrix()); P[i,s1]=(P[i,pv]+D[i,pv]@motion.REL[s1]+P[i,s2]-D[i,s1]@motion.REL[s2])/2
        w=IX['wpn_l']; h=IX['hand_l']; D[i,w]=D[i,h]; P[i,w]=P[i,h]+D[i,h]@motion.REL[w]; D[i,0]=np.eye(3)
    return D,P,n0
NB_=len(NAMES)
def settle(D,P):
    """nothing may sink: lift single bodies whose lowest vertex is under the floor"""
    z=[np.load(f'{W}/{q}.npz') for q in('body','sword')]; V,wi,ww=(np.vstack([a[k] for a in z]) for k in('v','wi','ww')); dom=np.take_along_axis(wi,ww.argmax(1)[:,None],1)[:,0]
    for b,m in BODY.items():
        ids=[IX[q] for q in m]; k=np.where(np.isin(dom,ids))[0]; d=dom[k]; v=V[k]-HEAD[d]
        for i in range(len(D)):
            lo=(np.einsum('vj,vj->v',D[i][d][:,2],v)+P[i][d][:,2]).min()
            if lo<0: P[i,ids,2]-=lo
def make():
    D,P,n0=simulate(); settle(D[n0:],P[n0:]); d2,p2=D.copy(),P.copy(); motion.sim_cloth(d2,p2,False,0.); np.savez(W+'/death_shatter.npz',D=d2,P=p2,dur=(len(D)-1)/FPS)
    # resurrection: rattle on the ground, a slow stir, then everything flies home
    T=2.7; N=int(T*FPS)+1; t=np.linspace(0,T,N); src=np.interp(t,[0,.45,1.05,1.55,1.95,2.25,2.7],[len(D)-1,len(D)-1,len(D)*.62,n0+13,n0+2,n0-3,0]); from scipy.interpolate import PchipInterpolator as PI; src=PI([0,.45,1.05,1.55,1.95,2.25,2.7],[len(D)-1,len(D)-1.5,len(D)*.60,n0+13,n0+2,n0-4,0])(t); rng=np.random.default_rng(2); Dr=np.zeros((N,)+D.shape[1:]); Pr=np.zeros((N,)+P.shape[1:]); body={x:b for b,m in BODY.items() for x in m}
    from scipy.spatial.transform import Rotation as Ro,Slerp
    for i,s in enumerate(src):
        a=int(np.clip(np.floor(s),0,len(D)-2)); f=np.clip(s-a,0,1); Pr[i]=P[a]*(1-f)+P[a+1]*f; r0=Ro.from_matrix(D[a]); r1=Ro.from_matrix(D[a+1]); Dr[i]=(r0*Ro.from_rotvec((r0.inv()*r1).as_rotvec()*f)).as_matrix()
        amp=np.interp(t[i],[0,.08,.45,1.05,1.3],[0,.5,1,.6,0])
        if amp>0:
            for b,m in BODY.items():
                g=rng.normal(0,.022*amp,3); q=motion.axang(g,np.linalg.norm(g)); c=Pr[i][IX[b]].copy(); u=abs(rng.normal(0,.0035*amp))
                for x in m: Dr[i,IX[x]]=q@Dr[i,IX[x]]; Pr[i,IX[x]]=c+q@(Pr[i,IX[x]]-c)+np.array([0,0,u])
    settle(Dr,Pr); motion.sim_cloth(Dr,Pr,False,0.); np.savez(W+'/rise.npz',D=Dr,P=Pr,dur=T); print('shatter',len(D),'rise',N,'highest point after release %.2f m, furthest %.2f m, final'%(P[n0:,:,2].max(),np.abs(P[...,:2]).max()),{b:round(float(P[-1][IX[b],2]),2) for b in BODY})
def load(n):
    z=np.load(f"{W}/{ {'death_shatter':'death_shatter','rise_shatter':'rise'}[n]}.npz"); return dict(D=z['D'],P=z['P'],dur=float(z['dur']),loop=False,speed=0.)
if __name__=='__main__': bpy.ops.wm.read_factory_settings(use_empty=True); make()
