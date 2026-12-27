"""blend.py rig ... : one .blend per skeleton, every unit on it rigged and textured, with all of its animation clips as actions.
Textures stay in game/assets/units and are linked by relative path."""
import sys,os,json,pickle,glob,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE+'/../lib')
import bpy,quad; from bpy_extras import anim_utils
from mathutils import Matrix,Vector,Quaternion
from rig import BONES,PAR,RIGS
from scipy.spatial.transform import Rotation as Ro
W='/home/user/work'; TEX=os.path.normpath(HERE+'/../../game/assets/units'); OUT=os.path.normpath(HERE+'/../blend')
def metas(rig):
    o=[]
    for d in sorted(glob.glob(W+'/units/*/meta.json')):
        m=json.load(open(d)); n=m['name']; q='quad' in m['meta']
        if os.path.exists(f'{TEX}/{n}_c.webp') and (('q_'+n) if q else m['rig'])==rig: o.append((n,m['meta']))
    return o
def material(n):
    m=bpy.data.materials.new(n); m.use_nodes=True; t=m.node_tree; N,L=t.nodes,t.links; b=N['Principled BSDF']
    def img(s,ext,cs,y): i=N.new('ShaderNodeTexImage'); i.image=bpy.data.images.load(f'{TEX}/{n}_{s}.{ext}'); i.image.colorspace_settings.name=cs; i.location=(-900,y); return i
    c,o,k=img('c','webp','sRGB',300),img('o','jpg','Non-Color',0),img('n','jpg','Non-Color',-300)
    so,sn=N.new('ShaderNodeSeparateColor'),N.new('ShaderNodeSeparateColor'); L.new(o.outputs[0],so.inputs[0]); L.new(k.outputs[0],sn.inputs[0]); co=N.new('ShaderNodeCombineColor'); L.new(sn.outputs[0],co.inputs[0]); L.new(sn.outputs[1],co.inputs[1]); co.inputs[2].default_value=1; nm=N.new('ShaderNodeNormalMap'); L.new(co.outputs[0],nm.inputs['Color'])
    mu=N.new('ShaderNodeMix'); mu.data_type='RGBA'; mu.blend_type='MULTIPLY'; mu.inputs[0].default_value=.8; L.new(c.outputs[0],mu.inputs[6]); L.new(sn.outputs[2],mu.inputs[7]); L.new(mu.outputs[2],b.inputs['Base Color']); L.new(so.outputs[1],b.inputs['Roughness']); L.new(so.outputs[2],b.inputs['Metallic']); L.new(nm.outputs[0],b.inputs['Normal'])
    for i,(x,y) in enumerate(((so,(-560,0)),(sn,(-560,-300)),(co,(-380,-300)),(nm,(-200,-300)),(mu,(-300,300)))): x.location=y
    return m
def skeleton(n,names,par,pos):
    A=bpy.data.armatures.new(n+'_rig'); o=bpy.data.objects.new(n+'_rig',A); bpy.context.collection.objects.link(o); bpy.context.view_layer.objects.active=o; bpy.ops.object.mode_set(mode='EDIT'); E=[]
    for i,b in enumerate(names):
        e=A.edit_bones.new(b); e.head=pos[i]; ch=[j for j in range(32) if par[j]==i and np.linalg.norm(pos[j]-pos[i])>.03 and not names[j].startswith(('wpn','aux','prop','cape','saddle','mane'))]; mid=[j for j in ch if abs(pos[j][0]-pos[i][0])<.012]; t=pos[(mid or ch)[0]] if ch and i else None
        if t is None: p=par[i]; d=pos[i]-pos[p] if p>=0 else np.array([0,.25,0]); L=np.linalg.norm(d); t=pos[i]+(d/L*min(max(L*.5,.06),.14) if L>.02 else np.array([0,0,.09]))
        e.tail=t; e.roll=0
        if par[i]>=0: e.parent=E[par[i]]
        E.append(e)
    bpy.ops.object.mode_set(mode='OBJECT'); A.display_type='STICK'; return o
def mesh(n,o,names,x,move):
    M=np.load(f'{W}/units/{n}/mesh.npz'); v,F=M['v'],M['F']; v=v+np.einsum('vk,vkj->vj',M['ww'],move[M['wi']]);          # bows keep their own string and arrow rest points
    me=bpy.data.meshes.new(n); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index',F.ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(len(F))*3); me.update(calc_edges=True)
    u=me.uv_layers.new(name='UVMap'); uv=M['uv'][F.ravel()].copy(); uv[:,1]=1-uv[:,1] if FLIP else uv[:,1]; u.uv.foreach_set('vector',uv.ravel()); me.normals_split_custom_set_from_vertices(M['n']); ob=bpy.data.objects.new(n,me); bpy.context.collection.objects.link(ob); me.materials.append(material(n))
    G=[ob.vertex_groups.new(name=b) for b in names]; wi,ww=M['wi'],np.round(M['ww'],3)
    for k in range(4):
        key=wi[:,k]*2000+np.round(ww[:,k]*1000).astype(int); od=np.argsort(key,kind='stable'); ks=key[od]; cut=np.flatnonzero(np.diff(ks))+1
        for g in np.split(od,cut):
            w=ww[g[0],k]
            if w>.0015: G[wi[g[0],k]].add(g.tolist(),float(w),'ADD')
    ob.parent=o; md=ob.modifiers.new('Rig','ARMATURE'); md.object=o; o.location.x=x; return ob
def thin(y,tol):                                                             # keep only the keys a straight line can not replace
    n=len(y); keep=np.zeros(n,bool); keep[[0,-1]]=1; S=[(0,n-1)]
    while S:
        a,b=S.pop()
        if b-a<2: continue
        l=y[a]+(y[b]-y[a])*(np.arange(a,b+1)-a)/(b-a); e=np.abs(y[a:b+1]-l); k=int(e.argmax())
        if e[k]>tol: keep[a+k]=1; S+=[(a,a+k),(a+k,b)]
    return np.flatnonzero(keep)
def actions(rig,o,names,par,pos,quadr):
    C=pickle.load(open(f'{W}/clips/{rig}.pkl','rb')); R=np.array([np.array(o.data.bones[b].matrix_local.to_3x3()) for b in names]); TB=[1] if quadr else [names.index(b) for b in('pelvis','wpn_r','wpn_l','aux','prop')]; offs=np.array([pos[i]-(pos[par[i]] if par[i]>=0 else 0) for i in range(32)]); out={}; o.animation_data_create()
    for name,c in C.items():
        A=bpy.data.actions.new(name.replace(':','.')); A.use_fake_user=True; sl=A.slots.new('OBJECT',o.name); cb=anim_utils.action_ensure_channelbag_for_slot(A,sl); q,t=c['q'],c['t']; n=len(q); fr=np.arange(n)+1.; out[name]=(A,sl)
        def curve(path,i,y,tol,grp):
            f=cb.fcurves.new(path,index=i,group_name=grp); k=thin(y,tol) if np.ptp(y)>tol else np.array([0]); f.keyframe_points.add(len(k)); f.keyframe_points.foreach_set('co',np.stack([fr[k],y[k]],1).ravel()); f.keyframe_points.foreach_set('interpolation',np.full(len(k),1,int)); f.update()
        for b in range(32):
            B=(Ro.from_matrix(R[b].T)*Ro.from_quat(q[:,b])*Ro.from_matrix(R[b])).as_quat()[:,[3,0,1,2]]
            for i in range(1,n):
                if (B[i]@B[i-1])<0: B[i]*=-1
            if B[0,0]<0: B=-B
            if np.abs(B-[1,0,0,0]).max()>.0015:
                for i in range(4): curve(f'pose.bones["{names[b]}"].rotation_quaternion',i,B[:,i],.0022,names[b])
        for k,b in enumerate(TB):
            d=(t[:,k,:3]-offs[b])@R[b]; s=t[:,k,3]
            if np.abs(d).max()>.001:
                for i in range(3): curve(f'pose.bones["{names[b]}"].location',i,d[:,i],.0015,names[b])
            if np.abs(s-1).max()>.004:
                for i in range(3): curve(f'pose.bones["{names[b]}"].scale',i,s,.004,names[b])
        if c['loop']: A.use_cyclic=True
        A.use_frame_range=True; A.frame_start,A.frame_end=1,n
    return out
FLIP=1
def make(rig):
    bpy.ops.wm.read_factory_settings(use_empty=True); S=bpy.context.scene; S.render.fps=20; U=metas(rig); quadr=rig.startswith('q_'); names,par=(quad.QB,quad.QP) if quadr else (BONES,PAR); acts=None; x=0
    for n,m in U:
        pos=np.array(m['rest']) if quadr else np.array([RIGS[rig].J[b] for b in BONES]); o=skeleton(n,names,par,pos); acts=acts or actions(rig,o,names,par,pos,quadr); mesh(n,o,names,x,pos-np.array(m['rest'])); x+=2.6 if rig=='giant' else 1.6
        for p in o.pose.bones: p.rotation_mode='QUATERNION'
        st=m.get('style'); A,sl=acts.get(f'{st}:ready') or acts.get('pole:ready') or acts.get(f'{st}:idle') or acts.get('idle') or next(iter(acts.values())); o.animation_data_create(); o.animation_data.action=A; o.animation_data.action_slot=sl
    S.frame_end=40; w=bpy.data.worlds.new('World'); S.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.42,.5,.62,1); w.node_tree.nodes['Background'].inputs[1].default_value=.7; l=bpy.data.lights.new('Sun','SUN'); l.energy=3.6; l.color=(1,.93,.82); l.angle=.03; s=bpy.data.objects.new('Sun',l); s.rotation_euler=(.85,.1,-.6); S.collection.objects.link(s)
    cam=bpy.data.objects.new('Camera',bpy.data.cameras.new('Camera')); S.collection.objects.link(cam); S.camera=cam; mid=(x-1.6)/2; cam.location=(mid,-max(6,x*1.15),1.9); cam.rotation_euler=(1.5,0,0); cam.data.lens=42
    f=f'{OUT}/{rig[2:] if quadr else rig}.blend'; bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=f,compress=True); bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_mainfile(compress=True); print('BLEND',rig,[n for n,_ in U],len(acts),'actions',round(os.path.getsize(f)/1e6,1),'MB',flush=True)
if __name__=='__main__':
    for r in sys.argv[1:]: make(r)
