"""Blender side: armature, skinned meshes, materials, studio and renders. Import it, call build(), then pose or bake actions."""
import bpy,os,sys,math,numpy as np
from mathutils import Matrix,Vector
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from layout import NAMES,PARENT,HEAD,TAIL,IX
W=os.environ.get('SK_WORK','/tmp/sk')
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True); import addon_utils; addon_utils.enable('cycles'); return bpy.context.scene
def armature():
    A=bpy.data.armatures.new('Skeleton_Rig'); o=bpy.data.objects.new('Skeleton_Rig',A); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.objects.active=o; bpy.ops.object.mode_set(mode='EDIT'); E=[]
    for i,n in enumerate(NAMES):
        e=A.edit_bones.new(n); e.head=HEAD[i]; e.tail=TAIL[i]; d=Vector(TAIL[i]-HEAD[i]).normalized(); e.align_roll(Vector((0,-1,0)) if abs(d.y)<.8 else Vector((0,0,1)))
        if PARENT[i]>=0: e.parent=E[PARENT[i]]
        e.use_deform=n!='root'; E.append(e)
    bpy.ops.object.mode_set(mode='OBJECT'); A.display_type='OCTAHEDRAL'; o.show_in_front=False
    G={'Spine':(.9,.8,.3),'Arms':(.4,.7,1),'Legs':(.4,1,.5),'Fingers':(1,.6,.4),'Cloth':(.8,.4,1),'Sockets':(1,1,1)}; col={k:A.collections.new(k) for k in G}
    for b in A.bones:
        n=b.name; k='Cloth' if n[:4] in('ragf','ragb','cape') else 'Sockets' if n[:3]=='wpn' else 'Fingers' if n[:5] in('thumb','index','middl','ring1','ring2','ring3','pinky') else 'Arms' if n[:4] in('clav','upar','loar','hand') else 'Legs' if n[:4] in('thig','calf','foot','toe_') else 'Spine'; col[k].assign(b)
    for p in o.pose.bones: p.rotation_mode='QUATERNION'
    return o
def img(name,cs):
    i=bpy.data.images.load(f'{W}/tex/{name}.png',check_existing=True); i.colorspace_settings.name=cs; return i
def material(name,tex,alpha=False,emissive=False,strength=2.6):
    m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; N,L=t.nodes,t.links; b=N['Principled BSDF']
    def T(s,cs,y): i=N.new('ShaderNodeTexImage'); i.image=img(f'{tex}_{s}',cs); i.location=(-700,y); return i
    c=T('color','sRGB',400); o=T('orm','Non-Color',100); k=T('normal','Non-Color',-200); L.new(c.outputs[0],b.inputs['Base Color']); s=N.new('ShaderNodeSeparateColor'); s.location=(-380,100); L.new(o.outputs[0],s.inputs[0]); L.new(s.outputs[1],b.inputs['Roughness']); L.new(s.outputs[2],b.inputs['Metallic']); nm=N.new('ShaderNodeNormalMap'); nm.location=(-380,-200); L.new(k.outputs[0],nm.inputs['Color']); L.new(nm.outputs[0],b.inputs['Normal'])
    g=bpy.data.node_groups.get('glTF Material Output')
    if g is None: g=bpy.data.node_groups.new('glTF Material Output','ShaderNodeTree'); g.interface.new_socket('Occlusion',in_out='INPUT',socket_type='NodeSocketFloat'); g.nodes.new('NodeGroupInput')
    q=N.new('ShaderNodeGroup'); q.node_tree=g; q.location=(0,-500); L.new(s.outputs[0],q.inputs[0])
    if alpha: L.new(c.outputs[1],b.inputs['Alpha']); m.surface_render_method='DITHERED'
    if emissive: e=T('emissive','sRGB',-500); L.new(e.outputs[0],b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value=strength
    m.use_backface_culling=not alpha; b.inputs['Specular IOR Level'].default_value=.42; return m
def skinned(name,arm,mat,v,n,uv,F,wi,ww):
    uvl=uv[F]; _,i0,inv=np.unique(np.round(v,7),axis=0,return_index=True,return_inverse=True); inv=inv.ravel(); v,wi,ww=v[i0],wi[i0],ww[i0]; n=None if n is None else n[i0]; F=inv[F]; ok=(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2]); F,uvl=F[ok],uvl[ok]      # weld the uv seams: one clean editable surface
    me=bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.astype(np.float32).ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index',F.astype(np.int32).ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(len(F),dtype=np.int32)*3); me.update(calc_edges=True); me.polygons.foreach_set('use_smooth',np.ones(len(F),bool)); u=me.uv_layers.new(name='UVMap'); q=uvl.reshape(-1,2).copy(); q[:,1]=1-q[:,1]; u.uv.foreach_set('vector',q.astype(np.float32).ravel())
    if n is not None: me.normals_split_custom_set_from_vertices(n.astype(np.float32))
    o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o); me.materials.append(mat); G={}
    for b in np.unique(wi[ww>1e-3]):
        g=o.vertex_groups.new(name=NAMES[b]); w=(ww*(wi==b)).sum(1); od=np.where(w>1e-3)[0]; r=np.round(w[od],3); s=np.argsort(r,kind='stable'); cut=np.flatnonzero(np.diff(r[s]))+1
        for k in np.split(s,cut): g.add(od[k].tolist(),float(r[k[0]]),'REPLACE')
    o.parent=arm; d=o.modifiers.new('Rig','ARMATURE'); d.object=arm; return o
def build(strength=2.6):
    arm=armature(); O={}
    for which,name,al,em in(('body','Skeleton_Body',0,1),('sword','Skeleton_Sword',0,0),('cloth','Skeleton_Cloth',1,0)):
        d=np.load(f'{W}/{which}.npz'); uv=d['uv'].copy(); 
        if which=='sword': uv[:,1]*=4
        O[which]=skinned(name,arm,material(name.replace('Skeleton_','Skeleton_M_'),which,al,em,strength),d['v'],d['n'] if 'n' in d else None,uv,d['F'],d['wi'],d['ww'])
    return arm,O
REST=None
def basis(arm,D,P):
    """world delta rotations D[b] (3x3) and head positions P[b] -> pose bone basis (quaternion wxyz, location)"""
    global REST
    if REST is None: REST=np.array([np.array(arm.data.bones[n].matrix_local) for n in NAMES])
    q=np.zeros((len(NAMES),4)); l=np.zeros((len(NAMES),3)); Q=np.zeros((len(NAMES),4,4)); Q[:,3,3]=1; Q[:,:3,:3]=D@REST[:,:3,:3]; Q[:,:3,3]=P
    for i,p in enumerate(PARENT):
        rel=np.linalg.inv(REST[p])@REST[i] if p>=0 else REST[i]; cur=np.linalg.inv(Q[p])@Q[i] if p>=0 else Q[i]; b=np.linalg.inv(rel)@cur; q[i]=Matrix(b[:3,:3].tolist()).to_quaternion(); l[i]=b[:3,3]
    return q,l
def pose(arm,D,P):
    q,l=basis(arm,D,P)
    for i,n in enumerate(NAMES): b=arm.pose.bones[n]; b.rotation_quaternion=q[i]; b.location=l[i]
# ---------------------------------------------------------------- studio
def look(o,c): o.rotation_euler=(Vector(c)-o.location).to_track_quat('-Z','Y').to_euler()
def studio(samples=48,dark=True,floor=True):
    S=bpy.context.scene; S.render.engine='CYCLES'; S.cycles.samples=samples; S.cycles.use_denoising=True; S.cycles.max_bounces=6; S.cycles.transparent_max_bounces=16; S.view_settings.view_transform='AgX'; S.view_settings.look='AgX - Medium High Contrast'; S.view_settings.exposure=.35
    w=bpy.data.worlds.new('World'); S.world=w; w.use_nodes=True; b=w.node_tree.nodes['Background']; b.inputs[0].default_value=(.10,.125,.16,1); b.inputs[1].default_value=.55
    if floor:
        me=bpy.data.meshes.new('Backdrop'); xs=np.linspace(-7,7,3); pr=[(-9,0),(-6,0),(3.0,0),(3.8,.12),(4.4,.5),(4.8,1.2),(5,2.2),(5,7)]; v=[(x,y,z) for y,z in pr for x in xs]; f=[(i*3+j,i*3+j+1,i*3+j+4,i*3+j+3) for i in range(len(pr)-1) for j in range(2)]; me.from_pydata(v,[],f); me.polygons.foreach_set('use_smooth',[True]*len(f)); o=bpy.data.objects.new('Backdrop',me); S.collection.objects.link(o); m=bpy.data.materials.new('Backdrop'); m.use_nodes=True; t=m.node_tree; p=t.nodes['Principled BSDF']; p.inputs['Roughness'].default_value=.8; n=t.nodes.new('ShaderNodeTexNoise'); n.inputs['Scale'].default_value=1.6; n.inputs['Detail'].default_value=8; r=t.nodes.new('ShaderNodeValToRGB'); r.color_ramp.elements[0].color=(.030,.033,.038,1); r.color_ramp.elements[1].color=(.075,.078,.082,1); t.links.new(n.outputs[0],r.inputs[0]); t.links.new(r.outputs[0],p.inputs['Base Color']); me.materials.append(m)
    piv=bpy.data.objects.new('Lights',None); S.collection.objects.link(piv)
    for n,p,e,s,c in(('Key',(-2.0,-2.6,2.9),210,1.1,(1,.92,.80)),('Fill',(2.7,-2.0,1.3),42,2.2,(.62,.76,1)),('RimL',(2.2,2.3,2.5),230,.9,(.55,.74,1)),('RimR',(-2.3,2.0,1.6),110,.8,(.62,.95,.86)),('Top',(0,.2,3.8),50,1.6,(.85,.92,1))):
        l=bpy.data.lights.new(n,'AREA'); l.energy=e; l.size=s; l.color=c; o=bpy.data.objects.new(n,l); o.location=p; S.collection.objects.link(o); look(o,(0,0,1.0)); o.parent=piv
    return piv
def camera(c=(0,0,.93),size=2.05,yaw=0,pitch=4,lens=85,res=(900,1350)):
    S=bpy.context.scene; cam=bpy.data.objects.get('Camera')
    if cam is None: cam=bpy.data.objects.new('Camera',bpy.data.cameras.new('Camera')); S.collection.objects.link(cam); S.camera=cam
    cam.data.lens=lens; cam.data.sensor_fit='VERTICAL'; cam.data.sensor_height=24; d=size*lens/24; y,p=math.radians(yaw),math.radians(pitch); cam.location=(c[0]+d*math.sin(y)*math.cos(p),c[1]-d*math.cos(y)*math.cos(p),c[2]+d*math.sin(p)); look(cam,c); S.render.resolution_x,S.render.resolution_y=res; return cam
def shot(path,jpg=False): S=bpy.context.scene; S.render.image_settings.file_format='JPEG' if jpg else 'PNG'; S.render.image_settings.quality=92; S.render.filepath=path; bpy.ops.render.render(write_still=True)
