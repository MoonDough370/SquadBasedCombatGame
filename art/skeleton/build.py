"""build.py : assemble art/blend/skeleton_hero.blend (rig, meshes, LODs, every clip as an action, packed textures), the game GLBs and the clip manifest"""
import sys,json,time; from assemble import *; import motion,shatter,cv2; from bpy_extras import anim_utils
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=HERE+'/export'; os.makedirs(OUT,exist_ok=True); t0=time.time()
def thin(y,tol):      # keep only the keys a straight line can not replace
    n=len(y); keep=np.zeros(n,bool); keep[[0,-1]]=1; S=[(0,n-1)]
    while S:
        a,b=S.pop()
        if b-a<2: continue
        l=y[a]+(y[b]-y[a])*(np.arange(a,b+1)-a)/(b-a); e=np.abs(y[a:b+1]-l); k=int(e.argmax())
        if e[k]>tol: keep[a+k]=1; S+=[(a,a+k),(a+k,b)]
    return np.flatnonzero(keep)
def action(arm,name,c):
    c['D'],c['P']=np.array(c['D']),np.array(c['P']); r=IX['root']; c['D'][:,r]=np.eye(3); c['P'][:,r]=HEAD[r]      # root stays put: the pelvis carries every lift and lunge
    n=len(c['D']); Q=np.zeros((n,len(NAMES),4)); L=np.zeros((n,len(NAMES),3))
    for i in range(n): Q[i],L[i]=basis(arm,c['D'][i],c['P'][i])
    for i in range(1,n): Q[i][(Q[i]*Q[i-1]).sum(1)<0]*=-1
    A=bpy.data.actions.new(name); A.use_fake_user=True; sl=A.slots.new('OBJECT',arm.name); cb=anim_utils.action_ensure_channelbag_for_slot(A,sl); fr=np.arange(n)+1.
    def cur(path,i,y,tol,g):
        f=cb.fcurves.new(path,index=i,group_name=g); k=thin(y,tol) if np.ptp(y)>tol else np.array([0]); f.keyframe_points.add(len(k)); f.keyframe_points.foreach_set('co',np.stack([fr[k],y[k]],1).ravel()); f.keyframe_points.foreach_set('interpolation',np.full(len(k),1,int)); f.update()
    for b,nm in enumerate(NAMES):
        if nm=='root': continue
        for i in range(4): cur(f'pose.bones["{nm}"].rotation_quaternion',i,Q[:,b,i],.0012,nm)
        for i in range(3): cur(f'pose.bones["{nm}"].location',i,np.where(np.abs(L[:,b,i])<2e-5,0,L[:,b,i]),.0006,nm)      # every clip keys every channel, so switching clips never leaves a bone behind
    A.use_frame_range=True; A.frame_start,A.frame_end=1,n; A.use_cyclic=bool(c['loop'])
    for k,t in zip(('hit_start','hit_end'),c.get('hit',())): m=A.pose_markers.new(k); m.frame=int(round(t*motion.FPS))+1
    return A,sl
def swap(res,fmt):
    """point the texture nodes at resized files"""
    for i in bpy.data.images:
        if not i.filepath: continue
        n=os.path.splitext(os.path.basename(i.filepath))[0]; a=cv2.imread(f'{W}/tex/{n}.png',cv2.IMREAD_UNCHANGED); r=min(1,res/max(a.shape[:2])); r=min(r,.5) if n.startswith('body_emissive') else r; a=cv2.resize(a,None,fx=r,fy=r,interpolation=cv2.INTER_AREA) if r<1 else a
        if n.endswith('normal') and r<1: q=a[...,:3].astype(np.float32)/127.5-1; q/=np.linalg.norm(q,axis=-1,keepdims=True)+1e-6; a=np.clip((q+1)*127.5+.5,0,255).astype(np.uint8)
        os.makedirs(f'{W}/tex{res}',exist_ok=True); e='webp' if a.shape[2]==4 and fmt=='jpg' else 'jpg'; p=f'{W}/tex{res}/{n}.{e}'; cv2.imwrite(p,a,[cv2.IMWRITE_WEBP_QUALITY,90] if e=='webp' else [cv2.IMWRITE_JPEG_QUALITY,93 if res>2048 else 88]); cs=i.colorspace_settings.name; i.filepath=p; i.reload(); i.colorspace_settings.name=cs
def lods(O):
    col={}; S=bpy.context.scene
    for k,ratio in((1,.36),(2,.12)):
        c=bpy.data.collections.new(f'LOD{k}'); S.collection.children.link(c); col[k]=c
        for w,o in O.items():
            q=o.copy(); q.data=o.data.copy(); q.name=f'{o.name}_LOD{k}'; c.objects.link(q); d=q.modifiers.new('Dec','DECIMATE'); d.ratio=ratio if w!='cloth' else [0,.55,.25][k]; bpy.context.view_layer.objects.active=q; q.modifiers.move(len(q.modifiers)-1,0); bpy.ops.object.modifier_apply({'object':q} if 0 else {},modifier='Dec') if 0 else None
            with bpy.context.temp_override(object=q,active_object=q,selected_objects=[q]): bpy.ops.object.modifier_apply(modifier='Dec')
    return col
def export(path,objs,anim):
    bpy.ops.object.select_all(action='DESELECT'); [o.select_set(True) for o in objs]; bpy.context.view_layer.objects.active=objs[0]
    bpy.ops.export_scene.gltf(filepath=path,export_format='GLB',use_selection=True,export_yup=True,export_animations=anim,export_animation_mode='ACTIONS',export_force_sampling=True,export_optimize_animation_size=True,export_image_format='AUTO',export_skins=True,export_def_bones=False,export_apply=False,export_tangents=False,export_extras=False,export_anim_slide_to_zero=True,export_rest_position_armature=True,export_influence_nb=4); print('GLB',os.path.basename(path),round(os.path.getsize(path)/1e6,1),'MB',flush=True)
if __name__=='__main__':
    S=reset(); S.render.fps=motion.FPS; arm,O=build(); swap(4096,'jpg'); col=lods(O); C=motion.all_clips(); C['death_shatter']=shatter.load('death_shatter'); C['rise_shatter']=shatter.load('rise_shatter'); man=[]; acts={}
    for n,c in C.items():
        acts[n]=action(arm,n,c); m=dict(name=n,seconds=round((len(c['D'])-1)/motion.FPS,3),loop=bool(c['loop']))
        if 'hit' in c: m['hit_window']=[round(x,3) for x in c['hit']]
        if 'hold' in c: m['hold_at']=c['hold']
        if 'v' in c: m['ground_speed']=round(float(c['v']),3); m['direction']=dict(right=c['dir'][0],forward=c['dir'][1])
        man.append(m)
    tri={o.name:sum(len(p.vertices)-2 for p in o.data.polygons) for o in bpy.data.objects if o.type=='MESH'}; json.dump(dict(name='skeleton_hero',units='metres',fps=motion.FPS,height=1.81,facing='-Y in Blender, +Z in the GLB',triangles=tri,bones=len(NAMES),sockets=dict(right='wpn_r',left='wpn_l'),clips=man),open(OUT+'/skeleton_hero.json','w'),indent=1); print(tri,len(NAMES),'bones',len(C),'clips %.0fs'%(time.time()-t0),flush=True)
    arm.animation_data_create(); arm.animation_data.action=acts['idle'][0]; arm.animation_data.action_slot=acts['idle'][1]; S.frame_start,S.frame_end=1,127; S.frame_set(1); studio(64); camera()
    for k,c in col.items(): c.hide_render=True; bpy.context.view_layer.layer_collection.children[c.name].hide_viewport=True
    for i in bpy.data.images:
        if i.filepath: i.pack()
    f=HERE+'/../blend/skeleton_hero.blend'; bpy.context.preferences.filepaths.save_version=0; bpy.ops.wm.save_as_mainfile(filepath=os.path.normpath(f),compress=True); print('BLEND %.1f MB %.0fs'%(os.path.getsize(f)/1e6,time.time()-t0),flush=True)
    for i in bpy.data.images:
        if i.packed_file: i.unpack(method='REMOVE') if 0 else None
    # game files: 2k textures with the clips, and the far LODs on the same rig with 1k textures
    for i in list(bpy.data.images):
        if i.packed_file: n=os.path.splitext(os.path.basename(i.filepath))[0]; cs=i.colorspace_settings.name; j=bpy.data.images.load(f'{W}/tex/{n}.png'); j.colorspace_settings.name=cs; i.user_remap(j); bpy.data.images.remove(i)
    swap(2048,'jpg'); export(OUT+'/skeleton_hero.glb',[arm]+list(O.values()),True); swap(1024,'jpg')
    for k,c in col.items(): bpy.context.view_layer.layer_collection.children[c.name].hide_viewport=False; export(f'{OUT}/skeleton_hero_lod{k}.glb',[arm]+list(c.objects),False)
    print('done %.0fs'%(time.time()-t0))
