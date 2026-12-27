"""quick clay render of raw pieces: helper used while sculpting"""
import bpy,numpy as np,math
def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True); import addon_utils; addon_utils.enable('cycles'); S=bpy.context.scene; S.render.engine='CYCLES'; S.cycles.samples=24; S.cycles.use_denoising=True; S.render.film_transparent=False
    w=bpy.data.worlds.new('w'); S.world=w; w.use_nodes=True; b=w.node_tree.nodes['Background']; b.inputs[0].default_value=(.3,.34,.42,1); b.inputs[1].default_value=.55; S.view_settings.view_transform='AgX'; S.view_settings.look='AgX - Medium High Contrast'; return S
def mat(n,c,r=.6): m=bpy.data.materials.new(n); m.use_nodes=True; b=m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value=(*c,1); b.inputs['Roughness'].default_value=r; return m
def add(n,v,F,m,smooth=True):
    me=bpy.data.meshes.new(n); me.vertices.add(len(v)); me.vertices.foreach_set('co',np.asarray(v,np.float32).ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index',F.astype(np.int32).ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(len(F),dtype=np.int32)*3); me.update(calc_edges=True); me.polygons.foreach_set('use_smooth',np.full(len(F),smooth)); o=bpy.data.objects.new(n,me); bpy.context.scene.collection.objects.link(o); me.materials.append(m); return o
def lights(c,s):
    for p,e,q,col in((( -1.3,-1.6,1.5),60,.8,(1,.9,.78)),((1.6,-.6,.5),16,1.2,(.7,.82,1)),((.6,1.6,1.4),60,.7,(.8,.9,1))):
        l=bpy.data.lights.new('a','AREA'); l.energy=e*s*s; l.size=q*s; l.color=col; o=bpy.data.objects.new('a',l); o.location=np.array(c)+np.array(p)*s; bpy.context.scene.collection.objects.link(o); look(o,c)
def look(o,c):
    from mathutils import Vector; o.rotation_euler=(Vector(c)-o.location).to_track_quat('-Z','Y').to_euler()
def shoot(path,c,size,views,res=(700,700)):
    S=bpy.context.scene; cam=bpy.data.objects.new('c',bpy.data.cameras.new('c')); S.collection.objects.link(cam); S.camera=cam; cam.data.lens=85; S.render.resolution_x,S.render.resolution_y=res; out=[]
    for i,(yaw,pit) in enumerate(views):
        d=size*85/36*1.12; y,p=math.radians(yaw),math.radians(pit); cam.location=(c[0]+d*math.sin(y)*math.cos(p),c[1]-d*math.cos(y)*math.cos(p),c[2]+d*math.sin(p)); look(cam,c); S.render.filepath=f'{path}_{i}.png'; bpy.ops.render.render(write_still=True); out.append(S.render.filepath)
    from PIL import Image; im=[Image.open(f) for f in out]; W=Image.new('RGB',(sum(i.width for i in im),im[0].height)); x=0
    for i in im: W.paste(i,(x,0)); x+=i.width
    W.save(path+'.png')
