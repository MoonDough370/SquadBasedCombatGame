"""Cycles preview of built units (thumbnail contact sheets). preview.py out.jpg res name[:az[:zoom:tz]] ..."""
import bpy,numpy as np,sys,math,json,cv2
W='/home/user/work/units'
def reset(): bpy.ops.wm.read_factory_settings(use_empty=True)
def load(name,x=0.,pose=None):
    d=f'{W}/{name}'; M=dict(np.load(d+'/mesh.npz')); v,F=M['v'],M['F']; me=bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co',v.astype(np.float32).ravel()); me.loops.add(len(F)*3); me.loops.foreach_set('vertex_index',F.astype(np.int32).ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start',np.arange(0,len(F)*3,3,dtype=np.int32)); me.update(); me.validate()
    if len(me.loops)==len(F)*3:
        uv=me.uv_layers.new(name='UVMap'); u=M['uv'][F.ravel()].copy(); u[:,1]=1-u[:,1]; uv.data.foreach_set('uv',u.astype(np.float32).ravel()); me.polygons.foreach_set('use_smooth',np.ones(len(F),bool)); me.normals_split_custom_set_from_vertices(M['n'].astype(np.float32).tolist())
    m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; b=t.nodes['Principled BSDF']; L=t.links.new
    def img(f,cs): n=t.nodes.new('ShaderNodeTexImage'); n.image=bpy.data.images.load(f'{d}/{f}.png',check_existing=False); n.image.colorspace_settings.name=cs; return n
    L(img('col','sRGB').outputs[0],b.inputs['Base Color']); o=img('orm','Non-Color'); s=t.nodes.new('ShaderNodeSeparateColor'); L(o.outputs[0],s.inputs[0]); L(s.outputs[1],b.inputs['Roughness']); L(s.outputs[2],b.inputs['Metallic']); nm=t.nodes.new('ShaderNodeNormalMap'); L(img('nor','Non-Color').outputs[0],nm.inputs['Color']); L(nm.outputs[0],b.inputs['Normal'])
    ms=img('msk','Non-Color'); g=t.nodes.new('ShaderNodeMath'); g.operation='GREATER_THAN'; g.inputs[1].default_value=.9; L(ms.outputs[0],g.inputs[0]); mu=t.nodes.new('ShaderNodeMath'); mu.operation='MULTIPLY'; mu.inputs[1].default_value=4.; L(g.outputs[0],mu.inputs[0]); L(mu.outputs[0],b.inputs['Emission Strength']); L(t.nodes['Image Texture'].outputs[0],b.inputs['Emission Color'])
    me.materials.append(m); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o); o.location.x=x; return o
def studio(res,spp=24):
    sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.samples=spp; sc.cycles.use_denoising=True; sc.render.threads_mode='FIXED'; sc.render.threads=4; sc.render.resolution_x,sc.render.resolution_y=res; sc.view_settings.view_transform='AgX'; sc.view_settings.look='AgX - Medium High Contrast'
    w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.10,.115,.14,1); w.node_tree.nodes['Background'].inputs[1].default_value=1.
    for loc,e,sz,c in(((-3,-4,5),420,2.2,(1,.93,.84)),((4,-2,2.5),130,3,(.75,.85,1)),((1.5,4,4),420,2,(1,.95,.9)),((-4,3,2),160,2,(.8,.9,1))):
        l=bpy.data.lights.new('l','AREA'); l.energy=e; l.size=sz; l.color=c; o=bpy.data.objects.new('l',l); o.location=loc; sc.collection.objects.link(o); import mathutils; o.rotation_euler=(mathutils.Vector((0,0,1.))-mathutils.Vector(loc)).to_track_quat('-Z','Y').to_euler()
    f=bpy.data.meshes.new('f'); f.from_pydata([(-30,-30,0),(30,-30,0),(30,30,0),(-30,30,0)],[],[(0,1,2,3)]); m=bpy.data.materials.new('f'); m.use_nodes=True; m.node_tree.nodes['Principled BSDF'].inputs[0].default_value=(.11,.11,.12,1); f.materials.append(m); sc.collection.objects.link(bpy.data.objects.new('f',f))
def cam(az,tgt,scale,el=6):
    import mathutils; c=bpy.data.cameras.new('c'); c.type='ORTHO'; c.ortho_scale=scale; o=bpy.data.objects.new('c',c); a,e=math.radians(az),math.radians(el); d=mathutils.Vector((math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e))); o.location=mathutils.Vector(tgt)+d*8; o.rotation_euler=d.to_track_quat('Z','Y').to_euler(); bpy.context.scene.collection.objects.link(o); bpy.context.scene.camera=o
def shot(path): bpy.context.scene.render.filepath=path; bpy.context.scene.render.image_settings.file_format='PNG'; bpy.ops.render.render(write_still=True); return cv2.imread(path)
if __name__=='__main__':
    out,res=sys.argv[1],int(sys.argv[2]); ims=[]
    for a in sys.argv[3:]:
        q=a.split(':'); reset(); o=load(q[0]); studio((int(res*.72),res)); z=max(v.co.z for v in o.data.vertices); az=float(q[1]) if len(q)>1 else 25; sc=float(q[2]) if len(q)>2 else z*1.12; tz=float(q[3]) if len(q)>3 else z*.5; cam(az,(0,0,tz),sc); ims.append(shot('/tmp/pv.png'))
    n=min(len(ims),6); rows=[np.hstack(ims[i:i+n]+[np.zeros_like(ims[0])]*(n-len(ims[i:i+n]))) for i in range(0,len(ims),n)]; cv2.imwrite(out,np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,88])
