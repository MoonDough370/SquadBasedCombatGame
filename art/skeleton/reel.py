"""reel.py <frames dir> <out.mp4> : captioned preview film from the frames reel.mjs shot (30 fps; loops repeat)"""
import sys,glob,os,json,subprocess; from PIL import Image,ImageDraw,ImageFont
d,out=sys.argv[1:3]; H=os.path.dirname(os.path.abspath(__file__)); M={c['name']:c for c in json.load(open(H+'/export/skeleton_hero.json'))['clips']}
O='idle idle_combat idle_twitch roar walk run walk_back strafe_left strafe_right jump attack_slash_right attack_slash_left attack_overhead attack_thrust attack_combo attack_spin attack_claw block block_hit hit_front hit_left hit_right hit_back stagger knockdown get_up death_backward death_forward death_shatter rise_shatter'.split(); assert set(O)==set(M)
f1=ImageFont.load_default(22); f2=ImageFont.load_default(14); s=720; p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{s}x{s}','-r','30','-i','-','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',out],stdin=subprocess.PIPE); n=0
for k in O:
    F=[]
    for f in sorted(glob.glob(f'{d}/{k}.*.jpg')):
        a=Image.open(f).convert('RGB'); g=ImageDraw.Draw(a); g.text((24,s-60),k.replace('_',' '),font=f1,fill=(236,230,214)); g.text((24,s-32),f"{M[k]['seconds']:.2f} s"+('  loop' if M[k]['loop'] else ''),font=f2,fill=(170,174,176)); F.append(a.tobytes())
    r=1 if not M[k]['loop'] else max(1,round(3.6/M[k]['seconds'])); hold=0 if M[k]['loop'] else (24 if 'death' in k or k=='knockdown' else 9)
    for b in F*r+[F[-1]]*hold: p.stdin.write(b); n+=1
p.stdin.close(); p.wait(); print(out,n/30,'seconds')
