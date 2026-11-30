"""Dev clip: render a time range natively with the voice for quick review (not a formal preview)."""
import sys, json, importlib.util, subprocess
from pathlib import Path
from types import SimpleNamespace
BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE))
import b6_puppet as rt, b6_iteration as it
spec=importlib.util.spec_from_file_location('sc',BASE/'scene.py');sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
chars={a['id']:rt.load_character(BASE/a['package']) for a in json.load(open(BASE/'characters.json'))['actors']}
ctx=SimpleNamespace(puppet_runtime=rt,character_packages=chars,viewport=it.RenderViewport((720,1280),1.0),base=BASE)
a,b,out=float(sys.argv[1]),float(sys.argv[2]),sys.argv[3]
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','720x1280','-r','30','-i','-','-ss',str(a),'-t',str(b-a),'-i',str(BASE/'audio/voice.mp3'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-shortest',out],stdin=subprocess.PIPE)
for i in range(round(a*30),round(b*30)):
    r=sc.frame(i/30,ctx)
    if r.qa['errors']:print(i,r.qa['errors'])
    p.stdin.write(r.beauty.convert('RGB').tobytes())
p.stdin.close();p.wait();print('ok',out)
