import sys,numpy as np
sys.path.insert(0,'.')
import b6_puppet as r
from PIL import Image
out=sys.argv[1]
tiles=[]
cfg=[('major','front',None,'rest'),('major','three_quarter','serious','reach'),('gunner','front','grin','rest'),('gunner','three_quarter','panic','receive'),('loader','front',None,'rest'),('farmer','front',None,'offer'),('gunner','front','shock','offer'),('major','front','grin','receive')]
for i,(cid,view,expr,act) in enumerate(cfg):
    ch=r.load_character('characters/'+cid);p=r.Puppet(ch,view,cid)
    W,H=360,520
    bg=Image.new('RGBA',(W,H),(236,214,178,255))
    m=np.array([[1.0,0,W/2],[0,1.0,H-20],[0,0,1]])
    f=p.pose(action=act,phase=1,placement=m,head_variant=expr,frame_index=0)
    res=r.render_scene((W,H),[f],background=bg,frame_index=0)
    print(cid,view,act,res.qa['errors'])
    tiles.append(res.beauty)
sheet=Image.new('RGB',(360*4,520*2))
for i,t in enumerate(tiles):sheet.paste(t.convert('RGB'),((i%4)*360,(i//4)*520))
sheet.save(out)
