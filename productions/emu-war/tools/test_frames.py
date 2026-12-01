"""Render selected times through scene.py with the real puppet runtime (dev harness)."""
import sys, json, time, importlib.util, traceback
from pathlib import Path
from types import SimpleNamespace
from PIL import Image, ImageDraw
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import b6_puppet as rt
import b6_iteration as it
def load(name, p):
    spec = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
scene = load('scene_t', BASE / 'scene.py')
reg = json.loads((BASE / 'characters.json').read_text())
chars = {a['id']: rt.load_character(BASE / a['package']) for a in reg['actors']}
scale = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
ctx = SimpleNamespace(puppet_runtime=rt, character_packages=chars, viewport=it.RenderViewport((720, 1280), scale), base=BASE)
times = [float(x) for x in sys.argv[1].split(',')]
out = sys.argv[3] if len(sys.argv) > 3 else '/tmp/claude-0/-home-user-stickman-video-director/79b922c1-6f7e-5cb9-95f1-fd570c44eca1/scratchpad/frames.jpg'
tiles = []
for t in times:
    t0 = time.time()
    try:
        r = scene.frame(t, ctx)
        errs = r.qa['errors']
        im = r.beauty.convert('RGB')
    except Exception as e:
        errs = [repr(e)[:300]]; im = Image.new('RGB', ctx.viewport.size, (90, 0, 0)); traceback.print_exc(limit=2)
    print(f'{t:6.2f}s {time.time()-t0:5.2f}s', errs if errs else 'ok', flush=True)
    tiles.append((t, im))
w = 270; h = 480; cols = min(6, len(tiles)); rows = (len(tiles) + cols - 1) // cols
sheet = Image.new('RGB', (cols * w, rows * (h + 18)), (30, 30, 30)); d = ImageDraw.Draw(sheet)
for j, (t, im) in enumerate(tiles):
    x, y = (j % cols) * w, (j // cols) * (h + 18)
    sheet.paste(im.resize((w, h)), (x, y + 18)); d.text((x + 4, y + 3), f'{t:.2f}s', fill=(255, 255, 255))
sheet.save(out, quality=92)
