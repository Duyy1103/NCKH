import os, sys, shutil, numpy as np, torch
sys.path.insert(0, r'D:\UTE\NCKH_2')
from PIL import Image, ImageDraw
from common import dcpa_lib as L

base = r'D:\UTE\NCKH_2\_smoke'
shutil.rmtree(base, ignore_errors=True)
rng = np.random.RandomState(0)
def make(split, n):
    for d in ('images', 'masks'): os.makedirs(f'{base}/data/{split}/{d}', exist_ok=True)
    for i in range(n):
        im = Image.fromarray((rng.rand(96, 96, 3) * 80 + 100).astype('uint8')); m = Image.new('L', (96, 96), 0)
        cx, cy, r = rng.randint(30, 66), rng.randint(30, 66), rng.randint(10, 25)
        ImageDraw.Draw(im).ellipse([cx - r, cy - r, cx + r, cy + r], fill=(60, 30, 30)); ImageDraw.Draw(m).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        im.save(f'{base}/data/{split}/images/ISIC_{i:04d}.png'); m.save(f'{base}/data/{split}/masks/ISIC_{i:04d}_segmentation.png')
make('train', 40); make('val', 8); make('test', 8)

DATA, OUT = f'{base}/data', f'{base}/out'
for preset in ['supervised', 'dcpa_resnet34', 'm1', 'm1m2', 'ours', 'dcpa_goc']:
    cfg = L.make_cfg(preset, img=64, labeled_ratio=0.25, iters=6, bs_l=4, bs_u=4, eval_every=3, save_every=3,
                     rampup_iters=3, pretrained=False, num_workers=0, amp=False)
    data = L.build_data(cfg, DATA, OUT)
    rd = f'{OUT}/{L.run_name(preset, cfg)}'
    r = L.train(cfg, data, rd, resume=False, verbose=True)
    print('==>', preset, r)
    r2 = L.train(cfg, data, rd, resume=True)          # đã xong -> bỏ qua
    m, c = L.load_model_from_ckpt(f'{rd}/best.pth')
    te = L.build_eval_set(f'{DATA}/test', img=64, name='test')
    print(L.evaluate_full(m, te))

# resume giữa chừng
cfg = L.make_cfg('ours', img=64, labeled_ratio=0.25, iters=6, bs_l=4, bs_u=4, eval_every=3, save_every=3, rampup_iters=3, pretrained=False, num_workers=0, amp=False)
data = L.build_data(cfg, DATA, OUT)
cfg3 = dict(cfg, iters=3); L.train(cfg3, data, f'{OUT}/resume_test', resume=False)
L.train(cfg, data, f'{OUT}/resume_test', resume=True)
# supervised 100%
cfg = L.make_cfg('supervised', img=64, labeled_ratio=1.0, iters=3, bs_l=4, eval_every=3, pretrained=False, num_workers=0, amp=False)
L.train(cfg, L.build_data(cfg, DATA, OUT), f'{OUT}/sup100', resume=False)
print(L.summarize_runs(OUT))
print('SMOKE OK')
