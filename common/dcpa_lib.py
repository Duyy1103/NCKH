"""
Thư viện dùng chung cho toàn bộ thí nghiệm DCPA trên ISIC 2018 (Task 1).

Các notebook ở 02_... 05_ chỉ gọi hàm trong file này, nên khi sửa logic chỉ cần
`git push` rồi `git pull` + `importlib.reload(L)` trên Colab.

Nội dung:
  1. Cấu hình + preset thí nghiệm     (DEFAULT_CFG, PRESETS, make_cfg)
  2. Dữ liệu                          (find_pairs, build_data, build_eval_set)
  3. Mô hình                          (ScratchDualUNet, DualResUNet)
  4. Loss / biến đổi dữ liệu          (dice, sharpen, mixup, cutmix, strong_aug ...)
  5. Huấn luyện (có resume, AMP)      (train)
  6. Đánh giá                         (evaluate, evaluate_full)
  7. Tiện ích Colab / tổng hợp kết quả
"""
import os, re, glob, json, time, random, shutil, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# =============================================================================
# 1. CẤU HÌNH
# =============================================================================
DEFAULT_CFG = dict(
    # --- dữ liệu ---
    img=256, labeled_ratio=0.10, seed=1337,
    # --- mô hình ---
    arch='resnet34',        # 'resnet34' | 'scratch' (U-Net train từ đầu như bài báo)
    pretrained=True,        # ImageNet cho ResNet34
    mode='dcpa',            # 'dcpa' | 'supervised'
    asym=False,             # M3: decoder 2 = bilinear + attention gate + feature dropout
    evidential=False,       # EVIL (CBM'24): Decoder 1 xuất 2 kênh bằng chứng Dirichlet -> u_evid = 2/S
    feat_drop=0.3,
    # --- cờ phương pháp ---
    use_cutmix=False,       # M1: Weak-Strong + CutMix (trộn cả ảnh lẫn nhãn)
    use_bcp=False,          # BCP (CVPR'23): Bidirectional Copy-Paste 2 chiều (Inward + Outward)
    bcp_beta=2/3,           # tỷ lệ cạnh hộp cắt trong BCP (mặc định 2/3 như bài báo)
    bcp_alpha=0.5,          # trọng số vùng nhãn giả khi chạy BCP thuần (use_uncertainty=False)
    pretrain_iters=0,       # bước tiền huấn luyện Copy-Paste chỉ trên ảnh có nhãn (BCP Sec 3.1.2)
    use_uncertainty=False,  # M2: trọng số w = exp(-beta*|p1-p2|) lấy từ Teacher
    unc_mode='l1',          # 'l1' | 'hard' (loại top unc_drop_frac) | 'jsd' (KL đối xứng) | 'comb' (L1 + Entropy)
    unc_drop_frac=0.10,     # tỷ lệ pixel loại cứng khi unc_mode='hard'
    # --- cờ nâng cấp DCPA-Ours V2 (mặc định tắt để tương thích ngược 100%) ---
    teacher_eval=False,     # V2-a: Teacher sinh nhãn giả ở chế độ eval() (tắt dropout)
    teacher_tta_flip=False, # V2-b: 2 view Teacher = ảnh gốc + ảnh lật ngang (lật ngược kết quả lại)
    unc_norm_batch=False,   # V2-c: chuẩn hoá u theo phân vị 95% của batch chống sập M2
    beta_norm=1.0,          # hệ số suy giảm trên u chuẩn hoá (w = exp(-beta_norm * u/u_p95))
    boundary_weight=0.0,    # V2-c: tăng trọng số dải biên tổn thương (0.0 = tắt)
    # --- huấn luyện ---
    iters=15000, bs_l=12, bs_u=12,
    optim='adamw', lr=2e-4, enc_lr_mult=0.3, wd=1e-4, momentum=0.9,
    K=2, T=0.1, H=0.5, mix_alpha=0.75, ema=0.99,
    w_max=0.1,              # trọng số tối đa của L_con
    rampup_iters=4000,      # số iter để lambda(t) đạt w_max (TÁCH khỏi iters)
    cutmix_prob=0.5, beta=4.0, unsup_bce=0.0,
    eval_every=500, save_every=500, amp=True, save_ckpt=True, num_workers=2,
)

PRESETS = {
    # Bước 1: bản gốc của bài báo (U-Net từ đầu, SGD). Chỉ dùng để dựng lại model khi đánh giá.
    'dcpa_goc':      dict(arch='scratch', pretrained=False, optim='sgd', lr=0.01, enc_lr_mult=1.0,
                          iters=30000, rampup_iters=30000, w_max=0.1),
    # Bước 2
    'supervised':    dict(mode='supervised'),
    'dcpa_resnet34': dict(),
    # Bước 3 (cộng dồn)
    'm1':            dict(use_cutmix=True),
    'm1m2':          dict(use_cutmix=True, use_uncertainty=True),
    'ours':          dict(use_cutmix=True, use_uncertainty=True, asym=True),
    # Bước 7 (BCP CVPR'23 & DCPA-Ours + BCP)
    'bcp_resnet34':  dict(use_bcp=True, use_uncertainty=False, asym=False, w_max=0.0, unsup_bce=0.5, pretrain_iters=1500),
    'ours_bcp':      dict(use_bcp=True, use_uncertainty=True, asym=True, unsup_bce=0.5, pretrain_iters=1500),
    # Bước 7 (Evidential-DCPA theo EVIL CBM'24 — Q1)
    'evid_dcpa':     dict(use_cutmix=True, use_uncertainty=True, asym=True, evidential=True, beta=4.0),
    # Bước 9 (DCPA-Ours V2 ablation cộng dồn trên ResNet34)
    'ours_v2a':      dict(use_cutmix=True, use_uncertainty=True, asym=True, teacher_eval=True),
    'ours_v2b':      dict(use_cutmix=True, use_uncertainty=True, asym=True, teacher_eval=True, teacher_tta_flip=True),
    'ours_v2c':      dict(use_cutmix=True, use_uncertainty=True, asym=True, teacher_eval=True, teacher_tta_flip=True,
                          unc_norm_batch=True, beta_norm=1.0, boundary_weight=1.0),
}

def make_cfg(preset, **kw):
    cfg = dict(DEFAULT_CFG); cfg.update(PRESETS[preset]); cfg.update(kw)
    if cfg.get('rampup_iters') is None: cfg['rampup_iters'] = cfg['iters']
    return cfg

def run_name(tag, cfg):
    return f"{tag}_lab{int(round(cfg['labeled_ratio']*100))}_seed{cfg['seed']}"

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# =============================================================================
# 2. DỮ LIỆU
# =============================================================================
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
MASK_DIR = re.compile(r'mask|label|gt|groundtruth|annotation|segmentation|lesion', re.I)

def _is_mask(path, root):
    sub = [d for d in os.path.relpath(os.path.dirname(path), root).split(os.sep) if d != '.']
    return any(MASK_DIR.search(d) for d in sub) or bool(re.search(r'segmentation|mask|lesion', os.path.basename(path), re.I))

def _stem(p):
    s = os.path.splitext(os.path.basename(p))[0]
    return re.sub(r'[_-]?(segmentation|mask|gt|label|lesion)$', '', s, flags=re.I)

def find_pairs(root, verbose=True, name=''):
    """Ghép (ảnh, mask) theo tên file trong thư mục root (đệ quy)."""
    files = [f for f in glob.glob(f'{root}/**/*', recursive=True) if f.lower().endswith(IMG_EXT)]
    imgs = {_stem(f): f for f in files if not _is_mask(f, root)}
    msks = {_stem(f): f for f in files if _is_mask(f, root)}
    pairs = sorted((imgs[k], msks[k]) for k in imgs if k in msks)
    if verbose: print(f"{name or root}: {len(imgs)} ảnh, {len(msks)} mask -> {len(pairs)} cặp")
    return pairs

def _load_cache(pairs, img):
    X = [Image.open(i).convert('RGB').resize((img, img), Image.BILINEAR) for i, _ in pairs]
    Y = [Image.open(m).convert('L').resize((img, img), Image.NEAREST) for _, m in pairs]
    return X, Y

class SegDS(Dataset):
    """Dataset trên bộ nhớ đệm (X, Y) dùng chung; idx chọn tập con."""
    def __init__(self, X, Y, idx, train, with_mask=True):
        self.X, self.Y, self.idx, self.train, self.with_mask = X, Y, list(idx), train, with_mask
    def __len__(self): return len(self.idx)
    def __getitem__(self, k):
        j = self.idx[k]
        x = torch.from_numpy(np.array(self.X[j])).permute(2, 0, 1).float() / 255.
        y = torch.from_numpy((np.array(self.Y[j]) > 127).astype(np.float32))[None]
        if self.train:   # augment hình học: lật + xoay 90 (ảnh và mask cùng biến đổi)
            if random.random() < .5: x, y = x.flip(-1), y.flip(-1)
            if random.random() < .5: x, y = x.flip(-2), y.flip(-2)
            r = random.randint(0, 3); x, y = torch.rot90(x, r, (1, 2)), torch.rot90(y, r, (1, 2))
        x = (x - MEAN) / STD
        return (x, y) if self.with_mask else (x, torch.zeros_like(y))

_TRAIN_CACHE = {}
def build_data(cfg, data_dir, out_root):
    """Tạo tập labeled / unlabeled / val. KHÔNG nạp tập test (tránh dùng nhầm khi chọn tham số)."""
    key = (data_dir, cfg['img'])
    if key not in _TRAIN_CACHE:
        train_p = find_pairs(f'{data_dir}/train', name='train')
        val_p = find_pairs(f'{data_dir}/val', name='val')
        assert len(train_p) and len(val_p), "Thiếu dữ liệu train/val"
        split = f"{out_root}/split_seed{cfg['seed']}.json"
        by = {_stem(i): (i, m) for i, m in train_p}
        sp = json.load(open(split)) if os.path.exists(split) else {}
        if 'train_order' in sp and set(sp['train_order']) == set(by):
            order = sp['train_order']
        else:
            order = sorted(by); random.Random(cfg['seed']).shuffle(order)
            os.makedirs(out_root, exist_ok=True); json.dump({'train_order': order}, open(split, 'w'))
            print("Đã lưu thứ tự train:", split)
        train_p = [by[k] for k in order]
        print("Nạp ảnh vào RAM ...")
        Xt, Yt = _load_cache(train_p, cfg['img']); Xv, Yv = _load_cache(val_p, cfg['img'])
        _TRAIN_CACHE[key] = (Xt, Yt, Xv, Yv)
    Xt, Yt, Xv, Yv = _TRAIN_CACHE[key]
    n = len(Xt); n_lab = max(1, int(n * cfg['labeled_ratio']))
    ds_l = SegDS(Xt, Yt, range(n_lab), True)
    ds_u = SegDS(Xt, Yt, range(n_lab, n), True, with_mask=False) if n_lab < n else None
    ds_v = SegDS(Xv, Yv, range(len(Xv)), False)
    print(f"labeled={len(ds_l)} unlabeled={0 if ds_u is None else len(ds_u)} val={len(ds_v)}")
    return dict(ds_l=ds_l, ds_u=ds_u, ds_v=ds_v)

def build_eval_set(root, img=256, name='eval'):
    """Dùng cho test ISIC / PH2 (chỉ gọi ở Bước 5)."""
    pairs = find_pairs(root, name=name)
    X, Y = _load_cache(pairs, img)
    return SegDS(X, Y, range(len(X)), False)

def _infinite(dl):
    while True:
        for b in dl: yield b

# =============================================================================
# 3. MÔ HÌNH
# =============================================================================
def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1))

# ---- 3a. U-Net từ đầu (giống hệt Bước 1, để nạp lại checkpoint cũ) ----
class _Up(nn.Module):
    def __init__(self, i, o, mode):
        super().__init__()
        self.mode = mode
        self.up = nn.ConvTranspose2d(i, o, 2, stride=2) if mode == 'tconv' else nn.Sequential(nn.Conv2d(i, o, 1))
        self.conv = _block(2 * o, o)
    def forward(self, x, skip):
        x = self.up(x) if self.mode == 'tconv' else self.up(F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True))
        return self.conv(torch.cat([skip, x], 1))

class _Decoder(nn.Module):
    def __init__(self, ch, mode, nc=1):
        super().__init__()
        self.u = nn.ModuleList([_Up(ch[4], ch[3], mode), _Up(ch[3], ch[2], mode), _Up(ch[2], ch[1], mode), _Up(ch[1], ch[0], mode)])
        self.out = nn.Conv2d(ch[0], nc, 1)
        self.drop = nn.Dropout2d(0.1)
    def forward(self, f):
        x = f[4]
        for u, s in zip(self.u, [f[3], f[2], f[1], f[0]]): x = u(x, s)
        return self.out(self.drop(x))

class ScratchDualUNet(nn.Module):
    def __init__(self, ch=(16, 32, 64, 128, 256)):
        super().__init__()
        self.e = nn.ModuleList([_block(3, ch[0])] + [_block(ch[i], ch[i + 1]) for i in range(4)])
        self.d1, self.d2 = _Decoder(ch, 'tconv'), _Decoder(ch, 'bilinear')
    def forward(self, x):
        f = []
        for i, blk in enumerate(self.e):
            x = blk(x) if i == 0 else blk(F.max_pool2d(f[-1], 2))
            f.append(x)
        return self.d1(f), self.d2(f)

# ---- 3b. ResNet34 + 2 decoder ----
class _AttnGate(nn.Module):
    def __init__(self, cg, cs, ci):
        super().__init__()
        self.wg = nn.Conv2d(cg, ci, 1); self.ws = nn.Conv2d(cs, ci, 1); self.psi = nn.Conv2d(ci, 1, 1)
    def forward(self, g, s):
        return s * torch.sigmoid(self.psi(F.relu(self.wg(g) + self.ws(s))))

class _ResUp(nn.Module):
    def __init__(self, cin, cskip, cout, mode, attn):
        super().__init__()
        self.mode = mode
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2) if mode == 'tconv' else nn.Conv2d(cin, cout, 1)
        self.attn = _AttnGate(cout, cskip, max(cout // 2, 8)) if attn else None
        self.conv = _block(cskip + cout, cout)
    def forward(self, x, skip):
        if self.mode == 'tconv': x = self.up(x)
        else: x = self.up(F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False))
        if self.attn is not None: skip = self.attn(x, skip)
        return self.conv(torch.cat([skip, x], 1))

class _ResDecoder(nn.Module):
    """enc: 64(/2) 64(/4) 128(/8) 256(/16) 512(/32) -> logits full-res."""
    def __init__(self, mode, attn=False, drop=0.0, nc=1):
        super().__init__()
        self.u4 = _ResUp(512, 256, 256, mode, attn); self.u3 = _ResUp(256, 128, 128, mode, attn)
        self.u2 = _ResUp(128, 64, 64, mode, attn);   self.u1 = _ResUp(64, 64, 64, mode, attn)
        self.fin = _block(64, 32); self.out = nn.Conv2d(32, nc, 1)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
    def forward(self, f):
        f = [self.drop(t) for t in f]            # feature dropout độc lập cho mỗi decoder
        x = self.u4(f[4], f[3]); x = self.u3(x, f[2]); x = self.u2(x, f[1]); x = self.u1(x, f[0])
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        return self.out(self.fin(x))

class DualResUNet(nn.Module):
    def __init__(self, n_dec=2, asym=False, pretrained=True, feat_drop=0.3, evidential=False):
        super().__init__()
        import torchvision
        w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.n_dec = n_dec; self.evidential = evidential
        self.d1 = _ResDecoder('tconv', nc=2 if evidential else 1)
        if n_dec == 2: self.d2 = _ResDecoder('bilinear', attn=asym, drop=feat_drop if asym else 0.0, nc=1)
    def encoder_params(self):
        return [p for m in (self.stem, self.l1, self.l2, self.l3, self.l4) for p in m.parameters()]
    def decoder_params(self):
        return [p for n, p in self.named_parameters() if n.startswith('d')]
    def forward(self, x):
        f0 = self.stem(x); f1 = self.l1(self.pool(f0)); f2 = self.l2(f1); f3 = self.l3(f2); f4 = self.l4(f3)
        f = [f0, f1, f2, f3, f4]
        a = self.d1(f)
        return (a, self.d2(f)) if self.n_dec == 2 else (a, a)

# ---- 3c. ConvNeXt-Tiny + 2 decoder (Backbone-Agnostic Study) ----
class _ConvNeXtDecoder(nn.Module):
    """enc: 96(/4) 192(/8) 384(/16) 768(/32) -> logits full-res."""
    def __init__(self, mode, attn=False, drop=0.0, nc=1):
        super().__init__()
        self.u3 = _ResUp(768, 384, 256, mode, attn)
        self.u2 = _ResUp(256, 192, 128, mode, attn)
        self.u1 = _ResUp(128, 96, 64, mode, attn)
        self.up2 = _block(64, 32)
        self.fin = _block(32, 32)
        self.out = nn.Conv2d(32, nc, 1)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
    def forward(self, f):
        f = [self.drop(t) for t in f]
        x = self.u3(f[3], f[2]); x = self.u2(x, f[1]); x = self.u1(x, f[0])
        x = self.up2(F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False))
        x = self.fin(F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False))
        return self.out(x)

class DualConvNeXtUNet(nn.Module):
    def __init__(self, n_dec=2, asym=False, pretrained=True, feat_drop=0.3, evidential=False):
        super().__init__()
        import torchvision
        w = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        c = torchvision.models.convnext_tiny(weights=w)
        self.s1 = nn.Sequential(c.features[0], c.features[1])  # /4, 96
        self.s2 = nn.Sequential(c.features[2], c.features[3])  # /8, 192
        self.s3 = nn.Sequential(c.features[4], c.features[5])  # /16, 384
        self.s4 = nn.Sequential(c.features[6], c.features[7])  # /32, 768
        self.n_dec = n_dec; self.evidential = evidential
        self.d1 = _ConvNeXtDecoder('tconv', nc=2 if evidential else 1)
        if n_dec == 2:
            self.d2 = _ConvNeXtDecoder('bilinear', attn=asym, drop=feat_drop if asym else 0.0, nc=1)
    def encoder_params(self):
        return [p for m in (self.s1, self.s2, self.s3, self.s4) for p in m.parameters()]
    def decoder_params(self):
        return [p for n, p in self.named_parameters() if n.startswith('d')]
    def forward(self, x):
        f1 = self.s1(x); f2 = self.s2(f1); f3 = self.s3(f2); f4 = self.s4(f3)
        f = [f1, f2, f3, f4]
        a = self.d1(f)
        return (a, self.d2(f)) if self.n_dec == 2 else (a, a)

# ---- 3d. EfficientNet-B3 + 2 decoder (có skip /2 + SE-Block, 10.7M params) ----
class _EffNetB3Decoder(nn.Module):
    """enc: 24(/2) 32(/4) 48(/8) 136(/16) 384(/32) -> logits full-res."""
    def __init__(self, mode, attn=False, drop=0.0, nc=1):
        super().__init__()
        self.u4 = _ResUp(384, 136, 256, mode, attn); self.u3 = _ResUp(256, 48, 128, mode, attn)
        self.u2 = _ResUp(128, 32, 64, mode, attn);   self.u1 = _ResUp(64, 24, 64, mode, attn)
        self.fin = _block(64, 32); self.out = nn.Conv2d(32, nc, 1)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
    def forward(self, f):
        f = [self.drop(t) for t in f]
        x = self.u4(f[4], f[3]); x = self.u3(x, f[2]); x = self.u2(x, f[1]); x = self.u1(x, f[0])
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        return self.out(self.fin(x))

class DualEffNetB3UNet(nn.Module):
    def __init__(self, n_dec=2, asym=False, pretrained=True, feat_drop=0.3, evidential=False):
        super().__init__()
        import torchvision
        w = torchvision.models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        e = torchvision.models.efficientnet_b3(weights=w)
        self.s0 = nn.Sequential(e.features[0], e.features[1])  # /2, 24
        self.s1 = e.features[2]                                # /4, 32
        self.s2 = e.features[3]                                # /8, 48
        self.s3 = nn.Sequential(e.features[4], e.features[5])  # /16, 136
        self.s4 = nn.Sequential(e.features[6], e.features[7])  # /32, 384
        self.n_dec = n_dec; self.evidential = evidential
        self.d1 = _EffNetB3Decoder('tconv', nc=2 if evidential else 1)
        if n_dec == 2:
            self.d2 = _EffNetB3Decoder('bilinear', attn=asym, drop=feat_drop if asym else 0.0, nc=1)
    def encoder_params(self):
        return [p for m in (self.s0, self.s1, self.s2, self.s3, self.s4) for p in m.parameters()]
    def decoder_params(self):
        return [p for n, p in self.named_parameters() if n.startswith('d')]
    def forward(self, x):
        f0 = self.s0(x); f1 = self.s1(f0); f2 = self.s2(f1); f3 = self.s3(f2); f4 = self.s4(f3)
        f = [f0, f1, f2, f3, f4]
        a = self.d1(f)
        return (a, self.d2(f)) if self.n_dec == 2 else (a, a)

def build_model(cfg):
    if cfg['arch'] == 'scratch': return ScratchDualUNet()
    if cfg['arch'] == 'convnext_tiny':
        return DualConvNeXtUNet(n_dec=1 if cfg['mode'] == 'supervised' else 2, asym=cfg['asym'],
                                pretrained=cfg['pretrained'], feat_drop=cfg['feat_drop'],
                                evidential=cfg.get('evidential', False))
    if cfg['arch'] == 'efficientnet_b3':
        return DualEffNetB3UNet(n_dec=1 if cfg['mode'] == 'supervised' else 2, asym=cfg['asym'],
                                pretrained=cfg['pretrained'], feat_drop=cfg['feat_drop'],
                                evidential=cfg.get('evidential', False))
    return DualResUNet(n_dec=1 if cfg['mode'] == 'supervised' else 2, asym=cfg['asym'],
                       pretrained=cfg['pretrained'], feat_drop=cfg['feat_drop'],
                       evidential=cfg.get('evidential', False))

# =============================================================================
# 4. LOSS & BIẾN ĐỔI
# =============================================================================
def dice_loss(p, t, w=None, eps=1e-5):
    """Dice; nếu có w -> Weighted Dice: 1 - (2*sum(w p y)+e)/(sum(w p)+sum(w y)+e)."""
    if w is None: w = torch.ones_like(p)
    i = (w * p * t).sum((1, 2, 3)); u = (w * p).sum((1, 2, 3)) + (w * t).sum((1, 2, 3))
    return 1 - ((2 * i + eps) / (u + eps)).mean()

def wbce(p, t, w=None):
    l = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), t, reduction='none')
    if w is None: return l.mean()
    return (l * w).sum() / (w.sum() + 1e-6)

def evidential_from_logits(logits):
    """EVIL (CBM 2024): logits (B,2,H,W) -> (alpha, prob_fg (B,1,H,W), u_evid=2/S (B,1,H,W))."""
    ev = torch.exp(torch.tanh(logits.float()) / 0.25)
    alpha = ev + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    p_fg = (alpha / S)[:, 1:2]
    u = 2.0 / S
    return alpha, p_fg, u

def edl_digamma_loss(alpha, y, w=None, anneal=1.0):
    """Evidential Digamma Loss + KL regularization (EVIL) cho bài toán nhị phân."""
    y_oh = torch.cat([1.0 - y, y], dim=1)
    S = alpha.sum(dim=1, keepdim=True)
    err = (y_oh * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1, keepdim=True)
    # KL(Dir(tilde_alpha) || Dir(1, 1))
    ta = y_oh + (1.0 - y_oh) * alpha
    tS = ta.sum(dim=1, keepdim=True)
    kl = (torch.lgamma(tS) - torch.lgamma(ta).sum(dim=1, keepdim=True) - math.lgamma(2.0)
          + ((ta - 1.0) * (torch.digamma(ta) - torch.digamma(tS))).sum(dim=1, keepdim=True))
    loss = err + 0.1 * anneal * kl
    if w is None: return loss.mean()
    return (loss * w).sum() / (w.sum() + 1e-6)

def _head_probs(a, b):
    """Trả (p1, p2, u_evid_or_None) từ cặp logits (a, b) của 2 decoder."""
    if a.shape[1] == 2:
        _, p1, u_ev = evidential_from_logits(a)
    else:
        p1, u_ev = torch.sigmoid(a.float()), None
    p2 = torch.sigmoid(b.float()) if b.shape[1] == 1 else evidential_from_logits(b)[1]
    return p1, p2, u_ev

def binary_entropy(p, eps=1e-6):
    p = p.clamp(eps, 1 - eps)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))

def jsd_binary(p1, p2, eps=1e-6):
    """Jensen-Shannon Divergence (KL đối xứng, ổn định số, nằm trong [0, ln 2])."""
    p1, p2 = p1.clamp(eps, 1 - eps), p2.clamp(eps, 1 - eps)
    m = 0.5 * (p1 + p2)
    kl1 = p1 * torch.log(p1 / m) + (1 - p1) * torch.log((1 - p1) / (1 - m))
    kl2 = p2 * torch.log(p2 / m) + (1 - p2) * torch.log((1 - p2) / (1 - m))
    return (0.5 * (kl1 + kl2)).clamp_min(0.0)

def compute_unc_weight(p1, p2, cfg):
    """Tính (bản đồ bất định u, bản đồ trọng số w) theo cfg['unc_mode']."""
    mode = cfg.get('unc_mode', 'l1')
    pm = 0.5 * (p1 + p2)
    if mode == 'jsd':
        u = jsd_binary(p1, p2)
    elif mode == 'comb':
        u_l1 = (p1 - p2).abs()
        u_ent = binary_entropy(pm) / math.log(2.0)   # chuẩn hoá về [0, 1]
        u = 0.5 * u_l1 + 0.5 * u_ent
    else:                                            # 'l1' hoặc 'hard'
        u = (p1 - p2).abs()
    if not cfg.get('use_uncertainty', False):
        return u, torch.ones_like(u)
    if mode == 'hard':                               # lọc ngưỡng cứng: loại top unc_drop_frac mỗi ảnh
        q = 1.0 - float(cfg.get('unc_drop_frac', 0.10))
        flat = u.flatten(1)
        thr = torch.quantile(flat, q, dim=1).view(-1, 1, 1, 1)
        w = (u <= thr).float()
    else:
        if cfg.get('unc_norm_batch', False):
            q95 = torch.quantile(u.detach().flatten()[::7], 0.95).clamp_min(1e-4)
            u_s = (u / q95).clamp(0.0, 2.0)
            w = torch.exp(-float(cfg.get('beta_norm', 1.0)) * u_s)
        else:
            w = torch.exp(-cfg['beta'] * u)
    return u, w

def _boundary_band(mask, k=7):
    """Dải biên tổn thương bằng morphological gradient (dilation - erosion)."""
    pad = k // 2
    dil = F.max_pool2d(mask, k, stride=1, padding=pad)
    ero = -F.max_pool2d(-mask, k, stride=1, padding=pad)
    return (dil - ero).clamp(0.0, 1.0)

def sharpen(p, T):                                   # Eq.10
    a, b = p ** (1 / T), (1 - p) ** (1 / T); return a / (a + b + 1e-8)

def rampup(it, w_max, rampup_iters):                 # Gaussian warm-up, độc lập với tổng số iter
    t = np.clip(it / max(rampup_iters, 1), 0, 1); return w_max * float(np.exp(-5 * (1 - t) ** 2))

@torch.no_grad()
def ema_update(teacher, student, alpha, it):
    a = min(1 - 1 / (it + 1), alpha)
    for pt, ps in zip(teacher.parameters(), student.parameters()): pt.mul_(a).add_(ps.detach(), alpha=1 - a)
    for bt, bs in zip(teacher.buffers(), student.buffers()): bt.copy_(bs)

def weak_aug(x):                                     # nhiễu + đổi sáng nhẹ (không đổi hình học)
    return x + 0.1 * torch.randn_like(x).clamp(-0.2, 0.2) + 0.1 * (torch.rand(x.size(0), 1, 1, 1, device=x.device) - .5)

_G5 = None
def strong_aug(x):
    """Augment mạnh về màu: độ sáng / tương phản / bão hoà + blur + nhiễu. Không đổi hình học."""
    global _G5
    B, dev = x.size(0), x.device
    mean, std = MEAN.to(dev)[None], STD.to(dev)[None]
    x = (x * std + mean).clamp(0, 1)
    r = lambda lo, hi: torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi)
    x = x * r(0.6, 1.4)
    m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * r(0.6, 1.4) + m
    g = x.mean(1, keepdim=True); x = ((x - g) * r(0.6, 1.4) + g).clamp(0, 1)
    if _G5 is None or _G5.device != dev:
        k = torch.exp(-torch.arange(-2, 3, device=dev).float() ** 2 / 2.0); k = (k[:, None] * k[None]); k = k / k.sum()
        _G5 = k.expand(3, 1, 5, 5).contiguous()
    xb = F.conv2d(F.pad(x, (2, 2, 2, 2), mode='reflect'), _G5, groups=3)
    x = torch.where(torch.rand(B, 1, 1, 1, device=dev) < 0.5, xb, x)
    x = (x + 0.03 * torch.randn_like(x)).clamp(0, 1)
    return (x - mean) / std

def mixup(xu, xl_shuf, alpha):                       # Eq.3-5 (bản gốc DCPA)
    lam = np.random.beta(alpha, alpha); lam = max(lam, 1 - lam)
    idx = torch.arange(xu.size(0), device=xu.device) % xl_shuf.size(0)
    return lam * xu + (1 - lam) * xl_shuf[idx]

def cutmix_mask(B, H, W, prob, dev):
    m = torch.zeros(B, 1, H, W, device=dev)
    for b in range(B):
        if random.random() < prob:
            s = math.sqrt(random.uniform(0.15, 0.5)); h, w = int(H * s), int(W * s)
            y0, x0 = random.randint(0, H - h), random.randint(0, W - w); m[b, :, y0:y0 + h, x0:x0 + w] = 1
    return m

def bcp_box_mask(B, H, W, beta_ratio, dev):
    """Mask hình chữ nhật BCP: 1 bên trong hộp kích thước (beta*H x beta*W), 0 bên ngoài."""
    m = torch.zeros(B, 1, H, W, device=dev)
    h, w = max(1, int(round(H * beta_ratio))), max(1, int(round(W * beta_ratio)))
    for b in range(B):
        y0 = random.randint(0, H - h); x0 = random.randint(0, W - w)
        m[b, :, y0:y0 + h, x0:x0 + w] = 1.0
    return m

# =============================================================================
# 6. ĐÁNH GIÁ
# =============================================================================
def _pred_prob(model, x, amp):
    with torch.autocast('cuda', dtype=torch.float16, enabled=amp and DEV == 'cuda'):
        a, b = model(x)
    p1, p2, _ = _head_probs(a, b)
    return 0.5 * (p1 + p2)

@torch.no_grad()
def evaluate(model, ds, amp=True, bs=16):
    """Dice / IoU (%) trung bình trên từng ảnh."""
    model.eval(); dices, ious = [], []
    for x, y in DataLoader(ds, bs, shuffle=False, num_workers=0):
        x, y = x.to(DEV), y.to(DEV)
        pr = (_pred_prob(model, x, amp) > 0.5).float()
        i = (pr * y).sum((1, 2, 3)); u = pr.sum((1, 2, 3)) + y.sum((1, 2, 3))
        dices.append(((2 * i + 1e-5) / (u + 1e-5)).cpu()); ious.append(((i + 1e-5) / (u - i + 1e-5)).cpu())
    return torch.cat(dices).mean().item() * 100, torch.cat(ious).mean().item() * 100

def _surf(m):
    from scipy import ndimage as ndi
    return m & ~ndi.binary_erosion(m, border_value=0)

def hd95_asd(pred, gt):
    from scipy import ndimage as ndi
    if pred.sum() == 0 or gt.sum() == 0: return np.nan, np.nan
    sp, sg = _surf(pred), _surf(gt)
    d1 = ndi.distance_transform_edt(~sg)[sp]; d2 = ndi.distance_transform_edt(~sp)[sg]
    d = np.concatenate([d1, d2]); return float(np.percentile(d, 95)), float((d1.mean() + d2.mean()) / 2)

def largest_cc(m):
    from scipy import ndimage as ndi
    lab, n = ndi.label(m)
    if n <= 1: return m
    sizes = ndi.sum(m, lab, range(1, n + 1)); return lab == (1 + int(np.argmax(sizes)))

@torch.no_grad()
def evaluate_full(model, ds, post=True, amp=True, bs=16):
    """Dice, IoU, 95HD, ASD (pixel @ img x img) + hậu xử lý giữ thành phần liên thông lớn nhất."""
    model.eval(); D, J, H, A, empty = [], [], [], [], 0
    for x, y in DataLoader(ds, bs, shuffle=False, num_workers=0):
        p = (_pred_prob(model, x.to(DEV), amp) > 0.5).cpu().numpy()[:, 0]; g = y.numpy()[:, 0] > 0.5
        for pi, gi in zip(p, g):
            if post and pi.any(): pi = largest_cc(pi)
            i = (pi & gi).sum(); u = pi.sum() + gi.sum()
            D.append((2 * i + 1e-5) / (u + 1e-5)); J.append((i + 1e-5) / (u - i + 1e-5))
            h, a = hd95_asd(pi, gi); H.append(h); A.append(a); empty += int(not pi.any())
    return dict(Dice=100 * float(np.mean(D)), IoU=100 * float(np.mean(J)),
                HD95=float(np.nanmean(H)), ASD=float(np.nanmean(A)), n=len(D), n_empty_pred=empty)

# =============================================================================
# 5. HUẤN LUYỆN
# =============================================================================
def _make_opt(model, cfg):
    if cfg['optim'] == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=cfg['lr'], momentum=cfg['momentum'], weight_decay=cfg['wd'], nesterov=True)
    if hasattr(model, 'encoder_params'):
        groups = [dict(params=model.encoder_params(), lr=cfg['lr'] * cfg['enc_lr_mult'], base=cfg['enc_lr_mult']),
                  dict(params=model.decoder_params(), lr=cfg['lr'], base=1.0)]
    else:
        groups = [dict(params=model.parameters(), lr=cfg['lr'], base=1.0)]
    return torch.optim.AdamW(groups, weight_decay=cfg['wd'])

def _set_lr(opt, cfg, it):
    f = (1 - (it - 1) / cfg['iters']) ** 0.9
    for g in opt.param_groups: g['lr'] = cfg['lr'] * g.get('base', 1.0) * f

def _save(path, obj):
    tmp = path + '.tmp'; torch.save(obj, tmp); os.replace(tmp, path)

def load_model_from_ckpt(path, cfg=None):
    """Nạp best.pth (dict {cfg,state}) hoặc state_dict thô (Bước 1). Trả (model, cfg)."""
    obj = torch.load(path, map_location=DEV, weights_only=False)
    if isinstance(obj, dict) and 'state' in obj:
        cfg = obj['cfg']; sd = obj['state']
    else:
        assert cfg is not None, "Checkpoint thô: cần truyền cfg"
        sd = obj
    cfg = dict(cfg, pretrained=False)
    m = build_model(cfg).to(DEV); m.load_state_dict(sd); return m.eval(), cfg

def train(cfg, data, run_dir, resume=True, report_fn=None, verbose=True):
    """
    Huấn luyện 1 cấu hình. mode='supervised' chỉ dùng ảnh có nhãn; mode='dcpa' dùng thêm ảnh chưa nhãn.
    Lưu run_dir/{last.pth, best.pth, log.csv}. report_fn(it, val_dice) dùng cho Optuna (có thể raise để cắt tỉa).
    Chỉ nhìn tập VAL để chọn best.pth.
    """
    os.makedirs(run_dir, exist_ok=True)
    LAST, BEST, LOG = f"{run_dir}/last.pth", f"{run_dir}/best.pth", f"{run_dir}/log.csv"
    seed_all(cfg['seed']); amp = cfg['amp'] and DEV == 'cuda'
    sup_only = cfg['mode'] == 'supervised'
    if not sup_only: assert data['ds_u'] is not None, "DCPA cần ảnh chưa nhãn (labeled_ratio < 1)"

    kw = dict(num_workers=cfg['num_workers'], drop_last=True, pin_memory=(DEV == 'cuda'), persistent_workers=cfg['num_workers'] > 0)
    dl_l = _infinite(DataLoader(data['ds_l'], cfg['bs_l'], shuffle=True, **kw))
    dl_u = None if sup_only else _infinite(DataLoader(data['ds_u'], cfg['bs_u'], shuffle=True, **kw))

    student = build_model(cfg).to(DEV)
    teacher = build_model(cfg).to(DEV) if not sup_only else None
    if teacher is not None:
        teacher.load_state_dict(student.state_dict())
        for p in teacher.parameters(): p.requires_grad_(False)
    opt = _make_opt(student, cfg); scaler = torch.amp.GradScaler('cuda', enabled=amp)
    start, best = 1, 0.0

    if resume and os.path.exists(LAST):
        ck = torch.load(LAST, map_location=DEV, weights_only=False)
        student.load_state_dict(ck['student']); opt.load_state_dict(ck['opt'])
        if teacher is not None: teacher.load_state_dict(ck['teacher'])
        if 'scaler' in ck: scaler.load_state_dict(ck['scaler'])
        start, best = ck['it'] + 1, ck['best']
        random.setstate(ck['rng']['py']); np.random.set_state(ck['rng']['np'])
        torch.set_rng_state(ck['rng']['torch'].cpu())
        if DEV == 'cuda': torch.cuda.set_rng_state_all([s.cpu() for s in ck['rng']['cuda']])
        if start > cfg['iters']:
            print(f"[{os.path.basename(run_dir)}] đã hoàn thành trước đó (best val Dice {best:.2f})"); return dict(best=best, it=ck['it'])
        print(f"Tiếp tục từ iteration {ck['it']} (best val Dice = {best:.2f})")
    elif not os.path.exists(LOG) or not resume:
        with open(LOG, 'w') as f: f.write('iter,loss,sup,unsup,con,lambda,u_mean,u_p95,val_dice,val_iou,time\n')
    with open(f"{run_dir}/cfg.json", 'w') as f: json.dump(cfg, f, indent=1)

    K, T, H = cfg['K'], cfg['T'], cfg['H']
    t0 = time.time(); u_mean = u_p95 = float('nan'); L_unsup = L_con = torch.zeros(()); lam = 0.0
    ac = lambda: torch.autocast('cuda', dtype=torch.float16, enabled=amp)
    sig = lambda t: torch.sigmoid(t.float())

    for it in range(start, cfg['iters'] + 1):
        student.train()
        if teacher is not None:
            teacher.eval() if cfg.get('teacher_eval', False) else teacher.train()
        xl, yl = [t.to(DEV, non_blocking=True) for t in next(dl_l)]
        _set_lr(opt, cfg, it)

        if sup_only:
            xl_hat = weak_aug(xl)
            with ac(): a, b = student(xl_hat)
            p = (sig(a) + sig(b)) / 2
            L_sup = dice_loss(p, yl) + wbce(p, yl); loss = L_sup
        elif it <= cfg.get('pretrain_iters', 0):
            # Giai đoạn tiền huấn luyện Copy-Paste chỉ trên ảnh có nhãn (BCP Sec 3.1.2)
            xl_hat = weak_aug(xl)
            perm = torch.randperm(xl_hat.size(0), device=DEV)
            m = bcp_box_mask(xl_hat.size(0), xl_hat.size(2), xl_hat.size(3), cfg.get('bcp_beta', 2 / 3), DEV)
            xm = xl_hat * (1 - m) + xl_hat[perm] * m
            ym = yl * (1 - m) + yl[perm] * m
            with ac(): a, b = student(xm)
            p = (sig(a) + sig(b)) / 2
            L_sup = dice_loss(p, ym) + wbce(p, ym)
            L_unsup = torch.zeros(()); L_con = torch.zeros(()); lam = 0.0; loss = L_sup
            if it == cfg.get('pretrain_iters', 0) and teacher is not None:
                teacher.load_state_dict(student.state_dict())
        else:
            xu = next(dl_u)[0].to(DEV, non_blocking=True)
            xl_hat = weak_aug(xl)
            # ---- 1) nhãn giả + độ bất định từ TEACHER (trên view yếu hoặc TTA flip) ----
            if cfg.get('teacher_tta_flip', False):
                xu_f = torch.flip(xu, [-1])
                with torch.no_grad(), ac():
                    a0, b0 = teacher(xu)
                    a1, b1 = teacher(xu_f)
                outs = [(a0, b0), (torch.flip(a1, [-1]), torch.flip(b1, [-1]))]
                views = [xu, xu]
            else:
                views = [weak_aug(xu) for _ in range(K)]
                with torch.no_grad(), ac():
                    outs = [teacher(v) for v in views]
            ps, u_list, w_list = [], [], []
            for a, b in outs:
                p1_t, p2_t, u_ev_t = _head_probs(a, b)
                ps.append(0.5 * (p1_t + p2_t))
                if u_ev_t is not None:
                    ui = 0.5 * u_ev_t + 0.5 * (p1_t - p2_t).abs()
                    wi = torch.exp(-cfg['beta'] * ui) if cfg.get('use_uncertainty', False) else torch.ones_like(ui)
                else:
                    ui, wi = compute_unc_weight(p1_t, p2_t, cfg)
                u_list.append(ui); w_list.append(wi)
            P = (torch.stack(ps).mean(0) >= H).float()
            u = torch.stack(u_list).mean(0)
            wU = torch.stack(w_list).mean(0)
            if cfg.get('use_uncertainty', False) and cfg.get('unc_mode', 'l1') == 'hard':
                wU = (wU >= 0.5).float()
            if cfg.get('use_bcp', False) and not cfg.get('use_uncertainty', False):
                wU = torch.full_like(u, float(cfg.get('bcp_alpha', 0.5)))
            # ---- 2) dữ liệu trộn + nhãn + bản đồ trọng số ----
            perm = torch.randperm(xl_hat.size(0), device=DEV)
            xl_s, yl_s = xl_hat[perm], yl[perm]
            idx = torch.arange(xu.size(0), device=DEV) % xl_s.size(0)
            mixed = []
            if cfg.get('use_bcp', False):
                # BCP 2 chiều: Outward (labeled trong hộp, unlabeled ngoài) + Inward (unlabeled trong hộp, labeled ngoài)
                perm2 = torch.randperm(xl_hat.size(0), device=DEV)
                xl_s2, yl_s2 = xl_hat[perm2], yl[perm2]
                m_out = bcp_box_mask(xu.size(0), xu.size(2), xu.size(3), cfg.get('bcp_beta', 2 / 3), DEV)
                m_in  = bcp_box_mask(xu.size(0), xu.size(2), xu.size(3), cfg.get('bcp_beta', 2 / 3), DEV)
                xu_s1 = strong_aug(xu) if cfg.get('use_uncertainty', False) else views[0]
                xu_s2 = strong_aug(xu) if cfg.get('use_uncertainty', False) else views[-1]
                # Chiều ra (Outward): labeled trong hộp (w=1), unlabeled ngoài hộp (w=wU)
                mixed.append((xu_s1 * (1 - m_out) + xl_s[idx] * m_out,
                              P * (1 - m_out) + yl_s[idx] * m_out,
                              wU * (1 - m_out) + m_out))
                # Chiều vào (Inward): unlabeled trong hộp (w=wU), labeled ngoài hộp (w=1)
                mixed.append((xl_s2[idx] * (1 - m_in) + xu_s2 * m_in,
                              yl_s2[idx] * (1 - m_in) + P * m_in,
                              (1 - m_in) + wU * m_in))
            else:
                for k in range(K):
                    if cfg['use_cutmix']:           # M1: Weak(teacher)–Strong(student) + CutMix có trộn nhãn
                        m = cutmix_mask(xu.size(0), xu.size(2), xu.size(3), cfg['cutmix_prob'], DEV)
                        xm = strong_aug(xu) * (1 - m) + xl_s[idx] * m
                        Y = P * (1 - m) + yl_s[idx] * m
                        Wm = wU * (1 - m) + m                 # vùng lấy từ ảnh có nhãn: w = 1
                    else:                            # DCPA gốc: Mixup, nhãn = P
                        xm, Y, Wm = mixup(views[k], xl_s, cfg['mix_alpha']), P, wU
                    mixed.append((xm, Y, Wm))
            # ---- 3) student ----
            anneal = min(1.0, it / max(cfg['rampup_iters'], 1))
            with ac(): a, b = student(xl_hat)
            if a.shape[1] == 2:
                alpha1_l, pl1, _ = evidential_from_logits(a); pl2 = sig(b); p = 0.5 * (pl1 + pl2)
                L_sup = dice_loss(p, yl) + 0.5 * edl_digamma_loss(alpha1_l, yl, anneal=anneal) + 0.5 * wbce(pl2, yl)
            else:
                p = (sig(a) + sig(b)) / 2
                bw = float(cfg.get('boundary_weight', 0.0))
                w_sup = (1.0 + bw * _boundary_band(yl)) if bw > 0 else None
                L_sup = dice_loss(p, yl, w_sup) + wbce(p, yl, w_sup)
            L_unsup, L_con = 0, 0
            n_mix = len(mixed)
            bw = float(cfg.get('boundary_weight', 0.0))
            for xm, Y, Wm in mixed:
                with ac(): a, b = student(xm)
                if a.shape[1] == 2:
                    alpha1_u, p1, _ = evidential_from_logits(a); p2 = sig(b); p = 0.5 * (p1 + p2)
                    lu = dice_loss(p, Y, Wm) + 0.25 * edl_digamma_loss(alpha1_u, Y, Wm, anneal=anneal)
                else:
                    p1, p2 = sig(a), sig(b); p = (p1 + p2) / 2
                    w_u = Wm * (1.0 + 0.5 * bw * _boundary_band(Y)) if bw > 0 else Wm
                    lu = dice_loss(p, Y, w_u)
                    if cfg['unsup_bce'] > 0: lu = lu + cfg['unsup_bce'] * wbce(p, Y, w_u)
                L_unsup = L_unsup + lu / n_mix
                s1, s2 = sharpen(p1.detach(), T), sharpen(p2.detach(), T)
                L_con = L_con + (F.mse_loss(p1, s2) + F.mse_loss(p2, s1)) / n_mix
            eff_it = max(1, it - cfg.get('pretrain_iters', 0))
            lam = rampup(eff_it, cfg['w_max'], cfg['rampup_iters'])
            loss = (L_unsup if cfg.get('use_bcp', False) and not cfg.get('use_uncertainty', False) else L_sup + L_unsup) + lam * L_con

        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if teacher is not None and it > cfg.get('pretrain_iters', 0):
            ema_update(teacher, student, cfg['ema'], it - cfg.get('pretrain_iters', 0))

        if it % cfg['eval_every'] == 0 or it == cfg['iters']:
            ev = teacher if (teacher is not None and it > cfg.get('pretrain_iters', 0)) else student
            d, j = evaluate(ev, data['ds_v'], amp)
            if not sup_only and it > cfg.get('pretrain_iters', 0):
                uu = u.flatten(); u_mean = uu.mean().item(); u_p95 = torch.quantile(uu[::7], 0.95).item()
            if d > best:
                best = d; _save(BEST, dict(cfg=cfg, state=ev.state_dict(), it=it, val_dice=d))
            el = time.time() - t0
            if verbose:
                print(f"it {it:6d} loss {loss.item():.3f} sup {L_sup.item():.3f} unsup {float(L_unsup):.3f} con {float(L_con):.4f} "
                      f"lam {lam:.3f} |u| {u_mean:.3f}/{u_p95:.3f} | val Dice {d:.2f} IoU {j:.2f} | best {best:.2f} | {el/60:.1f} phút")
            with open(LOG, 'a') as f:
                f.write(f"{it},{loss.item():.4f},{L_sup.item():.4f},{float(L_unsup):.4f},{float(L_con):.5f},{lam:.4f},"
                        f"{u_mean:.4f},{u_p95:.4f},{d:.2f},{j:.2f},{el:.0f}\n")
            if report_fn is not None: report_fn(it, d)
        if cfg['save_ckpt'] and (it % cfg['save_every'] == 0 or it == cfg['iters']):
            st = dict(it=it, best=best, cfg=cfg, student=student.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                      rng=dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                               cuda=torch.cuda.get_rng_state_all() if DEV == 'cuda' else []))
            if teacher is not None: st['teacher'] = teacher.state_dict()
            _save(LAST, st)
    return dict(best=best, it=cfg['iters'])

# =============================================================================
# 7. TIỆN ÍCH COLAB / TỔNG HỢP
# =============================================================================
def setup_drive(out_root='/content/drive/MyDrive/NCKH/Duy/runs',
                candidates=('/content/drive/MyDrive/datasets/isic2018', '/content/drive/MyDrive/NCKH/datasets/isic2018')):
    from google.colab import drive
    drive.mount('/content/drive')
    root = next((p for p in candidates if os.path.exists(p)), None)
    assert root, "Chưa tìm thấy thư mục isic2018 trong My Drive."
    os.makedirs(out_root, exist_ok=True)
    print("Dữ liệu:", root, "\nKết quả:", out_root)
    return root, out_root

def copy_local(root, dst='/content/isic2018_local', subs=('train', 'val', 'test')):
    """Chép dữ liệu từ Drive về ổ cục bộ (nhanh hơn nhiều); bỏ qua file lỗi trên Drive."""
    def safe_copy(s, d):
        if os.path.exists(d): return
        try: shutil.copy2(s, d)
        except OSError as e: print("Bỏ qua file lỗi:", os.path.basename(s), e)
    for sub in subs:
        s = f'{root}/{sub}'
        if os.path.exists(s):
            print("Chép", sub, "..."); shutil.copytree(s, f'{dst}/{sub}', copy_function=safe_copy, dirs_exist_ok=True)
    return dst

def summarize_runs(out_root, pattern='*'):
    """Bảng best val Dice của các run có log.csv (dùng để so sánh ablation)."""
    import pandas as pd
    rows = []
    for d in sorted(glob.glob(f'{out_root}/{pattern}')):
        lg = f'{d}/log.csv'
        if not os.path.exists(lg): continue
        df = pd.read_csv(lg).drop_duplicates('iter', keep='last')
        if len(df) == 0 or 'val_dice' not in df: continue
        r = df.loc[df.val_dice.idxmax()]
        rows.append(dict(run=os.path.basename(d), best_val_dice=r.val_dice, val_iou=r.val_iou, best_iter=int(r.iter), last_iter=int(df.iter.max())))
    return pd.DataFrame(rows)

# =============================================================================
# 8. ĐÁNH GIÁ ĐỘ BẤT ĐỊNH, CHI PHÍ & THỐNG KÊ (BƯỚC 6 — RQ2, RQ3)
# =============================================================================
@torch.no_grad()
def evaluate_detailed(model, ds, post=True, amp=True, bs=16):
    """Trả DataFrame từng ảnh: Dice, IoU, Sens, Spec, HD95, ASD (phục vụ báo cáo + Wilcoxon)."""
    import pandas as pd
    model.eval(); rows = []
    idx = 0
    for x, y in DataLoader(ds, bs, shuffle=False, num_workers=0):
        p = (_pred_prob(model, x.to(DEV), amp) > 0.5).cpu().numpy()[:, 0]
        g = y.numpy()[:, 0] > 0.5
        for pi, gi in zip(p, g):
            if post and pi.any(): pi = largest_cc(pi)
            tp = float((pi & gi).sum()); fp = float((pi & ~gi).sum())
            fn = float((~pi & gi).sum()); tn = float((~pi & ~gi).sum())
            dice = (2 * tp + 1e-5) / (2 * tp + fp + fn + 1e-5)
            iou  = (tp + 1e-5) / (tp + fp + fn + 1e-5)
            sens = (tp + 1e-5) / (tp + fn + 1e-5)
            spec = (tn + 1e-5) / (tn + fp + 1e-5)
            h, a = hd95_asd(pi, gi)
            rows.append(dict(idx=idx, Dice=100 * dice, IoU=100 * iou,
                             Sens=100 * sens, Spec=100 * spec, HD95=h, ASD=a))
            idx += 1
    return pd.DataFrame(rows)

@torch.no_grad()
def mc_dropout_predict(model, x, T=8, amp=True):
    """Chạy T lượt forward có bật Dropout2d (giữ BatchNorm ở eval) -> (mean_prob, var_map)."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()
    preds = []
    for _ in range(T):
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp and DEV == 'cuda'):
            a, b = model(x)
        p1, p2, _ = _head_probs(a, b)
        preds.append(0.5 * (p1 + p2))
    model.eval()
    st = torch.stack(preds, 0)
    return st.mean(0), st.var(0, unbiased=False)

@torch.no_grad()
def evaluate_uncertainty_suite(model, ds, mc_T=8, drop_fracs=(0.0, 0.05, 0.10, 0.15), amp=True, bs=8):
    """
    Đánh giá 4 bản đồ bất định (Dual-L1, Dual-JSD, Entropy, MC-Dropout) trên cùng mô hình:
      - AUROC & AUPRC phát hiện pixel dự đoán sai (pred != gt)
      - Đường cong Dice sau khi loại 0%, 5%, 10%, 15% pixel bất định cao nhất (+ Random, Oracle)
    """
    import pandas as pd
    from sklearn.metrics import roc_auc_score, average_precision_score
    model.eval()
    has_evid = getattr(model, 'evidential', False)
    methods = ['Dual-L1', 'Dual-JSD', 'Entropy'] + (['Evidential(2/S)', 'Evid+L1'] if has_evid else []) + [f'MC-Dropout(T={mc_T})']
    auroc = {m: [] for m in methods}; auprc = {m: [] for m in methods}
    rej = {m: {f: [] for f in drop_fracs} for m in methods + ['Random', 'Oracle']}
    rng = np.random.RandomState(1337)

    for x, y in DataLoader(ds, bs, shuffle=False, num_workers=0):
        x = x.to(DEV)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp and DEV == 'cuda'):
            a, b = model(x)
        p1, p2, u_ev = _head_probs(a, b)
        pm = 0.5 * (p1 + p2)
        u_l1  = (p1 - p2).abs()
        u_jsd = jsd_binary(p1, p2)
        u_ent = binary_entropy(pm)
        _, u_mc = mc_dropout_predict(model, x, T=mc_T, amp=amp)

        pm_np = pm.cpu().numpy()[:, 0]; g_np = (y.numpy()[:, 0] > 0.5)
        maps = {
            'Dual-L1': u_l1.cpu().numpy()[:, 0],
            'Dual-JSD': u_jsd.cpu().numpy()[:, 0],
            'Entropy': u_ent.cpu().numpy()[:, 0],
            f'MC-Dropout(T={mc_T})': u_mc.cpu().numpy()[:, 0],
        }
        if has_evid and u_ev is not None:
            maps['Evidential(2/S)'] = u_ev.cpu().numpy()[:, 0]
            maps['Evid+L1'] = (0.5 * u_ev + 0.5 * u_l1).cpu().numpy()[:, 0]
        for i in range(pm_np.shape[0]):
            pi = pm_np[i] > 0.5; gi = g_np[i]
            err = (pi != gi).astype(np.uint8).ravel()
            has_both = (err.sum() > 0) and (err.sum() < err.size)
            all_maps = dict(maps)
            # Random & Oracle cho đường cong loại pixel
            rand_u = rng.rand(err.size)
            orac_u = err.astype(np.float32) + 1e-4 * rng.rand(err.size)
            for m in methods:
                u_flat = maps[m][i].ravel()
                if has_both:
                    auroc[m].append(roc_auc_score(err, u_flat))
                    auprc[m].append(average_precision_score(err, u_flat))
                for f in drop_fracs:
                    keep = np.ones(err.size, dtype=bool) if f == 0 else (u_flat <= np.quantile(u_flat, 1.0 - f))
                    pf, gf = pi.ravel()[keep], gi.ravel()[keep]
                    inter = (pf & gf).sum(); union = pf.sum() + gf.sum()
                    rej[m][f].append(100.0 * (2 * inter + 1e-5) / (union + 1e-5))
            for m, u_flat in [('Random', rand_u), ('Oracle', orac_u)]:
                for f in drop_fracs:
                    keep = np.ones(err.size, dtype=bool) if f == 0 else (u_flat <= np.quantile(u_flat, 1.0 - f))
                    pf, gf = pi.ravel()[keep], gi.ravel()[keep]
                    inter = (pf & gf).sum(); union = pf.sum() + gf.sum()
                    rej[m][f].append(100.0 * (2 * inter + 1e-5) / (union + 1e-5))

    summary_rows = []
    for m in methods:
        row = dict(Method=m, AUROC=100 * float(np.mean(auroc[m])), AUPRC=100 * float(np.mean(auprc[m])))
        for f in drop_fracs:
            row[f'Dice_drop{int(f*100)}%'] = float(np.mean(rej[m][f]))
        summary_rows.append(row)
    rej_df = pd.DataFrame({m: {f'{int(f*100)}%': float(np.mean(rej[m][f])) for f in drop_fracs} for m in rej}).T
    return pd.DataFrame(summary_rows), rej_df

@torch.no_grad()
def benchmark_inference(model, img=256, mc_T=8, n_warmup=5, n_runs=30, amp=True):
    """Đo tốc độ (ms/ảnh, FPS) và đỉnh VRAM (MB): Đa decoder 1 lượt vs MC Dropout T lượt."""
    import pandas as pd
    x = torch.randn(1, 3, img, img, device=DEV)
    rows = []
    for name, fn in [
        ('Dual-Decoder (1 pass)', lambda: _pred_prob(model, x, amp)),
        (f'MC-Dropout ({mc_T} passes)', lambda: mc_dropout_predict(model, x, T=mc_T, amp=amp)),
    ]:
        if DEV == 'cuda': torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        for _ in range(n_warmup): fn()
        if DEV == 'cuda': torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs): fn()
        if DEV == 'cuda': torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / n_runs
        vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if DEV == 'cuda' else 0.0
        rows.append(dict(Method=name, ms_per_img=round(ms, 2), FPS=round(1000.0 / ms, 1), Peak_VRAM_MB=round(vram, 1)))
    return pd.DataFrame(rows)
