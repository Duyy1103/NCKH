# ============ DCPA (2D) cho ISIC 2018 Task 1 - chay tung CELL trong Colab ============
# Tai hien: "Dual-Decoder Consistency via Pseudo-Labels Guided Data Augmentation" (arXiv 2308.16573)

# ---------- CELL 1: Mount Drive ----------
import os, glob
from google.colab import drive
drive.mount('/content/drive')
paths = ['/content/drive/MyDrive/datasets/isic2018',
         '/content/drive/MyDrive/NCKH/datasets/isic2018']
ROOT = next((p for p in paths if os.path.exists(p)), None)
assert ROOT, "Chua tim thay thu muc isic2018"
print("OK:", ROOT)

# ---------- CELL 2: Config + tim file ----------
import random, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

CFG = dict(img=256, labeled_ratio=0.10, seed=1337,
           iters=30000, bs_l=12, bs_u=12, lr=0.01, wd=1e-4, momentum=0.9,
           K=2, T=0.1, H=0.5, mix_alpha=0.75, ema=0.99, w_max=0.1,
           eval_every=500)
dev = 'cuda'
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(CFG['seed'])

# ISIC2018 Task1: anh *.jpg, mask *_segmentation.png (tim de quy, khong phu thuoc cau truc thu muc)
imgs = sorted(glob.glob(f'{ROOT}/**/ISIC_*.jpg', recursive=True))
msks = {os.path.basename(p).replace('_segmentation.png', ''): p
        for p in glob.glob(f'{ROOT}/**/ISIC_*_segmentation.png', recursive=True)}
pairs = [(i, msks[os.path.basename(i)[:-4]]) for i in imgs if os.path.basename(i)[:-4] in msks]
print("So cap anh-mask:", len(pairs))   # ky vong 2594

# Chia train/val/test = 70/10/20 (co dinh seed), roi chon labeled/unlabeled trong train
rng = random.Random(CFG['seed']); rng.shuffle(pairs)
n = len(pairs); n_tr, n_va = int(.7*n), int(.1*n)
train_p, val_p, test_p = pairs[:n_tr], pairs[n_tr:n_tr+n_va], pairs[n_tr+n_va:]
n_lab = max(1, int(len(train_p)*CFG['labeled_ratio']))
lab_p, unl_p = train_p[:n_lab], train_p[n_lab:]
print(f"labeled={len(lab_p)} unlabeled={len(unl_p)} val={len(val_p)} test={len(test_p)}")

# ---------- CELL 3: Dataset ----------
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1); STD = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)

class ISIC(Dataset):
    def __init__(self, items, train, with_mask=True):
        self.items, self.train, self.with_mask = items, train, with_mask
        s = CFG['img']
        self.X = [Image.open(i).convert('RGB').resize((s,s), Image.BILINEAR) for i,_ in items]  # cache RAM
        self.Y = [Image.open(m).convert('L').resize((s,s), Image.NEAREST) for _,m in items]
    def __len__(self): return len(self.items)
    def __getitem__(self, k):
        x = torch.from_numpy(np.array(self.X[k])).permute(2,0,1).float()/255.
        y = torch.from_numpy((np.array(self.Y[k])>127).astype(np.float32))[None]
        if self.train:                      # augment co dinh: flip + xoay 90 (nhu paper: rotation/flip)
            if random.random()<.5: x,y = x.flip(-1), y.flip(-1)
            if random.random()<.5: x,y = x.flip(-2), y.flip(-2)
            r = random.randint(0,3); x,y = torch.rot90(x,r,(1,2)), torch.rot90(y,r,(1,2))
        x = (x-MEAN)/STD
        return (x, y) if self.with_mask else (x, torch.zeros_like(y))

def loader(ds, bs, shuffle, drop=True):
    return DataLoader(ds, bs, shuffle=shuffle, num_workers=2, drop_last=drop, pin_memory=True)
def infinite(dl):
    while True:
        for b in dl: yield b

ds_l = ISIC(lab_p, True); ds_u = ISIC(unl_p, True, with_mask=False)
ds_v = ISIC(val_p, False); ds_t = ISIC(test_p, False)
dl_l = infinite(loader(ds_l, CFG['bs_l'], True)); dl_u = infinite(loader(ds_u, CFG['bs_u'], True))
dl_v = loader(ds_v, 16, False, False); dl_t = loader(ds_t, 16, False, False)

# ---------- CELL 4: Model U-Net 2 decoder (ConvTranspose vs Bilinear), chung encoder ----------
def block(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1),
                                     nn.Conv2d(o,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.1))
class Up(nn.Module):
    def __init__(self, i, o, mode):
        super().__init__()
        self.mode = mode
        self.up = nn.ConvTranspose2d(i, o, 2, stride=2) if mode=='tconv' else nn.Sequential(nn.Conv2d(i,o,1))
        self.conv = block(2*o, o)
    def forward(self, x, skip):
        x = self.up(x) if self.mode=='tconv' else self.up(F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True))
        return self.conv(torch.cat([skip, x], 1))
class Decoder(nn.Module):
    def __init__(self, ch, mode, nc=1):
        super().__init__()
        self.u = nn.ModuleList([Up(ch[4],ch[3],mode), Up(ch[3],ch[2],mode), Up(ch[2],ch[1],mode), Up(ch[1],ch[0],mode)])
        self.out = nn.Conv2d(ch[0], nc, 1)
        self.drop = nn.Dropout2d(0.1)
    def forward(self, f):
        x = f[4]
        for u, s in zip(self.u, [f[3], f[2], f[1], f[0]]): x = u(x, s)
        return self.out(self.drop(x))
class DualUNet(nn.Module):
    def __init__(self, ch=(16,32,64,128,256)):
        super().__init__()
        self.e = nn.ModuleList([block(3,ch[0])] + [block(ch[i],ch[i+1]) for i in range(4)])
        self.d1, self.d2 = Decoder(ch,'tconv'), Decoder(ch,'bilinear')
    def forward(self, x):
        f = []
        for i, blk in enumerate(self.e):
            x = blk(x) if i == 0 else blk(F.max_pool2d(f[-1], 2))
            f.append(x)
        return self.d1(f), self.d2(f)       # logits 1, logits 2

# ---------- CELL 5: Loss, sharpen, mixup, EMA ----------
def dice_loss(p, t, eps=1e-5):
    i = (p*t).sum((1,2,3)); u = p.sum((1,2,3)) + t.sum((1,2,3))
    return 1 - ((2*i+eps)/(u+eps)).mean()
def sharpen(p, T):                           # Eq.10
    a, b = p**(1/T), (1-p)**(1/T); return a/(a+b+1e-8)
def rampup(it, w_max, tmax):                 # Gaussian warm-up
    t = np.clip(it/tmax, 0, 1); return w_max*float(np.exp(-5*(1-t)**2))
@torch.no_grad()
def ema_update(teacher, student, alpha, it):
    a = min(1 - 1/(it+1), alpha)
    for pt, ps in zip(teacher.parameters(), student.parameters()): pt.mul_(a).add_(ps.detach(), alpha=1-a)
    for bt, bs in zip(teacher.buffers(), student.buffers()): bt.copy_(bs)
def weak_aug(x):                             # nhieu + doi do sang nhe (khong doi hinh hoc -> pseudo-label thang hang)
    return x + 0.1*torch.randn_like(x).clamp(-0.2,0.2) + 0.1*(torch.rand(x.size(0),1,1,1,device=x.device)-.5)
def mixup(xu, xl_shuf):                      # Eq.3-5, lambda' = max(lam, 1-lam)
    lam = np.random.beta(CFG['mix_alpha'], CFG['mix_alpha']); lam = max(lam, 1-lam)
    idx = torch.arange(xu.size(0), device=xu.device) % xl_shuf.size(0)
    return lam*xu + (1-lam)*xl_shuf[idx]

# ---------- CELL 6: Eval ----------
@torch.no_grad()
def evaluate(model, dl):
    model.eval(); dices, ious = [], []
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        l1, l2 = model(x); p = (torch.sigmoid(l1)+torch.sigmoid(l2))/2
        pr = (p>0.5).float()
        i = (pr*y).sum((1,2,3)); u = pr.sum((1,2,3))+y.sum((1,2,3))
        dices.append(((2*i+1e-5)/(u+1e-5)).cpu()); ious.append(((i+1e-5)/(u-i+1e-5)).cpu())
    return torch.cat(dices).mean().item()*100, torch.cat(ious).mean().item()*100

# ---------- CELL 7: Train DCPA ----------
student = DualUNet().to(dev); teacher = DualUNet().to(dev)
teacher.load_state_dict(student.state_dict())
for p in teacher.parameters(): p.requires_grad_(False)
opt = torch.optim.SGD(student.parameters(), lr=CFG['lr'], momentum=CFG['momentum'], weight_decay=CFG['wd'], nesterov=True)
K, T, H = CFG['K'], CFG['T'], CFG['H']
best, SAVE = 0, f"{ROOT}/dcpa_best.pth"

for it in range(1, CFG['iters']+1):
    student.train(); teacher.train()
    xl, yl = [t.to(dev) for t in next(dl_l)]
    xu, _  = next(dl_u); xu = xu.to(dev)

    # --- 1) Pseudo-label (teacher, trung binh K ban tang cuong yeu cua anh unlabeled) - Eq.1,2
    xl_hat = weak_aug(xl)
    xu_hats = [weak_aug(xu) for _ in range(K)]
    with torch.no_grad():
        ps = []
        for xk in xu_hats:
            a, b = teacher(xk); ps.append((torch.sigmoid(a)+torch.sigmoid(b))/2)
        P = (torch.stack(ps).mean(0) >= H).float()                    # Pb

    # --- 2) Mixup: unlabeled_k + labeled(da shuffle), nhan = pseudo-label P - Eq.6-8
    xl_shuf = xl_hat[torch.randperm(xl_hat.size(0), device=dev)]
    mixed = [mixup(xk, xl_shuf) for xk in xu_hats]

    # --- 3) Student
    a, b = student(xl_hat); pl1, pl2 = torch.sigmoid(a), torch.sigmoid(b); pl = (pl1+pl2)/2
    L_sup = dice_loss(pl, yl) + F.binary_cross_entropy(pl.clamp(1e-6,1-1e-6), yl)

    L_unsup, L_con = 0, 0
    for xm in mixed:
        a, b = student(xm); p1, p2 = torch.sigmoid(a), torch.sigmoid(b); p = (p1+p2)/2
        L_unsup = L_unsup + dice_loss(p, P)/K
        s1, s2 = sharpen(p1.detach(), T), sharpen(p2.detach(), T)     # soft pseudo-label Pred*
        L_con = L_con + (F.mse_loss(p1, s2) + F.mse_loss(p2, s1))/K   # cheo giua 2 decoder (Eq.12)
    lam = rampup(it, CFG['w_max'], CFG['iters'])
    loss = L_sup + L_unsup + lam*L_con

    opt.zero_grad(); loss.backward(); opt.step()
    for g in opt.param_groups: g['lr'] = CFG['lr']*(1 - it/CFG['iters'])**0.9   # poly LR
    ema_update(teacher, student, CFG['ema'], it)

    if it % CFG['eval_every'] == 0:
        d, j = evaluate(teacher, dl_v)
        print(f"it {it:6d} loss {loss.item():.3f} sup {L_sup.item():.3f} unsup {float(L_unsup):.3f} "
              f"con {float(L_con):.4f} | val(teacher) Dice {d:.2f} IoU {j:.2f}")
        if d > best: best = d; torch.save(teacher.state_dict(), SAVE)

# ---------- CELL 8: Test ----------
teacher.load_state_dict(torch.load(SAVE))
d, j = evaluate(teacher, dl_t)
print(f"TEST  Dice {d:.2f}  IoU {j:.2f}  (labeled={CFG['labeled_ratio']*100:.0f}%)")
