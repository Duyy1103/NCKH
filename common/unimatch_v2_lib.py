"""
Thư viện UniMatch V2 (DINOv2-Small + DPT Decoder + Complementary Channel-Wise Dropout)
cho phân đoạn tổn thương da bán giám sát trên ISIC 2018 & PH2.

Tái sử dụng hoàn toàn dữ liệu, tập chia (split_seed1337.json) và bộ đánh giá 6 chỉ số
từ common/dcpa_lib.py để so sánh công bằng 100% với DCPA-Ours.

Tham khảo: Lihe Yang et al., "UniMatch V2: Pushing the Limit of Semi-Supervised Semantic
Segmentation", arXiv:2410.10777 (2024).
"""
import os, json, time, math, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
import common.dcpa_lib as L

DEV = L.DEV

# =============================================================================
# 1. CẤU HÌNH MẶC ĐỊNH (THEO MỤC 4.2 BÀI BÁO UNIMATCH V2)
# =============================================================================
DEFAULT_UMV2_CFG = dict(
    # --- dữ liệu (chia hết cho patch_size=14 của DINOv2: 252 = 18*14, 308 = 22*14) ---
    img=252, labeled_ratio=0.10, seed=1337,
    # --- mô hình ---
    backbone='dinov2_vits14',   # 'dinov2_vits14' (24.8M) | 'dinov2_vitb14' (97.5M)
    pretrained=True,
    mode='unimatch_v2',         # 'supervised' | 'unimatch_v2'
    dpt_features=128,
    comp_drop=True,             # Complementary Channel-Wise Dropout (p=0.5)
    # --- huấn luyện (Exact Mục 4.2: AdamW, wd=0.01, enc_lr=5e-6, dec_lr=2e-4 = 40x) ---
    iters=8000, bs_l=8, bs_u=8,
    enc_lr=5e-6, dec_lr=2e-4, wd=0.01,
    ema=0.996,
    tau=0.90,                   # ngưỡng tin cậy nhãn giả (chỉ dùng khi use_soft_unc=False)
    use_soft_unc=False,         # 11b: thay ngưỡng cứng tau bằng lọc mềm w = exp(-beta * u) từ Complementary Dropout
    beta=6.0,                   # hệ số lọc bất định mềm (u = 0.5*|p_c1-p_c2| + 0.5*Entropy/ln2)
    lab_cutmix=False,           # 11b: CutMix đồng bộ ảnh có nhãn (w=1.0) vào ảnh chưa nhãn (w=w_U) như M1
    cutmix_prob=0.5,
    unsup_w=1.0,
    rampup_iters=1000,
    eval_every=500, save_every=500, amp=True, save_ckpt=True, num_workers=2,
)

def make_cfg(mode='unimatch_v2', **kw):
    cfg = dict(DEFAULT_UMV2_CFG)
    cfg['mode'] = mode
    cfg.update(kw)
    assert cfg['img'] % 14 == 0, f"img={cfg['img']} phải chia hết cho 14 (patch size DINOv2)"
    return cfg


# =============================================================================
# 2. MÔ HÌNH: DINOv2 + DPT DECODER + COMPLEMENTARY CHANNEL-WISE DROPOUT
# =============================================================================
class _RCU(nn.Module):
    """ResidualConvUnit của DPT."""
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=True)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=True)
    def forward(self, x):
        out = F.relu(x)
        out = F.relu(self.c1(out))
        out = self.c2(out)
        return out + x

class _FuseBlock(nn.Module):
    """FeatureFusionBlock (bottom-up multi-scale fusion) của DPT."""
    def __init__(self, ch):
        super().__init__()
        self.r1 = _RCU(ch)
        self.r2 = _RCU(ch)
        self.proj = nn.Conv2d(ch, ch, 1, bias=True)
    def forward(self, x, skip=None):
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = x + self.r1(skip)
        x = self.r2(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        return self.proj(x)

class DPTHead(nn.Module):
    """DPT Decoder gọn nhẹ nhận 4 tầng trung gian ViT (B, C_enc, h, w) -> logits (B, 1, H, W)."""
    def __init__(self, in_ch=384, features=128, out_chs=(48, 96, 192, 384), drop=0.1):
        super().__init__()
        self.projects = nn.ModuleList([nn.Conv2d(in_ch, c, 1) for c in out_chs])
        self.resize = nn.ModuleList([
            nn.ConvTranspose2d(out_chs[0], out_chs[0], 4, stride=4),
            nn.ConvTranspose2d(out_chs[1], out_chs[1], 2, stride=2),
            nn.Identity(),
            nn.Conv2d(out_chs[3], out_chs[3], 3, stride=2, padding=1),
        ])
        self.scratch = nn.ModuleList([nn.Conv2d(c, features, 3, padding=1, bias=False) for c in out_chs])
        self.fuse4 = _FuseBlock(features)
        self.fuse3 = _FuseBlock(features)
        self.fuse2 = _FuseBlock(features)
        self.fuse1 = _FuseBlock(features)
        self.head = nn.Sequential(
            nn.Conv2d(features, features // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(features // 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(drop),
            nn.Conv2d(features // 2, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, feats, out_size):
        p = [sc(rz(pr(f))) for f, pr, rz, sc in zip(feats, self.projects, self.resize, self.scratch)]
        x = self.fuse4(p[3])
        x = self.fuse3(x, p[2])
        x = self.fuse2(x, p[1])
        x = self.fuse1(x, p[0])
        x = F.interpolate(x, size=out_size, mode='bilinear', align_corners=False)
        return self.head(x)


class _DummyViT(nn.Module):
    """Encoder giả lập 4 tầng (B, 384, H/14, W/14) chỉ dùng cho smoke-test CPU không tải mạng."""
    def __init__(self, embed_dim=384):
        super().__init__()
        self.embed_dim = embed_dim
        self.stem = nn.Conv2d(3, embed_dim, kernel_size=14, stride=14)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(embed_dim, embed_dim, 3, padding=1), nn.GELU()) for _ in range(4)])
    def get_intermediate_layers(self, x, n=(2, 5, 8, 11), reshape=True):
        h = self.stem(x); out = []
        for blk in self.blocks:
            h = h + blk(h); out.append(h)
        return out


class DINOv2DPT(nn.Module):
    """
    UniMatch V2 segmentation model: DINOv2 Encoder + DPT Decoder.
    Trả cặp (logits, logits) ở forward() để tương thích 100% với hàm đánh giá của dcpa_lib.
    """
    LAYERS = {'dinov2_vits14': [2, 5, 8, 11], 'dinov2_vitb14': [2, 5, 8, 11]}
    DIMS   = {'dinov2_vits14': 384,           'dinov2_vitb14': 768}

    def __init__(self, backbone='dinov2_vits14', pretrained=True, dpt_features=128):
        super().__init__()
        self.backbone_name = backbone
        self.layer_ids = self.LAYERS.get(backbone, [2, 5, 8, 11])
        embed_dim = self.DIMS.get(backbone, 384)
        if pretrained:
            self.encoder = torch.hub.load('facebookresearch/dinov2', backbone, verbose=False)
        else:
            # Nếu không tải weights (chỉ khi load checkpoint hoặc smoke-test):
            # Khi load checkpoint thật trên Colab/Kaggle sẽ vẫn dùng kiến trúc thật nếu hub có cache;
            # nếu không dùng pretrained=False cho smoke-test thì dùng _DummyViT khi backbone=='dummy'.
            if backbone == 'dummy':
                self.encoder = _DummyViT(embed_dim=embed_dim)
            else:
                self.encoder = torch.hub.load('facebookresearch/dinov2', backbone, pretrained=False, verbose=False)
        out_chs = (48, 96, 192, 384) if embed_dim == 384 else (96, 192, 384, 768)
        self.decoder = DPTHead(in_ch=embed_dim, features=dpt_features, out_chs=out_chs)

    def encoder_params(self):
        return list(self.encoder.parameters())

    def decoder_params(self):
        return list(self.decoder.parameters())

    def extract_feats(self, x):
        return list(self.encoder.get_intermediate_layers(x, n=self.layer_ids, reshape=True))

    def forward(self, x):
        feats = self.extract_feats(x)
        logits = self.decoder(feats, out_size=x.shape[-2:])
        return logits, logits

    def forward_comp_dual(self, x_s1, x_s2, comp_drop=True):
        """
        UniMatch V2 Algorithm 1:
        Chạy 2 nhánh ảnh mạnh (x_s1, x_s2) qua chung DINOv2, áp Complementary Channel-Wise
        Dropout (M và 1-M, nhân 2) rồi đưa qua DPT Decoder.
        """
        B = x_s1.size(0)
        x_cat = torch.cat([x_s1, x_s2], dim=0)
        feats = self.extract_feats(x_cat)
        if comp_drop:
            dropped = []
            for f in feats:
                C = f.size(1)
                m1 = (torch.rand(B, C, 1, 1, device=f.device) < 0.5).to(f.dtype)
                m2 = 1.0 - m1
                mask = torch.cat([m1, m2], dim=0) * 2.0
                dropped.append(f * mask)
            feats = dropped
        logits = self.decoder(feats, out_size=x_s1.shape[-2:])
        return logits[:B], logits[B:]


def build_model(cfg):
    return DINOv2DPT(
        backbone=cfg['backbone'],
        pretrained=cfg['pretrained'],
        dpt_features=cfg.get('dpt_features', 128),
    )


def load_model_from_ckpt(path):
    obj = torch.load(path, map_location=DEV, weights_only=False)
    cfg = dict(obj['cfg'], pretrained=False)
    m = build_model(cfg).to(DEV)
    m.load_state_dict(obj['state'])
    return m.eval(), cfg


# =============================================================================
# 3. AUGMENTATION MẠNH + CUTMIX UNLABELED-TO-UNLABELED (UNIMATCH V2)
# =============================================================================
def strong_aug_umv2(x):
    """Strong Aug theo UniMatch V2: ColorJitter (gồm nhẹ Hue) + Grayscale (p=0.2) + Blur (p=0.5) + Noise."""
    x = L.strong_aug(x)
    B, dev = x.size(0), x.device
    # Random Grayscale (p = 0.2) trong không gian chuẩn hoá gần đúng
    if random.random() < 0.2:
        mean, std = L.MEAN.to(dev)[None], L.STD.to(dev)[None]
        rgb = (x * std + mean).clamp(0, 1)
        gray = (0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]).expand_as(rgb)
        sel = (torch.rand(B, 1, 1, 1, device=dev) < 0.5).float()
        rgb = rgb * (1 - sel) + gray * sel
        x = (rgb - mean) / std
    return x


def cutmix_unlabeled_pair(x_s, y_w, conf_w, prob=0.5):
    """CutMix giữa các ảnh chưa nhãn trong cùng batch (giống UniMatch V1/V2)."""
    B, _, H, W = x_s.shape
    perm = torch.randperm(B, device=x_s.device)
    m = L.cutmix_mask(B, H, W, prob, x_s.device)
    xm = x_s * (1 - m) + x_s[perm] * m
    ym = y_w * (1 - m) + y_w[perm] * m
    cm = conf_w * (1 - m) + conf_w[perm] * m
    return xm, ym, cm


# =============================================================================
# 4. HUẤN LUYỆN UNIMATCH V2 (AMP + AUTO-RESUME + EMA TEACHER)
# =============================================================================
def _make_opt(model, cfg):
    groups = [
        dict(params=model.encoder_params(), lr=cfg['enc_lr'], base_lr=cfg['enc_lr']),
        dict(params=model.decoder_params(), lr=cfg['dec_lr'], base_lr=cfg['dec_lr']),
    ]
    return torch.optim.AdamW(groups, weight_decay=cfg['wd'])


def _set_lr(opt, cfg, it):
    f = (1.0 - (it - 1) / max(cfg['iters'], 1)) ** 0.9
    for g in opt.param_groups:
        g['lr'] = g['base_lr'] * f


def train_unimatch_v2(cfg, data, run_dir, resume=True, verbose=True):
    os.makedirs(run_dir, exist_ok=True)
    LAST, BEST, LOG = f"{run_dir}/last.pth", f"{run_dir}/best.pth", f"{run_dir}/log.csv"
    L.seed_all(cfg['seed'])
    amp = cfg['amp'] and DEV == 'cuda'
    sup_only = (cfg['mode'] == 'supervised')

    kw = dict(num_workers=cfg['num_workers'], drop_last=True, pin_memory=(DEV == 'cuda'),
              persistent_workers=cfg['num_workers'] > 0)
    dl_l = L._infinite(DataLoader(data['ds_l'], cfg['bs_l'], shuffle=True, **kw))
    dl_u = None if sup_only else L._infinite(DataLoader(data['ds_u'], cfg['bs_u'], shuffle=True, **kw))

    student = build_model(cfg).to(DEV)
    teacher = build_model(dict(cfg, pretrained=False)).to(DEV) if not sup_only else None
    if teacher is not None:
        teacher.load_state_dict(student.state_dict())
        for p in teacher.parameters(): p.requires_grad_(False)
        teacher.eval()

    opt = _make_opt(student, cfg)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    start, best = 1, 0.0

    if resume and os.path.exists(LAST):
        ck = torch.load(LAST, map_location=DEV, weights_only=False)
        student.load_state_dict(ck['student']); opt.load_state_dict(ck['opt'])
        if teacher is not None and 'teacher' in ck: teacher.load_state_dict(ck['teacher'])
        if 'scaler' in ck: scaler.load_state_dict(ck['scaler'])
        start, best = ck['it'] + 1, ck['best']
        random.setstate(ck['rng']['py']); np.random.set_state(ck['rng']['np'])
        torch.set_rng_state(ck['rng']['torch'].cpu())
        if DEV == 'cuda' and len(ck['rng']['cuda']):
            torch.cuda.set_rng_state_all([s.cpu() for s in ck['rng']['cuda']])
        if start > cfg['iters']:
            print(f"[{os.path.basename(run_dir)}] đã hoàn thành trước đó (best val Dice {best:.2f})")
            return dict(best=best, it=ck['it'])
        print(f"Tiếp tục từ iteration {ck['it']} (best val Dice = {best:.2f})")
    elif not os.path.exists(LOG) or not resume:
        with open(LOG, 'w') as f:
            f.write('iter,loss,sup,unsup,mask_ratio,val_dice,val_iou,time\n')
    with open(f"{run_dir}/cfg.json", 'w') as f:
        json.dump(cfg, f, indent=1)

    t0 = time.time()
    ac = lambda: torch.autocast('cuda', dtype=torch.float16, enabled=amp)
    sig = lambda t: torch.sigmoid(t.float())
    tau = float(cfg['tau'])
    mask_ratio = float('nan')
    L_unsup_val = 0.0

    for it in range(start, cfg['iters'] + 1):
        student.train()
        if teacher is not None: teacher.eval()
        xl, yl = [t.to(DEV, non_blocking=True) for t in next(dl_l)]
        _set_lr(opt, cfg, it)

        if sup_only:
            with ac():
                out_l, _ = student(xl)
            pl = sig(out_l)
            L_sup = L.dice_loss(pl, yl) + L.wbce(pl, yl)
            loss = L_sup
            L_unsup_val = 0.0
        else:
            xu = next(dl_u)[0].to(DEV, non_blocking=True)
            # 1) EMA Teacher dự đoán trên view yếu xu -> nhãn giả + trọng số tin cậy
            if cfg.get('use_soft_unc', False):
                with torch.no_grad(), ac():
                    ow1, ow2 = teacher.forward_comp_dual(xu, xu, comp_drop=True)
                pw1, pw2 = sig(ow1), sig(ow2)
                pw = 0.5 * (pw1 + pw2)
                yw = (pw >= 0.5).float()
                u_comp = (pw1 - pw2).abs()
                u_ent = L.binary_entropy(pw) / math.log(2.0)
                u_map = 0.5 * u_comp + 0.5 * u_ent
                wU = torch.exp(-float(cfg.get('beta', 6.0)) * u_map)
            else:
                with torch.no_grad(), ac():
                    out_w, _ = teacher(xu)
                pw = sig(out_w)
                yw = (pw >= 0.5).float()
                conf_w = torch.maximum(pw, 1.0 - pw)
                wU = (conf_w >= tau).float()

            # 2) Hai luồng ảnh mạnh + CutMix đồng bộ
            if cfg.get('lab_cutmix', False):
                B_u, _, H_u, W_u = xu.shape
                perm1 = torch.randperm(xl.size(0), device=DEV)
                perm2 = torch.randperm(xl.size(0), device=DEV)
                idx = torch.arange(B_u, device=DEV) % xl.size(0)
                cm1 = L.cutmix_mask(B_u, H_u, W_u, cfg['cutmix_prob'], DEV)
                cm2 = L.cutmix_mask(B_u, H_u, W_u, cfg['cutmix_prob'], DEV)
                xs1 = strong_aug_umv2(xu) * (1 - cm1) + xl[perm1][idx] * cm1
                y1  = yw * (1 - cm1) + yl[perm1][idx] * cm1
                m1  = wU * (1 - cm1) + cm1
                xs2 = strong_aug_umv2(xu) * (1 - cm2) + xl[perm2][idx] * cm2
                y2  = yw * (1 - cm2) + yl[perm2][idx] * cm2
                m2  = wU * (1 - cm2) + cm2
            else:
                xs1, y1, m1 = cutmix_unlabeled_pair(strong_aug_umv2(xu), yw, wU, cfg['cutmix_prob'])
                xs2, y2, m2 = cutmix_unlabeled_pair(strong_aug_umv2(xu), yw, wU, cfg['cutmix_prob'])
            mask_ratio = float(wU.mean().item())

            # 3) Student: supervised + dual-stream Complementary Dropout
            with ac():
                out_l, _ = student(xl)
                out_s1, out_s2 = student.forward_comp_dual(xs1, xs2, comp_drop=cfg['comp_drop'])
            pl = sig(out_l)
            ps1, ps2 = sig(out_s1), sig(out_s2)

            L_sup = L.dice_loss(pl, yl) + L.wbce(pl, yl)
            lu1 = 0.5 * L.wbce(ps1, y1, m1) + 0.5 * L.dice_loss(ps1, y1, m1)
            lu2 = 0.5 * L.wbce(ps2, y2, m2) + 0.5 * L.dice_loss(ps2, y2, m2)
            L_unsup = 0.5 * (lu1 + lu2)
            L_unsup_val = float(L_unsup.detach())

            w_u = float(cfg['unsup_w']) * min(1.0, it / max(cfg['rampup_iters'], 1))
            loss = L_sup + w_u * L_unsup

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        scaler.step(opt)
        scaler.update()

        if teacher is not None:
            L.ema_update(teacher, student, cfg['ema'], it)

        if it % cfg['eval_every'] == 0 or it == cfg['iters']:
            ev = teacher if teacher is not None else student
            d, j = L.evaluate(ev, data['ds_v'], amp, bs=8)
            if d > best:
                best = d
                L._save(BEST, dict(cfg=cfg, state=ev.state_dict(), it=it, val_dice=d))
            el = time.time() - t0
            if verbose:
                print(f"it {it:5d} loss {loss.item():.3f} sup {L_sup.item():.3f} unsup {L_unsup_val:.3f} "
                      f"mask% {mask_ratio*100 if not math.isnan(mask_ratio) else 0:4.1f}% | "
                      f"val Dice {d:.2f} IoU {j:.2f} | best {best:.2f} | {el/60:.1f} phút")
            with open(LOG, 'a') as f:
                f.write(f"{it},{loss.item():.4f},{L_sup.item():.4f},{L_unsup_val:.4f},"
                        f"{mask_ratio:.4f},{d:.2f},{j:.2f},{el:.0f}\n")

        if cfg['save_ckpt'] and (it % cfg['save_every'] == 0 or it == cfg['iters']):
            st = dict(it=it, best=best, cfg=cfg, student=student.state_dict(), opt=opt.state_dict(),
                      scaler=scaler.state_dict(),
                      rng=dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                               cuda=torch.cuda.get_rng_state_all() if DEV == 'cuda' else []))
            if teacher is not None: st['teacher'] = teacher.state_dict()
            L._save(LAST, st)

    return dict(best=best, it=cfg['iters'])
