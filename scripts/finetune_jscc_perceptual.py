"""Give our own JSCC the perceptual objective the baselines got.

The perception-trained DeepJSCC baseline reached LPIPS 0.2448 by putting an
LPIPS term on the whole autoencoder. In our pipeline the LPIPS term exists only
in Stage 3, where the JSCC is frozen, so the encoder has never received a
perceptual gradient. This script closes that asymmetry: the JSCC alone is
fine-tuned with

    L = MSE(z0, z_hat) + w * LPIPS(D(z_hat), x)

where D is the frozen adapted VAE decoder, so the gradient passes through the
latent and changes what the encoder chooses to keep. The DiT and the decoder
stay frozen, which keeps this a single-factor change.

The saved checkpoint keeps the trainer's format (jscc + diffusion_model) so
Stages 2 and 3 can be re-run on top of it unchanged.

Usage:
    python scripts/finetune_jscc_perceptual.py --steps 5000 --w-lpips 1.0
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
from eval_vae import VAEEvaluator                       # noqa: E402

CKPT = os.path.join(ROOT, 'checkpoints_j03_anchor_det/model_vae_050000.pt')
CFG = os.path.join(ROOT, 'configs/vae_j03_anchor.yaml')
JOINT = os.path.join(ROOT, 'checkpoints_vae_joint_ft_det/joint_ft_det.pt')
TRAIN = os.path.join(DATA, 'splits/celeba_hq_256/train')
OUT = os.path.join(ROOT, 'checkpoints_jscc_perc')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--w-lpips', type=float, default=1.0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    ev = VAEEvaluator(CKPT, yaml.safe_load(open(CFG, encoding='utf-8')),
                      device=args.device, joint_ckpt=JOINT)
    vae = ev.vae
    for p in vae.vae.parameters():
        p.requires_grad = False
    for p in ev.model.parameters():
        p.requires_grad = False
    for p in ev.jscc.parameters():
        p.requires_grad = True
    n = sum(p.numel() for p in ev.jscc.parameters() if p.requires_grad)
    print('trainable: JSCC %.2f M (DiT and VAE frozen)' % (n / 1e6))

    import lpips as _lpips
    lp = _lpips.LPIPS(net='alex').to(args.device).eval()
    for p in lp.parameters():
        p.requires_grad = False

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=TRAIN, transform=t)
    dl = DataLoader(torch.utils.data.Subset(ds, range(3000)), batch_size=args.batch,
                    shuffle=True, num_workers=2, drop_last=True)

    opt = torch.optim.AdamW(ev.jscc.parameters(), lr=args.lr, betas=(0.9, 0.99))
    ev.jscc.train()
    it = iter(dl)
    for step in range(1, args.steps + 1):
        try:
            x, _ = next(it)
        except StopIteration:
            it = iter(dl); x, _ = next(it)
        x = x.to(args.device)
        snr = torch.empty(x.shape[0], device=args.device).uniform_(-5, 25)
        with torch.no_grad():
            z0 = vae.encode(x)
        zh = ev.jscc(z0, snr)
        lat = F.mse_loss(z0, zh)
        y = vae.decode_with_grad(zh).clamp(-1, 1)
        perc = lp(y, x).mean()
        loss = lat + args.w_lpips * perc
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(ev.jscc.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            print('  step %5d  lat_mse=%.4f  lpips=%.4f' %
                  (step, float(lat), float(perc)), flush=True)

    os.makedirs(OUT, exist_ok=True)
    torch.save({'step': args.steps, 'w_lpips': args.w_lpips,
                'jscc': ev.jscc.state_dict(),
                'diffusion_model': ev.model.state_dict()},
               os.path.join(OUT, 'model_jscc_perc.pt'))
    print('saved ->', os.path.join(OUT, 'model_jscc_perc.pt'))


if __name__ == '__main__':
    main()
