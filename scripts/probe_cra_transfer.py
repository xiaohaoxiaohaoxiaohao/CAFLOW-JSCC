"""Does the adapted receiver transfer to a stronger, different front end?

The paper's CRA claim is that the receiver's decoder and refiner form one
adaptation unit. The obvious objection: the front end is weak (18.28 dB), so
maybe the receiver is just rescuing it. The test is to point the same receiver
at a *stronger* front end and see whether it still helps.

DeepJSCC-CNN at 128 symbols reaches 20.32 dB, about 2 dB above our front end.
It emits pixels, not latents, so to attach our receiver we encode its
reconstruction with the frozen VAE encoder and run the delivered DiT and the
adapted decoder on the result.

Four readings per image:
    deepjscc          the front end alone
    deepjscc+vae      the front end re-decoded through the stock VAE (control
                      for the encode-decode round trip)
    deepjscc+adapter  re-decoded through the *adapted* decoder
    deepjscc+ours     refined by the DiT, then decoded by the adapted decoder

If the last column is materially better than the second, the receiver adds
perception on top of a front end it was never fitted for. If it is worse, the
receiver is tied to its own front end and the CRA claim is narrower than
stated.

Usage:
    python scripts/probe_cra_transfer.py --num 200 --snr 10
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os, argparse
import numpy as np
import torch
import yaml
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'baselines/DiffJSCC-main'))
from eval_vae import VAEEvaluator, compute_psnr, compute_lpips, snr_to_anchor_time  # noqa
from vae_wrapper import VAEWrapper                                                  # noqa

LDSC_CKPT = os.path.join(ROOT, 'checkpoints_j03_anchor_det/model_vae_050000.pt')
LDSC_CFG = os.path.join(ROOT, 'configs/vae_j03_anchor.yaml')
LDSC_JOINT = os.path.join(ROOT, 'checkpoints_vae_joint_ft_det/joint_ft_det.pt')
DJS_CKPT = os.path.join(ROOT, 'baselines/DiffJSCC-main/logs/jscc256_bw05_split/'
                              'version_0/checkpoints/step=30000.ckpt')
TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=200)
    ap.add_argument('--snr', type=float, default=10.0)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    dev = args.device

    from model.deepjscc_cnn import DeepJSCC
    m = DeepJSCC(input_nc=3, ngf=64, max_ngf_E=384, max_ngf_D=384, n_downsample=5,
                 norm='batch', init_type='normal', init_gain=0.02, C_channel=2,
                 output_nc=3, n_blocks_E=4, n_blocks_D=4,
                 SNR_low=args.snr, SNR_high=args.snr, loss_type='MSE', channel='AWGN')
    ck = torch.load(DJS_CKPT, map_location='cpu', weights_only=False)
    m.load_state_dict(ck['state_dict'])
    m.to(dev).eval()

    ev = VAEEvaluator(LDSC_CKPT, yaml.safe_load(open(LDSC_CFG, encoding='utf-8')),
                      device=dev, joint_ckpt=LDSC_JOINT)
    stock = VAEWrapper(model_id="stabilityai/sd-vae-ft-mse", device=dev)

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=TEST, transform=t)
    dl = DataLoader(torch.utils.data.Subset(ds, range(args.num)),
                    batch_size=20, shuffle=False, num_workers=2)

    ta = float(snr_to_anchor_time(args.snr, ev.anchor_sigma_c2, ev.anchor_signal_power))
    acc = {k: {'p': [], 'l': []} for k in
           ('deepjscc', 'deepjscc+vae', 'deepjscc+adapter', 'deepjscc+ours', 'deepjscc+ours_a05')}
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(dev)
            y01 = m((x + 1) / 2)[0].clamp(0, 1)
            y = y01 * 2 - 1
            zd = ev.vae.encode(y)                       # latent of the DJS output
            ti = ev._t_index(torch.full((x.shape[0],), ta, device=dev),
                             x.shape[0], dev)
            v = ev.model(zd, ti, snr_db=args.snr, z_cond=zd)
            outs = {
                'deepjscc': y,
                'deepjscc+vae': stock.decode(zd),
                'deepjscc+adapter': ev.vae.decode(zd),
                'deepjscc+ours': ev.vae.decode(zd + (1.0 - ta) * v),
                'deepjscc+ours_a05': ev.vae.decode(zd + 0.5 * (1.0 - ta) * v),
            }
            for k, o in outs.items():
                acc[k]['p'].append(compute_psnr(x, o.clamp(-1, 1)))
                acc[k]['l'].append(compute_lpips(x, o.clamp(-1, 1)))

    print('\nSNR %.0f dB, N=%d, 128 real symbols' % (args.snr, args.num))
    print('%-18s %8s %8s' % ('variant', 'PSNR', 'LPIPS'))
    for k in ('deepjscc', 'deepjscc+vae', 'deepjscc+adapter', 'deepjscc+ours', 'deepjscc+ours_a05'):
        print('%-18s %8.3f %8.4f' % (k, np.mean(acc[k]['p']), np.mean(acc[k]['l'])))
    print('\nreference: our own front end + full receiver is 18.28 dB / 0.244 LPIPS')


if __name__ == '__main__':
    main()
