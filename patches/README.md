# Adaptations to the baseline repositories

The baselines are **not** redistributed here. Clone the official repositories
into `baselines/` (see the root README) and apply the changes below. Our
evaluation scripts import their modules directly, so the folder names matter:

```
baselines/DiffJSCC-main/      https://github.com/mingyuyng/DiffJSCC
baselines/SwinJSCC-main/      https://github.com/semcomm/SwinJSCC
baselines/cddm/CDDM/          https://github.com/wutong21/CDDM
```

---

## 1. DeepJSCC / DiffJSCC

**What we added:** YAML configs only — no code change. They live in
`diffjscc_configs/` and mirror the released `train_jscc_celeba256_*` recipe with
three edits: the leak-free split lists, `devices: [0]`, and a fresh
`default_root_dir`. Copy them into the clone, preserving the sub-folders:

```
configs/train_jscc_{celeba,afhq}256_*.yaml
configs/model/deepjscc_cnn_{celeba,afhq}256_*.yaml
configs/dataset/JSCC_{CelebA256_split,AFHQ256}_{train,val}.yaml
```

**Train one rate** (`C_channel = K/64`, 30,001 steps):

```bash
cd baselines/DiffJSCC-main
python train.py --config configs/train_jscc_celeba256_k256.yaml --name k256
# keep logs/<name>/version_*/checkpoints/step=30000.ckpt
```

Our evaluator uses their `model/deepjscc_cnn.py` (front end) and
`model/cldm.py` + `inference_cldm.py` (released latent-diffusion post-processor,
50 steps). No edits to either file.

---

## 2. SwinJSCC

**What we added:** nothing — training and inference use the released `main.py`
and `net/`. Rate is a forward-time argument (`--C`), so checkpoints are
rate-agnostic; we tag each history directory with a `.C` file recording which
`C` produced it.

```bash
cd baselines/SwinJSCC-main
python main.py --training --trainset DIV2K --testset celeba_split \
    --model 'SwinJSCC_w/_SAandRA' --model_size tiny5 --C 2 \
    --multiple-snr=-5,0,5,10 --epochs 80 --lr 2e-5
# AFHQ: --testset afhq_split --multiple-snr=10
# w/o SA&RA: --model 'SwinJSCC_w/o_SAandRA'
```

Evaluation does not call their `main.py`; `src/swin_jscc.py` rebuilds the same
network and loads the `.model` file, with an extra `snr_rx` argument so the
decoder can be conditioned on a perturbed SNR (Table VII). Passing `snr_rx=None`
reproduces the released behaviour.

---

## 3. CDDM

Three small patches; the rest of the pipeline is driven by
`scripts/train_cddm_128sym.py` (which fixes `C=2`, `UNET_CH=32`, the 1000-step
noise schedule, and the four stages: `jscc`, `cddm`, `redec`, `eval`).

**(a) Eval loop dumps reconstructions and metrics** —
`Diffusion/Train.py`, inside `eval_JSCC_with_CDDM`:

```python
_m = compute_all_metrics(x_0 * 2 - 1, x_0_hat.clamp(0., 1.) * 2 - 1, 'cuda:0')
if i < 4 and not os.environ.get('SKIP_VIS'):
    save_image(x_0_hat.clamp(0., 1.), '.../visual_recon/cddm_%d.png' % i)
_FID_NUM = int(os.environ.get('FID_NUM', '0'))
_FID_OUT = os.environ.get('FID_OUT', '')
if _FID_NUM > 0 and _FID_OUT:
    for _j in range(x_0_hat.size(0)):
        _idx = i * x_0_hat.size(0) + _j
        if _idx < _FID_NUM:
            save_image(x_0_hat[_j].clamp(0., 1.), os.path.join(_FID_OUT, '%05d.png' % _idx))
```

The upstream loop only logs to MongoDB; we disable that and print the row.

**(b) Warm start for the JSCC stage** — `train.py`:

```python
for _m, _p in ((encoder, getattr(config, 'init_encoder', None)),
               (decoder, getattr(config, 'init_decoder', None))):
    if _p:
        _m.load_state_dict(torch.load(_p))

for e in range(getattr(config, 'start_epoch', 0), config.epoch):
    ...
    with open(config.encoder_path + '.epoch', 'w') as f:
        f.write(str(e + 1))
```

Upstream has no resume path; the warm start was needed because the AFHQ runs
were interrupted.

**(c) Per-SNR evaluation** — `scripts/train_cddm_128sym.py --snr` sets the
channel SNR and the receiver's SNR conditioning to the same value, and
`--eval-out` sends the reconstructions to a per-SNR directory so the 10 dB dump
is not overwritten. Score each directory with `scripts/eval_cddm_six.py` and
`scripts/eval_cddm_dreamsim.py`.

**CDDM in our tables:** retrained from their code at 128 real symbols on the
same leak-free splits, `UNET_CH=32` (the upstream 16*C scaling would otherwise
give the high-rate models a wider network). `decoder_re.pt` is the decoder
re-fitted through the sampler.
