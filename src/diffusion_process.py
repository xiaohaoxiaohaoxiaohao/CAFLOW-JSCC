"""
Gaussian Diffusion processes for LDSC.

Streamlined DDPM/DDIM implementation adapted for CLIP semantic
token conditioning. The model receives semantic tokens as an
explicit argument rather than through a general kwargs dict,
matching the FiLMUNetModel interface.

Key improvements over v1:
  - SNR-aligned training: maps channel SNR to diffusion timestep via
    alpha(SNR) = SNR_lin / (1 + SNR_lin), following SNR-LDM's approach.
    The model only needs to denoise from the SNR-matched noise level,
    not from pure noise.
  - SNR-aware DDIM: starts denoising from τ = f(SNR) instead of T,
    reducing inference cost and improving quality at high SNR.
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import enum
import math
import numpy as np
import torch as th
import torch.nn.functional as F


class ModelMeanType(enum.Enum):
    EPSILON = enum.auto()
    START_X = enum.auto()
    PREVIOUS_X = enum.auto()


class ModelVarType(enum.Enum):
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED = enum.auto()


class LossType(enum.Enum):
    MSE = enum.auto()
    RESCALED_MSE = enum.auto()
    KL = enum.auto()
    RESCALED_KL = enum.auto()


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    if schedule_name == "linear":
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif schedule_name == "cosine":
        return _betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def _betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / max(alpha_bar(t1), 1e-12), max_beta))
    return np.array(betas)


class GaussianDiffusion:
    """DDPM with optional DDIM sampling, conditioned on CLIP semantic tokens.

    Usage:
        diffusion = GaussianDiffusion(num_timesteps=1000, ...)
        # Training
        loss = diffusion.training_losses(model, x_0, sem_tokens)
        # Sampling
        samples = diffusion.p_sample_loop(model, shape, sem_tokens)
    """

    def __init__(self, *, num_timesteps=1000, beta_schedule="linear",
                 model_mean_type=ModelMeanType.EPSILON,
                 model_var_type=ModelVarType.FIXED_SMALL,
                 loss_type=LossType.MSE, rescale_timesteps=False):
        self.num_timesteps = num_timesteps
        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.loss_type = loss_type
        self.rescale_timesteps = rescale_timesteps

        betas = get_named_beta_schedule(beta_schedule, num_timesteps)
        self.betas = th.from_numpy(betas).float()

        alphas = 1.0 - self.betas
        self.alphas_cumprod = alphas.cumprod(dim=0)
        self.alphas_cumprod_prev = th.cat(
            [th.tensor([1.0]), self.alphas_cumprod[:-1]]
        )

        # q(x_t | x_0)
        self.sqrt_alphas_cumprod = th.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = th.sqrt(1.0 - self.alphas_cumprod)

        # q(x_{t-1} | x_t, x_0)
        self.sqrt_recip_alphas_cumprod = th.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = th.sqrt(1.0 / self.alphas_cumprod - 1)

        # Posterior variance
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = th.log(
            th.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )

        self.posterior_mean_coef1 = (
            self.betas * th.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * th.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        )

    # ============================================================
    #  Training
    # ============================================================

    def training_losses(self, model, x_0, sem_tokens, noise=None, snr_db=None):
        """Compute training loss for a batch.

        Args:
            model:      FiLMUNetModel
            x_0:        [B, 3, H, W] clean images in [-1, 1]
            sem_tokens: [B, 512] CLIP semantic tokens (noisy, from JSCC decoder)
            noise:      optional pre-sampled noise
            snr_db:     scalar or [B] channel SNR in dB (for SNR-conditioned model)

        Returns:
            dict with keys 'loss', 'mse', etc.
        """
        B = x_0.shape[0]
        t = th.randint(0, self.num_timesteps, (B,), device=x_0.device)

        if noise is None:
            noise = th.randn_like(x_0)

        x_t = self._q_sample(x_0, t, noise)
        model_output = model(x_t, t, sem_tokens=sem_tokens, snr_db=snr_db)

        target = self._get_target(x_0, noise, t, model_output)

        losses = {}
        if self.loss_type in (LossType.MSE, LossType.RESCALED_MSE):
            losses["mse"] = _mean_flat((target - model_output) ** 2)
            if self.loss_type == LossType.RESCALED_MSE:
                losses["loss"] = losses["mse"] / _mean_flat((1.0 - self.alphas_cumprod[t]))
            else:
                losses["loss"] = losses["mse"]
        elif self.loss_type == LossType.KL:
            # Simplified: use MSE as approximation
            losses["mse"] = _mean_flat((target - model_output) ** 2)
            losses["loss"] = losses["mse"]

        return losses

    def _q_sample(self, x_0, t, noise):
        sqrt_alpha = _gather(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alpha = _gather(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise

    def _get_target(self, x_0, noise, t, model_output):
        if self.model_mean_type == ModelMeanType.EPSILON:
            return noise
        elif self.model_mean_type == ModelMeanType.START_X:
            return x_0
        elif self.model_mean_type == ModelMeanType.PREVIOUS_X:
            posterior_mean = self._q_posterior_mean(x_0, noise, t)
            return posterior_mean
        raise ValueError(f"unknown model_mean_type: {self.model_mean_type}")

    def _q_posterior_mean(self, x_0, noise, t):
        coef1 = _gather(self.posterior_mean_coef1, t, x_0.shape)
        coef2 = _gather(self.posterior_mean_coef2, t, x_0.shape)
        sqrt_alpha = _gather(self.sqrt_alphas_cumprod, t, x_0.shape)
        x_t = sqrt_alpha * x_0 + _gather(self.sqrt_one_minus_alphas_cumprod, t, noise.shape) * noise
        return coef1 * x_0 + coef2 * x_t

    # ---- SNR-aligned training (SNR-LDM style) ----

    def snr_to_timestep(self, snr_db):
        """Map channel SNR to the diffusion timestep whose ᾱ_t best matches.

        SNR_lin = 10^(snr_db/10),  α_target = SNR_lin/(1+SNR_lin).
        t* = argmin_t |ᾱ_t - α_target|.

        High SNR → large α → small t (little noise).
        Low  SNR → small α → large t (lots of noise).
        """
        snr_linear = 10.0 ** (snr_db / 10.0)
        alpha_target = snr_linear / (1.0 + snr_linear)
        diffs = (self.alphas_cumprod - alpha_target).abs()
        return diffs.argmin().item()

    def training_losses_snr_aligned(self, model, x_0, sem_tokens, snr_db, noise=None):
        """SNR-aligned training: sample t in a window around snr_to_timestep(snr_db).

        This replaces uniform t ~ U(0,T) so the model learns the noise
        levels that actually occur at each channel SNR, fixing the DDIM
        collapse where the model never saw intermediate noise levels
        during training.
        """
        B, device = x_0.shape[0], x_0.device

        tau = th.tensor([self.snr_to_timestep(s.item()) for s in snr_db],
                        device=device, dtype=th.long)
        half_window = 100
        low = (tau - half_window).clamp(min=0)
        high = (tau + half_window).clamp(max=self.num_timesteps - 1)
        rand = th.rand(B, device=device)
        t = (low + (rand * (high - low + 1).float()).long()).clamp(0, self.num_timesteps - 1)

        if noise is None:
            noise = th.randn_like(x_0)

        x_t = self._q_sample(x_0, t, noise)
        model_output = model(x_t, t, sem_tokens=sem_tokens, snr_db=snr_db)
        target = self._get_target(x_0, noise, t, model_output)

        return {
            "mse": _mean_flat((target - model_output) ** 2),
            "loss": _mean_flat((target - model_output) ** 2),
            "tau": tau.float().mean(),
        }

    # ============================================================
    #  Sampling
    # ============================================================

    @th.no_grad()
    def p_sample_loop(self, model, shape, sem_tokens, progress=False, snr_db=None):
        """Generate samples via DDPM reverse process.

        Args:
            model:      FiLMUNetModel
            shape:      (B, C, H, W)
            sem_tokens: [B, 512] received CLIP tokens

        Returns:
            x_0: [B, C, H, W] generated images in [-1, 1]
        """
        device = sem_tokens.device
        img = th.randn(shape, device=device)
        indices = list(range(self.num_timesteps))[::-1]

        if progress:
            from tqdm import tqdm
            indices = tqdm(indices, desc="DDPM sampling")

        for i in indices:
            t = th.full((shape[0],), i, device=device, dtype=th.long)
            img = self.p_sample(model, img, t, sem_tokens, snr_db=snr_db)
        return img

    def p_sample(self, model, x, t, sem_tokens, snr_db=None):
        out = model(x, t, sem_tokens=sem_tokens, snr_db=snr_db)
        mean, log_var = self._pred_mean_var(model, x, t, out)
        noise = th.randn_like(x)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        return mean + nonzero_mask * th.exp(0.5 * log_var) * noise

    def _pred_mean_var(self, model, x, t, model_output):
        B, C = x.shape[:2]

        var = _gather(self.posterior_variance, t, (B,)).to(x.device)
        log_var = _gather(self.posterior_log_variance_clipped, t, (B,)).to(x.device)
        var = var.view([B] + [1] * (len(x.shape) - 1))
        log_var = log_var.view([B] + [1] * (len(x.shape) - 1))

        if self.model_mean_type == ModelMeanType.EPSILON:
            eps = model_output
            mean = (
                _gather(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
                - _gather(self.sqrt_recipm1_alphas_cumprod, t, x.shape) * eps
            )
        elif self.model_mean_type == ModelMeanType.START_X:
            x_0_pred = model_output
            mean = (
                _gather(self.posterior_mean_coef1, t, x.shape) * x_0_pred
                + _gather(self.posterior_mean_coef2, t, x.shape) * x
            )
        else:
            raise NotImplementedError()

        return mean, log_var

    # ============================================================
    #  DDIM sampling (SNR-aware, accelerated)
    # ============================================================

    @th.no_grad()
    def ddim_sample_loop(self, model, shape, sem_tokens, eta=0.0, stride=1,
                         progress=False, snr_db=None):
        """DDIM sampling.  If snr_db is given the chain starts from the
        SNR-matched timestep τ instead of T (SNR-LDM Algorithm 2)."""
        device = sem_tokens.device

        # Determine starting timestep
        if snr_db is not None:
            if isinstance(snr_db, (list, tuple)):
                snr_db = snr_db[0]
            if isinstance(snr_db, th.Tensor):
                snr_db = snr_db.item()
            start_t = self.snr_to_timestep(snr_db)
            start_t = min(start_t + 50, self.num_timesteps - 1)  # small margin
        else:
            start_t = self.num_timesteps - 1

        timesteps = list(range(0, start_t + 1, stride))[::-1]
        first_t = timesteps[0]

        init_std = th.sqrt(1.0 - self.alphas_cumprod[first_t])
        img = th.randn(shape, device=device) * init_std.view(1, 1, 1, 1)

        if progress:
            from tqdm import tqdm
            timesteps = tqdm(timesteps, desc=f"DDIM(start={first_t}, stride={stride})")

        for i, t_idx in enumerate(timesteps):
            t = th.full((shape[0],), t_idx, device=device, dtype=th.long)
            prev_t = timesteps[i + 1] if i + 1 < len(timesteps) else -1
            img = self._ddim_step(model, img, t, prev_t, sem_tokens, eta, snr_db=snr_db)
        return img

    def _ddim_step(self, model, x, t, prev_t, sem_tokens, eta, snr_db=None):
        out = model(x, t, sem_tokens=sem_tokens, snr_db=snr_db)

        alpha = _gather(self.alphas_cumprod, t, x.shape)
        alpha_prev = _gather(self.alphas_cumprod, th.full_like(t, max(prev_t, 0)), x.shape)

        if self.model_mean_type == ModelMeanType.EPSILON:
            eps = out
            x0_pred = (x - th.sqrt(1.0 - alpha) * eps) / th.sqrt(alpha).clamp(min=1e-8)
        else:
            x0_pred = out

        x0_pred = th.clamp(x0_pred, -1.0, 1.0)

        sigma = eta * th.sqrt((1.0 - alpha_prev) / (1.0 - alpha).clamp(min=1e-8)) \
                * th.sqrt((1.0 - alpha / alpha_prev.clamp(min=1e-8)).clamp(min=0))

        noise = th.randn_like(x)
        c1 = th.sqrt(alpha_prev) * x0_pred
        if self.model_mean_type == ModelMeanType.EPSILON:
            c2 = th.sqrt((1.0 - alpha_prev - sigma ** 2).clamp(min=0)) * eps
        else:
            c2 = th.sqrt((1.0 - alpha_prev - sigma ** 2).clamp(min=0)) \
                 * (x - th.sqrt(alpha) * x0_pred) / th.sqrt(1.0 - alpha).clamp(min=1e-8)

        return c1 + c2 + sigma * noise

    @th.no_grad()
    def snr_sample_loop(self, model, shape, sem_tokens, snr_db, eta=0.0,
                        stride=1, progress=False):
        """Convenience: DDIM automatically starting from the SNR-matched step."""
        return self.ddim_sample_loop(model, shape, sem_tokens, eta=eta,
                                     stride=stride, progress=progress,
                                     snr_db=snr_db)


# ============================================================
#  Helpers
# ============================================================

def _gather(arr, indices, target_shape):
    """Gather values from arr at indices and reshape to target_shape."""
    out = arr.to(indices.device)[indices]
    while len(out.shape) < len(target_shape):
        out = out[..., None]
    return out.expand(target_shape)


def _mean_flat(tensor):
    """Mean over all non-batch dimensions."""
    return tensor.mean(dim=list(range(1, len(tensor.shape))))
