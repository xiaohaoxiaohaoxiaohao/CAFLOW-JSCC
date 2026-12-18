"""
Rectified Flow Matching for LDSC — v1: replaces DDPM.

Rectified Flow (Liu et al. 2023) defines a straight probability path:
  x_t = (1-t)·x_0 + t·ε        ε ~ N(0,I),  t ∈ [0,1]
  v = dx_t/dt = ε - x_0          (velocity field)

The model predicts v_θ(x_t, t, c) and the ODE dx_t/dt = v_θ is integrated
from t_start to 0 to reconstruct x_0.

Key advantages over DDPM:
  - Straight paths (OT coupling) → fewer sampling steps (10-20 vs 1000)
  - Simpler math: x̂_0 = x_t - t·v_pred (no sqrt/division)
  - SNR mapping: t = 1/(1+√SNR) (closed-form, no array search)
  - Same DiT backbone — only training target changes (ε → v)

Usage:
    flow = FlowMatching(num_timesteps=1000)
    # Training
    losses = flow.training_losses_snr_aligned(model, x_0, sem_tokens, snr_db)
    # Sampling
    samples = flow.ode_sample_loop(model, shape, sem_tokens, method='heun', steps=20)
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import math
import torch as th
import torch.nn.functional as F
from torch import nn


# ================================================================
#  Training t-sampling helpers
# ================================================================

def sample_logit_normal(shape, device, m=0.0, s=1.0):
    """Sample t from logit-normal distribution (more weight near 0 and 1).

    Empirically better than uniform for flow matching training
    because the model needs more practice at the boundaries.
    """
    u = th.randn(shape, device=device) * s + m
    return th.sigmoid(u)


def sample_uniform_t(shape, device):
    """Sample t uniformly from [0, 1]."""
    return th.rand(shape, device=device)


# ================================================================
#  SNR ↔ flow-time mapping
# ================================================================

def snr_to_flow_time(snr_db):
    """Map channel SNR (dB) to flow time t.

    SNR_linear = 10^(snr_db/10)
    t = 1 / (1 + sqrt(SNR_linear))

    Derivation:
      x_t = (1-t)·x_0 + t·ε
      Signal power: (1-t)²,  Noise power: t²
      SNR = (1-t)²/t²  →  sqrt(SNR) = (1-t)/t  →  t = 1/(1+sqrt(SNR))

    Args:
        snr_db: scalar or tensor, channel SNR in dB

    Returns:
        t: float or tensor in [0, 1]
    """
    if isinstance(snr_db, th.Tensor):
        snr_linear = 10.0 ** (snr_db / 10.0)
        return 1.0 / (1.0 + th.sqrt(snr_linear + 1e-8))
    else:
        snr_linear = 10.0 ** (snr_db / 10.0)
        return 1.0 / (1.0 + math.sqrt(snr_linear + 1e-8))


def flow_time_to_snr(t):
    """Map flow time back to approximate SNR (dB) — for logging only."""
    if isinstance(t, th.Tensor):
        return 20.0 * th.log10((1.0 - t) / (t + 1e-8))
    else:
        return 20.0 * math.log10((1.0 - t) / (t + 1e-8))


def snr_to_anchor_time(snr_db, sigma_c2=0.0, signal_power=1.0):
    """DSC v2.0/v2.3 物理-生成同构锚定时间 (t_match).

    The anchor time is set by matching the flow state's variance to the total
    corruption of the received latent:

        flow state:   p(z_t | z_0) = N(z_0, ((1-t)/t)^2 · I)
        received:     z_hat = z_0 + e,   Var(e) = sigma_c^2 + sigma_n^2
        match:        ((1-t)/t)^2 = sigma_eff^2 / signal_power
                      -> gamma_eff = signal_power / sigma_eff^2
                      -> t = sqrt(gamma_eff) / (1 + sqrt(gamma_eff))

    where sigma_eff^2 = sigma_c^2 + sigma_n^2 and sigma_n^2 = signal_power/gamma.

    NOTE on the signal_power divisor: the flow state's variance is expressed in
    the same normalisation the original derivation assumed, namely unit-power
    transmitted symbols. The measured symbol power is ~0.13 rather than 1, so
    the compression term has to be divided by it before the two are added --
    adding a latent-space variance directly to 1/gamma mixes units and gives the
    wrong anchor (it yields 0.625 at 10 dB instead of 0.369). Written this way
    the expression reduces exactly to sqrt(gamma)/(1+sqrt(gamma)) whenever
    sigma_c2 = 0, for any signal_power, so the historical behaviour is preserved
    bit-for-bit.

    Why sigma_c^2 exists (measured 2026-10-12, scripts/measure_compression_vs_noise.py):
    the historical form assumed the received latent differs from the clean one by
    *channel noise only*, i.e. sigma_c^2 = 0. That is true for an uncompressed
    link, but this transmitter compresses 4096 latent values into 128 symbols, so
    the JSCC's own reconstruction error is present too. Measured on the j03
    checkpoint over 256 test images:

        SNR   Var(channel noise)  Var(compression)   ratio
        -5 dB      0.2107            0.4139           1.96
        10 dB      0.0123            0.3482          28.2
        25 dB      0.0005            0.3459         762

    Compression dominates from about -5 dB upward, so the channel SNR alone is a
    poor index of how corrupted the received latent actually is. Matching the
    variance against the *total* distortion restores it. Effect at 10 dB:

        t_channel = 0.760   (what the historical form gives)
        t_eff     = 0.369   (what this gives)

    i.e. the flow was starting 76% of the way to the data end when it should
    have started at 37%, leaving the DiT only the last quarter to do anything.

    Backward compatible: with sigma_c2 = 0 and signal_power = 1 the expression
    reduces exactly to sqrt(gamma)/(1+sqrt(gamma)), the original form.

    Properties:
        - total distortion -> 0 (noiseless, lossless):  t -> 1
        - total distortion -> inf:                      t -> 0
        - monotonic and continuous in snr_db

    Args:
        snr_db:       scalar or tensor, channel SNR in dB
        sigma_c2:     compression distortion variance (0 = historical behaviour)
        signal_power: measured transmitted symbol power (1 = historical behaviour)

    Returns:
        t: float or tensor in (0, 1)
    """
    if isinstance(snr_db, th.Tensor):
        gamma = 10.0 ** (snr_db / 10.0)                      # channel SNR (linear)
        sigma_eff2 = sigma_c2 + signal_power / gamma         # total distortion
        gamma_eff = signal_power / sigma_eff2                # effective SNR
        return th.sqrt(gamma_eff) / (1.0 + th.sqrt(gamma_eff))
    else:
        gamma = 10.0 ** (snr_db / 10.0)
        sigma_eff2 = sigma_c2 + signal_power / gamma
        gamma_eff = signal_power / sigma_eff2
        return math.sqrt(gamma_eff) / (1.0 + math.sqrt(gamma_eff))


# ================================================================
#  Flow Matching
# ================================================================

class FlowMatching:
    """Rectified Flow Matching with ODE sampling.

    Drop-in replacement for GaussianDiffusion. The model architecture
    (DiTModel) is unchanged — only the training target changes from
    epsilon (noise) to v (velocity).

    Args:
        num_timesteps: discretization for model's sinusoidal timestep embedding.
            Flow time t ∈ [0,1] is mapped to t_discrete = int(t * (num_timesteps-1)).
            Default 1000 for compatibility with existing DiT configs.
    """

    def __init__(self, num_timesteps: int = 1000):
        self.num_timesteps = num_timesteps

    # ---- Helpers ----

    def _t_to_index(self, t: th.Tensor) -> th.Tensor:
        """Map continuous t ∈ [0,1] to discrete index for timestep embedding."""
        return (t * (self.num_timesteps - 1)).long().clamp(0, self.num_timesteps - 1)

    def _q_sample(self, x_0: th.Tensor, t: th.Tensor, noise: th.Tensor) -> th.Tensor:
        """Flow forward: x_t = (1-t)·x_0 + t·noise."""
        t = _reshape_t(t, x_0)
        return (1.0 - t) * x_0 + t * noise

    def _get_target(self, x_0: th.Tensor, noise: th.Tensor) -> th.Tensor:
        """Flow target: v = noise - x_0 (velocity field)."""
        return noise - x_0

    # ================================================================
    #  Training
    # ================================================================

    def training_losses(self, model, x_0, sem_tokens, noise=None, snr_db=None,
                        t_dist: str = "logit_normal", **model_kwargs):
        """Compute flow matching training loss.

        Args:
            model:       DiTModel (predicts velocity v)
            x_0:         [B, 3, H, W] clean images
            sem_tokens:  [B, D] semantic tokens
            noise:       optional pre-sampled noise
            snr_db:      optional channel SNR for SNR-conditioned model
            t_dist:      "uniform" | "logit_normal"
            **model_kwargs: extra kwargs forwarded to model (e.g., z_cond=...)

        Returns:
            dict with keys 'loss', 'mse'
        """
        B = x_0.shape[0]
        device = x_0.device

        # Sample flow time
        if t_dist == "logit_normal":
            t = sample_logit_normal((B,), device, m=0.0, s=1.0)
        else:
            t = sample_uniform_t((B,), device)

        if noise is None:
            noise = th.randn_like(x_0)

        # Forward corrupt
        x_t = self._q_sample(x_0, t, noise)

        # Model prediction
        t_idx = self._t_to_index(t)
        v_pred = model(x_t, t_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)

        # Target: velocity field
        target = self._get_target(x_0, noise)

        mse = _mean_flat((target - v_pred) ** 2)
        return {"loss": mse, "mse": mse}

    def training_losses_snr_aligned(self, model, x_0, sem_tokens, snr_db,
                                    noise=None, window: float = 0.1,
                                    **model_kwargs):
        """SNR-aligned flow matching training.

        Samples t in a window around the SNR-matched flow time, so the model
        focuses on the noise levels relevant to each channel condition.

        Args:
            model:      DiTModel
            x_0:        [B, 3, H, W] clean images
            sem_tokens: [B, D] semantic tokens
            snr_db:     [B] or scalar channel SNR
            noise:      optional pre-sampled noise
            window:     half-width of uniform window around t_center
            **model_kwargs: extra kwargs forwarded to model (e.g., z_cond=...)

        Returns:
            dict with keys 'loss', 'mse', 't_center'
        """
        B, device = x_0.shape[0], x_0.device

        # SNR-matched flow time (center of window)
        if isinstance(snr_db, (int, float)):
            snr_db = th.full((B,), snr_db, device=device)
        elif isinstance(snr_db, th.Tensor) and snr_db.dim() == 0:
            snr_db = snr_db.unsqueeze(0).expand(B)

        t_center = snr_to_flow_time(snr_db)  # [B] in [0, 1]

        # Sample t uniformly in [t_center - window, t_center + window]
        low = (t_center - window).clamp(min=0.0)
        high = (t_center + window).clamp(max=1.0)
        rand = th.rand(B, device=device)
        t = low + rand * (high - low)

        if noise is None:
            noise = th.randn_like(x_0)

        x_t = self._q_sample(x_0, t, noise)

        t_idx = self._t_to_index(t)
        v_pred = model(x_t, t_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)

        target = self._get_target(x_0, noise)
        mse = _mean_flat((target - v_pred) ** 2)

        return {
            "loss": mse,
            "mse": mse,
            "t_center": t_center.float().mean(),
        }

    # ================================================================
    #  Single-step reconstruction (SNR-matched)
    # ================================================================

    @th.no_grad()
    def single_step_reconstruct(self, model, x_0, sem_tokens, snr_db, **model_kwargs):
        """SNR-matched single-step reconstruction: x̂_0 = x_t - t·v_pred.

        This is the simplest reconstruction mode:
          1. Map SNR to flow time t
          2. Corrupt: x_t = t·noise (pure noise at the receiver)
          3. Predict: v = model(x_t, t, sem_tokens, snr_db, **model_kwargs)
          4. Reconstruct: x̂_0 = x_t - t·v

        Args:
            model:      DiTModel / DiTModelLatent
            x_0:        [B, C, H, W] clean data (used for shape/device only)
            sem_tokens: [B, D] semantic tokens (or None for VAE latent mode)
            snr_db:     scalar channel SNR
            **model_kwargs: extra kwargs forwarded to model (e.g., z_cond=...)

        Returns:
            x_hat: [B, C, H, W] reconstructed data in [-1, 1]
        """
        B, device = x_0.shape[0], x_0.device

        # SNR → flow time
        t_flow = snr_to_flow_time(snr_db)

        noise = th.randn_like(x_0)
        x_t = noise * t_flow  # scale noise by flow time

        t_idx = self._t_to_index(th.full((B,), t_flow, device=device))
        v_pred = model(x_t, t_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)

        # Single-step: x̂_0 = x_t - t·v_pred
        x_hat = x_t - t_flow * v_pred
        return x_hat  # NOTE: caller may clamp or not

    @th.no_grad()
    def single_step_reconstruct_with_original(self, model, x_0, sem_tokens, snr_db,
                                               **model_kwargs):
        """Single-step reconstruction when original data is available.

        Uses the actual x_0 to create x_t = (1-t)·x_0 + t·noise,
        then reconstructs x̂_0 = x_t - t·v_pred.

        This is used for the training loss and for evaluation when ground
        truth is available.
        """
        B, device = x_0.shape[0], x_0.device

        if isinstance(snr_db, (int, float)):
            snr_db_th = th.full((B,), snr_db, device=device)
        else:
            snr_db_th = snr_db

        t_flow_all = snr_to_flow_time(snr_db_th)  # [B]
        t_idx = self._t_to_index(t_flow_all)

        noise = th.randn_like(x_0)
        x_t = self._q_sample(x_0, t_flow_all, noise)
        v_pred = model(x_t, t_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)

        # x̂_0 = x_t - t·v_pred
        t_flat = _reshape_t(t_flow_all, x_0)
        x_hat = x_t - t_flat * v_pred
        return x_hat  # caller decides clamping

    # ================================================================
    #  ODE Sampling (generative, multi-step)
    # ================================================================

    @th.no_grad()
    def ode_sample_loop(self, model, shape, sem_tokens, method="heun", steps=20,
                        start_t=1.0, end_t=0.0, progress=False, snr_db=None,
                        **model_kwargs):
        """ODE-based generative sampling from t=start_t to t=end_t.

        Args:
            model:      DiTModel
            shape:      (B, C, H, W)
            sem_tokens: [B, D]
            method:     "euler" | "heun" | "midpoint" | "rk4"
            steps:      number of integration steps
            start_t:    starting flow time (default 1.0 = pure noise)
            end_t:      ending flow time (default 0.0 = clean image)
            progress:   show tqdm progress bar
            snr_db:     optional channel SNR for conditioning
            **model_kwargs: extra kwargs forwarded to model (e.g., z_cond=...)

        Returns:
            x: [B, C, H, W] generated images
        """
        device = sem_tokens.device
        B = shape[0]
        x = th.randn(shape, device=device)

        # Uniform grid from start_t to end_t
        ts = th.linspace(start_t, end_t, steps + 1, device=device)
        dt = ts[0] - ts[1]  # positive (integrating backwards)

        iterator = enumerate(zip(ts[:-1], ts[1:]))
        if progress:
            from tqdm import tqdm
            iterator = tqdm(list(iterator), desc=f"ODE({method}, {steps} steps)")

        for i, (t_curr, t_next) in iterator:
            t_batch = th.full((B,), t_curr.item(), device=device)
            t_idx = self._t_to_index(t_batch)

            if method == "euler":
                v = model(x, t_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)
                x = x - dt * v  # backward: x_{t-dt} = x_t - dt * v(x_t, t)

            elif method == "heun":
                # Heun's 2nd order method
                v1 = model(x, t_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)
                x_pred = x - dt * v1

                t_next_batch = th.full((B,), t_next.item(), device=device)
                t_next_idx = self._t_to_index(t_next_batch)
                v2 = model(x_pred, t_next_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)

                x = x - dt * 0.5 * (v1 + v2)

            elif method == "midpoint":
                v1 = model(x, t_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)
                x_mid = x - dt * 0.5 * v1

                t_mid = (t_curr + t_next) * 0.5
                t_mid_batch = th.full((B,), t_mid.item(), device=device)
                t_mid_idx = self._t_to_index(t_mid_batch)
                v2 = model(x_mid, t_mid_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)

                x = x - dt * v2

            elif method == "rk4":
                # Classic 4th order Runge-Kutta
                k1 = -dt * model(x, t_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)

                t2 = t_curr - dt * 0.5
                t2_batch = th.full((B,), t2.item(), device=device)
                t2_idx = self._t_to_index(t2_batch)
                k2 = -dt * model(x + k1 * 0.5, t2_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)

                k3 = -dt * model(x + k2 * 0.5, t2_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)

                t4 = t_curr - dt
                t4_batch = th.full((B,), t4.item(), device=device)
                t4_idx = self._t_to_index(t4_batch)
                k4 = -dt * model(x + k3, t4_idx, sem_tokens=sem_tokens, snr_db=snr_db, **model_kwargs)

                x = x + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

            else:
                raise ValueError(f"Unknown ODE method: {method}. Choose: euler, heun, midpoint, rk4")

        return th.clamp(x, -1.0, 1.0)

    # ================================================================
    #  DDIM-compatible interface (for backward compatibility)
    # ================================================================

    @th.no_grad()
    def ddim_sample_loop(self, model, shape, sem_tokens, eta=0.0, stride=1,
                         progress=False, snr_db=None, **model_kwargs):
        """DDIM-compatible sampling — delegates to ODE Heun.

        The `stride` parameter is re-interpreted:
          - stride >= 1: fewer steps (faster). steps = max(5, 50 // stride)
          - Larger stride → coarser grid → faster but lower quality

        Args:
            model, shape, sem_tokens: standard
            eta: ignored (flow ODE has no stochasticity)
            stride: >= 1, higher = fewer steps
            progress: show progress bar
            snr_db: optional channel SNR
            **model_kwargs: extra kwargs forwarded to model

        Returns:
            samples: [B, C, H, W]
        """
        steps = max(5, 50 // stride)
        return self.ode_sample_loop(model, shape, sem_tokens,
                                    method="heun", steps=steps,
                                    progress=progress, snr_db=snr_db,
                                    **model_kwargs)

    @th.no_grad()
    def snr_sample_loop(self, model, shape, sem_tokens, snr_db, eta=0.0,
                        stride=1, progress=False, **model_kwargs):
        """Convenience: ODE sampling with SNR conditioning."""
        return self.ddim_sample_loop(model, shape, sem_tokens,
                                     eta=eta, stride=stride,
                                     progress=progress, snr_db=snr_db,
                                     **model_kwargs)

    # ================================================================
    #  DDPM-compatible interface (for backward compat in eval scripts)
    # ================================================================

    def snr_to_timestep(self, snr_db):
        """Map SNR to flow time, then to discrete index.

        Kept for backward compatibility with eval scripts that call
        `diffusion.snr_to_timestep(snr_db)`.
        """
        t_flow = snr_to_flow_time(snr_db)
        return int(t_flow * (self.num_timesteps - 1))


# ================================================================
#  Helpers
# ================================================================

# ================================================================
#  Joint Semantic-Pixel Flow Matching (LDSC v2)
# ================================================================

class JointFlowMatching(FlowMatching):
    """Joint Semantic-Pixel Flow Matching.

    The semantic token s is treated as PART OF THE STATE z = (x, s),
    not as conditioning. The joint forward process is:

        x_t = (1-t)·x₀ + t·ε_x       (standard image flow)
        s_t = (1-t)·s₀ + t·s_hat     (semantic: clean → received interpolation)

    where s_hat = JSCC(s₀, SNR). The joint velocity targets are:

        v_x = ε_x - x₀               (standard flow matching)
        v_s = s_hat - s₀             (semantic correction direction)

    At inference (single-step):
        x_t = t · ε_x                (pure noise)
        s_t = s_hat                  (received noisy CLIP token)
        v_x, v_s = model(x_t, s_t, t, SNR)
        x̂₀ = clamp(x_t - t · v_x, -1, 1)
        ŝ₀ = s_t - t · v_s          (denoised CLIP → feeds into HARQ)

    Key differences from FlowMatching (v1):
      1. sem_tokens is now STATE input, not conditioning
      2. Model returns (v_x, v_s) instead of just v_x
      3. Training loss includes a semantic correction term
      4. Reconstruction outputs both x̂₀ and ŝ₀ (denoised CLIP)
    """

    def __init__(self, num_timesteps=1000, sem_loss_weight=0.1):
        super().__init__(num_timesteps)
        self.sem_loss_weight = sem_loss_weight

    def _q_sample_joint(self, x_0, s_0, s_hat, t, noise_x):
        """Joint forward: image flow + semantic interpolation.

        Args:
            x_0:    [B, 3, H, W] clean image
            s_0:    [B, D] clean CLIP token
            s_hat:  [B, D] received (JSCC-corrupted) CLIP token
            t:      [B] flow time in [0, 1]
            noise_x:[B, 3, H, W] Gaussian noise for image

        Returns:
            x_t:    [B, 3, H, W] noisy image
            s_t:    [B, D] interpolated semantic token: (1-t)·s₀ + t·s_hat
        """
        t_flat = _reshape_t(t, x_0)
        x_t = (1.0 - t_flat) * x_0 + t_flat * noise_x

        # Semantic: linear interpolation from clean to received
        t_s = _reshape_t(t, s_0)
        s_t = (1.0 - t_s) * s_0 + t_s * s_hat

        return x_t, s_t

    def training_losses_joint(self, model, x_0, s_0, s_hat,
                               noise_x=None, snr_db=None,
                               t_dist="logit_normal"):
        """Joint training loss for semantic-pixel flow matching.

        L = MSE(v_x_pred, ε_x - x₀) + λ · MSE(v_s_pred, s_hat - s₀)

        Args:
            model:    DiTModelJoint (predicts v_x, v_s)
            x_0:      [B, 3, H, W] clean images
            s_0:      [B, D] clean CLIP tokens
            s_hat:    [B, D] received (JSCC-corrupted) CLIP tokens
            noise_x:  optional pre-sampled image noise
            snr_db:   optional channel SNR
            t_dist:   "uniform" | "logit_normal"

        Returns:
            dict with keys 'loss', 'loss_x', 'loss_s'
        """
        B = x_0.shape[0]
        device = x_0.device

        # Sample flow time
        if t_dist == "logit_normal":
            t = sample_logit_normal((B,), device, m=0.0, s=1.0)
        else:
            t = sample_uniform_t((B,), device)

        if noise_x is None:
            noise_x = th.randn_like(x_0)

        # Joint forward: x_t and s_t
        x_t, s_t = self._q_sample_joint(x_0, s_0, s_hat, t, noise_x)

        # Model prediction: joint velocity (v_x, v_s)
        t_idx = self._t_to_index(t)

        # NOTE: sem_tokens=s_t passes the INTERPOLATED semantic as STATE
        v_x_pred, v_s_pred = model(
            x_t, t_idx, sem_tokens=s_t, snr_db=snr_db
        )

        # Compute joint loss via model's helper
        losses = model.compute_joint_loss(
            v_x_pred, v_s_pred,
            noise_x, x_0, s_hat, s_0
        )

        return losses

    def training_losses_joint_snr_aligned(self, model, x_0, s_0, s_hat,
                                           noise_x=None, snr_db=None,
                                           window=0.1):
        """SNR-aligned joint training.

        Samples t in a window around SNR-matched flow time,
        so the model focuses on relevant noise levels.

        Args:
            model:    DiTModelJoint
            x_0:      [B, 3, H, W] clean images
            s_0:      [B, D] clean CLIP tokens
            s_hat:    [B, D] received CLIP tokens
            noise_x:  optional pre-sampled image noise
            snr_db:   [B] or scalar channel SNR
            window:   half-width of uniform window around t_center

        Returns:
            dict with keys 'loss', 'loss_x', 'loss_s', 't_center'
        """
        B, device = x_0.shape[0], x_0.device

        # SNR-matched flow time
        if isinstance(snr_db, (int, float)):
            snr_db_th = th.full((B,), snr_db, device=device)
        elif isinstance(snr_db, th.Tensor) and snr_db.dim() == 0:
            snr_db_th = snr_db.unsqueeze(0).expand(B)
        else:
            snr_db_th = snr_db

        t_center = snr_to_flow_time(snr_db_th)

        # Sample t uniformly around t_center
        low = (t_center - window).clamp(min=0.0)
        high = (t_center + window).clamp(max=1.0)
        t = low + th.rand(B, device=device) * (high - low)

        if noise_x is None:
            noise_x = th.randn_like(x_0)

        # Joint forward
        x_t, s_t = self._q_sample_joint(x_0, s_0, s_hat, t, noise_x)

        # Model prediction
        t_idx = self._t_to_index(t)
        v_x_pred, v_s_pred = model(
            x_t, t_idx, sem_tokens=s_t, snr_db=snr_db
        )

        # Joint loss
        losses = model.compute_joint_loss(
            v_x_pred, v_s_pred,
            noise_x, x_0, s_hat, s_0
        )

        losses["t_center"] = t_center.float().mean()
        return losses

    @th.no_grad()
    def single_step_reconstruct_joint(self, model, x_0, s_hat, snr_db):
        """Joint single-step reconstruction at receiver.

        Given received s_hat and estimated SNR:
          x_t = t · noise_x              (pure noise, receiver has no x_0)
          s_t = s_hat                    (received CLIP)
          v_x, v_s = model(x_t, s_t, t)
          x̂₀ = clamp(x_t - t · v_x, -1, 1)
          ŝ₀ = s_t - t · v_s           (denoised CLIP)

        Args:
            model:   DiTModelJoint
            x_0:     [B, 3, H, W] used for shape only (or to compute noise scale)
            s_hat:   [B, D] received (noisy) CLIP token
            snr_db:  scalar channel SNR in dB

        Returns:
            x_hat:   [B, 3, H, W] reconstructed image in [-1, 1]
            s_hat_denoised: [B, D] denoised CLIP token
        """
        B, device = x_0.shape[0], x_0.device

        # SNR → flow time
        t_flow = snr_to_flow_time(snr_db)

        # Receiver: x_t = t · noise (pure noise, no x_0)
        noise = th.randn_like(x_0)
        x_t = noise * t_flow

        # s_t = received (noisy) CLIP token
        s_t = s_hat

        # Predict joint velocity
        t_idx = self._t_to_index(th.full((B,), t_flow, device=device))
        v_x_pred, v_s_pred = model(
            x_t, t_idx, sem_tokens=s_t, snr_db=snr_db
        )

        # Reconstruct
        x_hat = x_t - t_flow * v_x_pred
        x_hat = th.clamp(x_hat, -1.0, 1.0)

        # Denoise CLIP token
        s_hat_denoised = s_t - t_flow * v_s_pred

        return x_hat, s_hat_denoised

    @th.no_grad()
    def single_step_reconstruct_joint_with_original(self, model, x_0, s_0, s_hat, snr_db):
        """Joint reconstruction with clean image available (for training loss computation).

        Uses the actual x_0 to create x_t = (1-t)·x₀ + t·noise,
        then reconstructs via x̂₀ = x_t - t·v_x.

        Args:
            model:   DiTModelJoint
            x_0:     [B, 3, H, W] clean image
            s_0:     [B, D] clean CLIP token
            s_hat:   [B, D] received CLIP token
            snr_db:  [B] or scalar SNR

        Returns:
            x_hat:   [B, 3, H, W] reconstructed image
            s_hat_denoised: [B, D] denoised CLIP
        """
        B, device = x_0.shape[0], x_0.device

        if isinstance(snr_db, (int, float)):
            snr_db_th = th.full((B,), snr_db, device=device)
        else:
            snr_db_th = snr_db

        t_flow_all = snr_to_flow_time(snr_db_th)

        noise = th.randn_like(x_0)
        # Standard flow forward for x
        t_flat = _reshape_t(t_flow_all, x_0)
        x_t = (1.0 - t_flat) * x_0 + t_flat * noise

        # Semantic interpolation
        t_s = _reshape_t(t_flow_all, s_0)
        s_t = (1.0 - t_s) * s_0 + t_s * s_hat

        # Predict
        t_idx = self._t_to_index(t_flow_all)
        v_x_pred, v_s_pred = model(
            x_t, t_idx, sem_tokens=s_t, snr_db=snr_db
        )

        # Reconstruct
        x_hat = x_t - t_flat * v_x_pred
        x_hat = th.clamp(x_hat, -1.0, 1.0)
        s_hat_denoised = s_t - t_s * v_s_pred

        return x_hat, s_hat_denoised


# ================================================================
#  Helpers
# ================================================================

def _reshape_t(t, target):
    """Reshape t to broadcast with target tensor."""
    while len(t.shape) < len(target.shape):
        t = t[..., None]
    return t


def _mean_flat(tensor):
    """Mean over all non-batch dimensions."""
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


# ================================================================
#  Test
# ================================================================

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from diffusion_dit import DiTModel
    from nn_utils import timestep_embedding

    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"Testing FlowMatching on {device}...")

    # Create model
    model = DiTModel(
        image_size=64, in_channels=3, out_channels=3,
        sem_dim=512, snr_cond=True,
        patch_size=4, depth=8, hidden_size=256, num_heads=4, mlp_ratio=4.0,
    ).to(device)

    flow = FlowMatching(num_timesteps=1000)

    x = th.randn(2, 3, 64, 64, device=device)
    sem = th.randn(2, 512, device=device)

    # Test 1: SNR mapping
    print("\n[1] SNR → flow time mapping")
    for snr in [-20, -10, 0, 10, 20]:
        t = snr_to_flow_time(snr)
        print(f"  SNR={snr:+3d} dB → t={t:.4f}")

    # Test 2: Training loss (uniform)
    print("\n[2] Training loss (uniform t)")
    losses = flow.training_losses(model, x, sem, t_dist="uniform")
    print(f"  loss={losses['loss'].mean().item():.4f}")

    # Test 3: SNR-aligned training
    print("\n[3] SNR-aligned training loss")
    snr_db = th.tensor([10.0, -5.0], device=device)
    losses = flow.training_losses_snr_aligned(model, x, sem, snr_db)
    print(f"  loss={losses['loss'].mean().item():.4f}, t_center={losses['t_center'].item():.3f}")

    # Test 4: Single-step reconstruction
    print("\n[4] Single-step reconstruction")
    x_hat = flow.single_step_reconstruct_with_original(model, x, sem, snr_db=10.0)
    assert x_hat.shape == x.shape, f"Shape mismatch: {x_hat.shape} vs {x.shape}"
    print(f"  x_hat shape={x_hat.shape}, range=[{x_hat.min():.3f}, {x_hat.max():.3f}]")

    # Test 5: ODE sampling
    print("\n[5] ODE sampling")
    for method in ["euler", "heun", "midpoint"]:
        samples = flow.ode_sample_loop(model, x.shape, sem, method=method, steps=20)
        assert samples.shape == x.shape
        print(f"  {method:>8}: shape={samples.shape}, range=[{samples.min():.3f}, {samples.max():.3f}]")

    # Test 6: DDIM-compatible interface
    print("\n[6] DDIM-compatible interface")
    samples = flow.ddim_sample_loop(model, x.shape, sem, stride=5, snr_db=10.0)
    print(f"  stride=5: shape={samples.shape}")

    # Test 7: Without semantic (unconditional)
    print("\n[7] Unconditional (no sem_tokens)")
    samples = flow.ode_sample_loop(model, x.shape, None, method="euler", steps=10)
    print(f"  shape={samples.shape}")

    print("\n[PASS] All FlowMatching tests passed!")
