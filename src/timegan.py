"""
Time-Series Generative Adversarial Network (TimeGAN) with optional label conditioning.
Reference: Yoon, J., Jarrett, D., & van der Schaar, M. (NeurIPS 2019)
"Time-series Generative Adversarial Networks"

Supports standard unconditional training and condition-guided (c-TimeGAN) training for
imbalanced fraud data: a binary label is tiled over time and fed to the embedder, the
generator and the discriminator, so synthetic windows can be requested per class.

Training follows the reference algorithm:
  Phase 1  embedder + recovery (reconstruction)
  Phase 2  supervisor (next-step latent prediction on REAL latents)
  Phase 3  joint training; each batch runs 2 x [generator step, embedder step] and
           one discriminator step. The generator loss updates generator + supervisor
           only; the embedder step uses its own forward pass, so no gradient from the
           generator loss reaches the autoencoder and no backward pass runs through
           weights that an optimiser step already modified.

Chance level of the discriminator loss is 2*ln(2)=1.386 for two terms and
(2+gamma)*ln(2)=2.079 for the three-term loss used here (gamma=1). A discriminator
loss that stays at chance for the whole of phase 3 means the discriminator is not
learning anything useful; check the logged D(real)/D(fake) probabilities.
"""

import random
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

ArrayLike = Union[np.ndarray, torch.Tensor]


def get_device() -> torch.device:
    """Selects CUDA GPU if accessible; falls back to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (CPU and CUDA) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# Core Sub-Network Modules
# ============================================================================

class EmbeddingNetwork(nn.Module):
    """
    Encodes raw time-series sequences into a low-dimensional latent space.
    e : (X, C) -> H
    """
    def __init__(self, feature_dim: int, hidden_dim: int, num_layers: int = 3, cond_dim: int = 0):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=feature_dim + cond_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_seq, _ = self.rnn(x)
        return self.activation(self.fc(h_seq))


class RecoveryNetwork(nn.Module):
    """
    Reconstructs original sequential feature coordinates from latent codes.
    r : H -> X_tilde
    """
    def __init__(self, hidden_dim: int, feature_dim: int, num_layers: int = 3):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, feature_dim)
        self.activation = nn.Sigmoid()  # data is scaled to [0, 1]

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x_seq, _ = self.rnn(h)
        return self.activation(self.fc(x_seq))


class GeneratorNetwork(nn.Module):
    """
    Generates synthetic latent sequences from noise (and an optional condition).
    g : (Z, C) -> E_hat
    """
    def __init__(self, noise_dim: int, hidden_dim: int, num_layers: int = 3, cond_dim: int = 0):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=noise_dim + cond_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.Sigmoid()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        e_seq, _ = self.rnn(z)
        return self.activation(self.fc(e_seq))


class SupervisorNetwork(nn.Module):
    """
    Enforces one-step-ahead temporal transition dynamics within the latent space.
    s : H_t -> H_{t+1}
    """
    def __init__(self, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.Sigmoid()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s_seq, _ = self.rnn(h)
        return self.activation(self.fc(s_seq))


class DiscriminatorNetwork(nn.Module):
    """
    Scores latent sequences as real or synthetic (logits per time step).
    d : (H, C) -> Y.  When cond_dim > 0 the condition is concatenated to the latent
    sequence, so the discriminator can penalise samples that ignore their label.
    """
    def __init__(self, hidden_dim: int, num_layers: int = 3, cond_dim: int = 0):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=hidden_dim + cond_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc_intermediate = nn.Linear(hidden_dim, hidden_dim)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y_seq, _ = self.rnn(h)
        out = self.leaky_relu(self.fc_intermediate(y_seq))
        return self.fc_out(out)


# ============================================================================
# Main TimeGAN Framework
# ============================================================================

class TimeGAN:
    """
    TimeGAN with dual-latent discrimination, two-moment matching and optional conditioning.

    Args:
        feature_dim: number of features per time step (data scaled to [0, 1]).
        seq_len:     window length.
        hidden_dim:  latent / GRU width (the paper uses roughly 4x feature_dim).
        cond_dim:    0 for unconditional; 1 for a binary label (e.g. fraud / normal).
        step_cond:   if True (needs cond_dim == 1) the condition is a per-row fraud flag of shape
                     (seq_len,) instead of one label per window. A window labelled "fraud" is
                     usually 1 fraud row among 24, so a window-level label is a weak signal;
                     per-row flags tell the model WHICH row to make fraud-like.
        gamma:       weight of the E_hat adversarial term.
        w_s, w_v:    weights of sqrt(supervised loss) and of the moment loss in the
                     generator objective (100 in the reference implementation).
        grad_clip:   max gradient norm for every optimiser step (None disables).
        d_threshold: the discriminator is only updated when its loss is above this value.
        seed:        if given, seeds python / numpy / torch.
    """
    def __init__(
        self,
        feature_dim: int,
        seq_len: int = 24,
        hidden_dim: int = 32,
        num_layers: int = 3,
        cond_dim: int = 0,
        step_cond: bool = False,
        lr: float = 1e-3,
        gamma: float = 1.0,
        w_s: float = 100.0,
        w_v: float = 100.0,
        grad_clip: Optional[float] = 1.0,
        d_threshold: float = 0.15,
        seed: Optional[int] = None,
        device: Optional[torch.device] = None,
    ):
        if seed is not None:
            set_seed(seed)
        self.feature_dim = feature_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.noise_dim = feature_dim
        if step_cond and cond_dim != 1:
            raise ValueError("step_cond=True needs cond_dim == 1")
        self.cond_dim = cond_dim
        self.step_cond = bool(step_cond)
        self.lr = lr
        self.gamma = gamma
        self.w_s = w_s
        self.w_v = w_v
        self.grad_clip = grad_clip
        self.d_threshold = d_threshold
        self.device = device or get_device()

        self.embedder = EmbeddingNetwork(feature_dim, hidden_dim, num_layers, cond_dim).to(self.device)
        self.recovery = RecoveryNetwork(hidden_dim, feature_dim, num_layers).to(self.device)
        self.generator = GeneratorNetwork(self.noise_dim, hidden_dim, num_layers, cond_dim).to(self.device)
        self.supervisor = SupervisorNetwork(hidden_dim, num_layers=max(2, num_layers - 1)).to(self.device)
        self.discriminator = DiscriminatorNetwork(hidden_dim, num_layers, cond_dim).to(self.device)

        self.mse_loss = nn.MSELoss()
        self.bce_logits_loss = nn.BCEWithLogitsLoss()

        self._e_params = list(self.embedder.parameters()) + list(self.recovery.parameters())
        self._g_params = list(self.generator.parameters()) + list(self.supervisor.parameters())
        self._d_params = list(self.discriminator.parameters())
        self.e_opt = optim.Adam(self._e_params, lr=lr)
        self.s_opt = optim.Adam(self.supervisor.parameters(), lr=lr)
        self.g_opt = optim.Adam(self._g_params, lr=lr)
        self.d_opt = optim.Adam(self._d_params, lr=lr)

    # ------------------------------------------------------------------ helpers
    def _clip(self, params: List[torch.nn.Parameter]) -> float:
        """Clip gradients (if enabled) and return the pre-clip total norm."""
        if self.grad_clip is None:
            norms = [p.grad.norm() for p in params if p.grad is not None]
            return float(torch.norm(torch.stack(norms))) if norms else 0.0
        return float(nn.utils.clip_grad_norm_(params, self.grad_clip))

    def _sample_noise(self, batch_size: int) -> torch.Tensor:
        """Uniform noise in [0, 1] (as in Yoon et al., 2019)."""
        return torch.rand((batch_size, self.seq_len, self.noise_dim), device=self.device)

    def _format_condition(self, y: Optional[ArrayLike]) -> Optional[torch.Tensor]:
        """Tile labels to (batch, seq_len, cond_dim). Returns None for unconditional models."""
        if self.cond_dim == 0:
            return None
        if y is None:
            raise ValueError("this model is conditional (cond_dim > 0): labels are required")
        t = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        if t.dim() == 1:
            if self.cond_dim != 1:
                raise ValueError("1-D labels need cond_dim == 1; pass (batch, cond_dim) labels instead")
            t = t.view(-1, 1, 1).repeat(1, self.seq_len, 1)
        elif t.dim() == 2:
            if t.size(1) != self.cond_dim:
                raise ValueError(f"labels have {t.size(1)} columns but cond_dim={self.cond_dim}")
            t = t.unsqueeze(1).repeat(1, self.seq_len, 1)
        elif t.dim() == 3:
            if t.shape[1:] != (self.seq_len, self.cond_dim):
                raise ValueError("3-D labels must have shape (batch, seq_len, cond_dim)")
        else:
            raise ValueError("labels must be 1-D, 2-D or 3-D")
        return t

    def _prep_labels(self, labels: ArrayLike, n: int) -> np.ndarray:
        """Per-row flags (n, seq_len) -> (n, seq_len, 1) for step-conditioned models."""
        lab = np.asarray(labels, dtype=np.float32)
        if lab.shape == (n, self.seq_len):
            lab = lab[..., None]
        if lab.shape != (n, self.seq_len, 1):
            raise ValueError(
                f"step-conditioned model needs per-row flags of shape ({n}, {self.seq_len}), got {lab.shape}"
            )
        return lab

    @staticmethod
    def _plateaued(history: List[float], patience: int, tol: float) -> bool:
        """True when the loss improved by less than ``tol`` (relative) over the last ``patience`` epochs."""
        return patience > 0 and len(history) > patience and history[-1] > history[-1 - patience] * (1.0 - tol)

    @staticmethod
    def _with_cond(x: torch.Tensor, cond: Optional[torch.Tensor]) -> torch.Tensor:
        return x if cond is None else torch.cat([x, cond], dim=-1)

    def _unpack(self, batch) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = batch[0].to(self.device)
        cond = self._format_condition(batch[1]) if self.cond_dim > 0 else None
        return x, cond

    # --------------------------------------------------------------------- fit
    def fit(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None,
        batch_size: int = 128,
        pretrain_epochs: int = 30,
        joint_epochs: int = 60,
        verbose_every: int = 5,
        fraud_oversample: Optional[float] = None,
        pretrain_patience: int = 0,
        pretrain_tol: float = 0.01,
        select_fn: Optional[Callable[["TimeGAN"], float]] = None,
        select_every: int = 10,
    ) -> Dict[str, List[float]]:
        """
        Three-phase training. Returns a history dict with per-epoch values:
        e_loss, s_loss (phases 1-2) and, for phase 3: g_loss (total), g_loss_u,
        g_loss_s, g_loss_v (components, summing to g_loss), d_loss, d_real_prob,
        d_fake_prob, d_update_frac, g_grad_norm (pre-clip, mean over steps).

        fraud_oversample: if set (e.g. 0.25), batches are drawn so that about this share of the
            windows contains a fraud row (with replacement); None keeps the natural class mix.
        pretrain_patience / pretrain_tol: stop phases 1 and 2 early once the loss improved by
            less than ``pretrain_tol`` (relative) over the last ``pretrain_patience`` epochs
            (0 disables; ``pretrain_epochs`` is then the exact length).
        select_fn / select_every: checkpoint selection. Every ``select_every`` joint epochs (and at
            the last one) ``select_fn(model)`` returns a score, higher is better (e.g. PR-AUC of a
            classifier trained on synthetic windows, evaluated on REAL VALIDATION windows). The
            weights with the best score are restored when training ends. history gets
            ``select_epoch``, ``select_score`` and ``best_epoch`` (a one-element list).
        """
        data = np.asarray(data, dtype=np.float32)
        if data.ndim != 3 or data.shape[1:] != (self.seq_len, self.feature_dim):
            raise ValueError(
                f"data must have shape (N, {self.seq_len}, {self.feature_dim}), got {data.shape}"
            )
        if self.cond_dim > 0:
            if labels is None:
                raise ValueError("labels are required when cond_dim > 0")
            if len(labels) != len(data):
                raise ValueError("labels and data must have the same length")
            labels = self._prep_labels(labels, len(data)) if self.step_cond \
                else np.asarray(labels, dtype=np.float32)
            dataset = TensorDataset(torch.from_numpy(data), torch.from_numpy(labels))
        else:
            dataset = TensorDataset(torch.from_numpy(data))

        batch_size = min(batch_size, len(data))
        sampler = None
        if fraud_oversample is not None:
            if self.cond_dim == 0:
                raise ValueError("fraud_oversample needs labels (a conditional model)")
            if not 0.0 < fraud_oversample < 1.0:
                raise ValueError("fraud_oversample must be in (0, 1)")
            pos = labels.reshape(len(labels), -1).max(axis=1) > 0
            n_pos = int(pos.sum())
            if 0 < n_pos < len(pos):
                w = np.where(pos, fraud_oversample / n_pos, (1.0 - fraud_oversample) / (len(pos) - n_pos))
                sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                                num_samples=len(pos), replacement=True)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=sampler is None,
                                sampler=sampler, drop_last=True)
        n_batches = len(dataloader)
        if n_batches == 0:
            raise ValueError("no training batches: need at least one full batch of data")

        history: Dict[str, List[float]] = {
            k: [] for k in (
                "e_loss", "s_loss", "g_loss", "g_loss_u", "g_loss_s", "g_loss_v",
                "d_loss", "d_real_prob", "d_fake_prob", "d_update_frac", "g_grad_norm",
            )
        }

        # ---------------- Phase 1: embedder + recovery ----------------
        print(f"\n[Phase 1/3] Autoencoder Pretraining ({pretrain_epochs} Epochs)...")
        for epoch in range(1, pretrain_epochs + 1):
            total = 0.0
            for batch in dataloader:
                x, cond = self._unpack(batch)
                self.e_opt.zero_grad()
                h = self.embedder(self._with_cond(x, cond))
                x_tilde = self.recovery(h)
                loss_e0 = 10.0 * torch.sqrt(self.mse_loss(x_tilde, x) + 1e-8)
                loss_e0.backward()
                self._clip(self._e_params)
                self.e_opt.step()
                total += loss_e0.item()
            history["e_loss"].append(total / n_batches)
            stop = self._plateaued(history["e_loss"], pretrain_patience, pretrain_tol)
            if epoch % verbose_every == 0 or epoch == pretrain_epochs or stop:
                print(f"  Epoch {epoch:03d}/{pretrain_epochs:03d} - Loss_E: {history['e_loss'][-1]:.5f}"
                      + ("  (plateau, stopping)" if stop else ""))
            if stop:
                break

        # ---------------- Phase 2: supervisor on real latents ----------------
        print(f"\n[Phase 2/3] Supervisor Latent Pretraining ({pretrain_epochs} Epochs)...")
        for epoch in range(1, pretrain_epochs + 1):
            total = 0.0
            for batch in dataloader:
                x, cond = self._unpack(batch)
                self.s_opt.zero_grad()
                with torch.no_grad():
                    h = self.embedder(self._with_cond(x, cond))
                h_sup = self.supervisor(h)
                loss_s = self.mse_loss(h_sup[:, :-1, :], h[:, 1:, :])
                loss_s.backward()
                self._clip(list(self.supervisor.parameters()))
                self.s_opt.step()
                total += loss_s.item()
            history["s_loss"].append(total / n_batches)
            stop = self._plateaued(history["s_loss"], pretrain_patience, pretrain_tol)
            if epoch % verbose_every == 0 or epoch == pretrain_epochs or stop:
                print(f"  Epoch {epoch:03d}/{pretrain_epochs:03d} - Loss_S: {history['s_loss'][-1]:.5f}"
                      + ("  (plateau, stopping)" if stop else ""))
            if stop:
                break

        # ---------------- Phase 3: joint training ----------------
        print(f"\n[Phase 3/3] Joint Adversarial Training ({joint_epochs} Epochs)...")
        best_score, best_epoch, best_state = -float("inf"), 0, None
        if select_fn is not None:
            history["select_epoch"], history["select_score"] = [], []
        for epoch in range(1, joint_epochs + 1):
            acc = {k: 0.0 for k in ("g", "u", "s", "v", "gnorm", "d", "dr", "df", "dupd")}
            n_g_steps = 0

            for batch in dataloader:
                x, cond = self._unpack(batch)
                bs = x.size(0)
                x_in = self._with_cond(x, cond)

                for _ in range(2):
                    # --- generator + supervisor step (embedder/recovery are NOT updated) ---
                    self.g_opt.zero_grad()
                    with torch.no_grad():
                        h = self.embedder(x_in)
                    z = self._with_cond(self._sample_noise(bs), cond)
                    e_hat = self.generator(z)
                    h_hat = self.supervisor(e_hat)
                    h_sup = self.supervisor(h)
                    x_hat = self.recovery(h_hat)

                    y_fake = self.discriminator(self._with_cond(h_hat, cond))
                    y_fake_e = self.discriminator(self._with_cond(e_hat, cond))
                    loss_u = self.bce_logits_loss(y_fake, torch.ones_like(y_fake)) \
                        + self.gamma * self.bce_logits_loss(y_fake_e, torch.ones_like(y_fake_e))
                    loss_s = self.mse_loss(h_sup[:, :-1, :], h[:, 1:, :])
                    loss_v = (
                        torch.mean(torch.abs(torch.std(x_hat, dim=0) - torch.std(x, dim=0)))
                        + torch.mean(torch.abs(torch.mean(x_hat, dim=0) - torch.mean(x, dim=0)))
                    )
                    g_s = self.w_s * torch.sqrt(loss_s + 1e-8)
                    g_v = self.w_v * loss_v
                    loss_g = loss_u + g_s + g_v
                    loss_g.backward()
                    gnorm = self._clip(self._g_params)
                    self.g_opt.step()

                    # --- embedder + recovery step (fresh forward pass) ---
                    self.e_opt.zero_grad()
                    h = self.embedder(x_in)
                    x_tilde = self.recovery(h)
                    h_sup = self.supervisor(h)
                    loss_e0 = 10.0 * torch.sqrt(self.mse_loss(x_tilde, x) + 1e-8)
                    loss_s_real = self.mse_loss(h_sup[:, :-1, :], h[:, 1:, :])
                    loss_e = loss_e0 + 0.1 * loss_s_real
                    loss_e.backward()
                    self._clip(self._e_params)
                    self.e_opt.step()

                    acc["g"] += loss_g.item()
                    acc["u"] += loss_u.item()
                    acc["s"] += g_s.item()
                    acc["v"] += g_v.item()
                    acc["gnorm"] += gnorm
                    n_g_steps += 1

                # --- discriminator step (gated) ---
                self.d_opt.zero_grad()
                with torch.no_grad():
                    h_real = self.embedder(x_in)
                    z = self._with_cond(self._sample_noise(bs), cond)
                    e_hat = self.generator(z)
                    h_fake = self.supervisor(e_hat)
                y_real = self.discriminator(self._with_cond(h_real, cond))
                y_fake = self.discriminator(self._with_cond(h_fake, cond))
                y_fake_e = self.discriminator(self._with_cond(e_hat, cond))
                loss_d = (
                    self.bce_logits_loss(y_real, torch.ones_like(y_real))
                    + self.bce_logits_loss(y_fake, torch.zeros_like(y_fake))
                    + self.gamma * self.bce_logits_loss(y_fake_e, torch.zeros_like(y_fake_e))
                )
                updated = loss_d.item() > self.d_threshold
                if updated:
                    loss_d.backward()
                    self._clip(self._d_params)
                    self.d_opt.step()
                acc["d"] += loss_d.item()
                acc["dr"] += torch.sigmoid(y_real).mean().item()
                acc["df"] += torch.sigmoid(y_fake).mean().item()
                acc["dupd"] += float(updated)

            history["g_loss"].append(acc["g"] / n_g_steps)
            history["g_loss_u"].append(acc["u"] / n_g_steps)
            history["g_loss_s"].append(acc["s"] / n_g_steps)
            history["g_loss_v"].append(acc["v"] / n_g_steps)
            history["g_grad_norm"].append(acc["gnorm"] / n_g_steps)
            history["d_loss"].append(acc["d"] / n_batches)
            history["d_real_prob"].append(acc["dr"] / n_batches)
            history["d_fake_prob"].append(acc["df"] / n_batches)
            history["d_update_frac"].append(acc["dupd"] / n_batches)

            if epoch % verbose_every == 0 or epoch == joint_epochs:
                print(
                    f"  Epoch {epoch:03d}/{joint_epochs:03d} - "
                    f"Loss_G: {history['g_loss'][-1]:.4f} "
                    f"(adv {history['g_loss_u'][-1]:.3f} + sup {history['g_loss_s'][-1]:.3f} "
                    f"+ mom {history['g_loss_v'][-1]:.3f}) | "
                    f"Loss_D: {history['d_loss'][-1]:.4f} | "
                    f"D(real)={history['d_real_prob'][-1]:.2f} D(fake)={history['d_fake_prob'][-1]:.2f} | "
                    f"G grad norm {history['g_grad_norm'][-1]:.1f}"
                )

            if select_fn is not None and (epoch % select_every == 0 or epoch == joint_epochs):
                score = float(select_fn(self))
                history["select_epoch"].append(float(epoch))
                history["select_score"].append(score)
                improved = np.isfinite(score) and score > best_score
                if improved:
                    best_score, best_epoch, best_state = score, epoch, self._snapshot()
                print(f"    [selection] epoch {epoch:03d}: score {score:.4f}"
                      + ("  (best so far)" if improved else ""))

        if best_state is not None:
            self._restore(best_state)
            history["best_epoch"] = [float(best_epoch)]
            print(f"  Restored the best checkpoint: epoch {best_epoch} (score {best_score:.4f})")
        return history

    _NET_NAMES = ("embedder", "recovery", "generator", "supervisor", "discriminator")

    def _snapshot(self) -> Dict[str, Dict[str, "torch.Tensor"]]:
        return {n: {k: v.detach().cpu().clone() for k, v in getattr(self, n).state_dict().items()}
                for n in self._NET_NAMES}

    def _restore(self, snap: Dict[str, Dict[str, "torch.Tensor"]]) -> None:
        for n, state in snap.items():
            getattr(self, n).load_state_dict(state)

    # ------------------------------------------------------------------ sample
    def sample(
        self, num_samples: int, condition: Optional[Union[int, float, ArrayLike]] = None,
        chunk_size: int = 8192,
    ) -> np.ndarray:
        """
        Generate synthetic windows, shape (num_samples, seq_len, feature_dim).
        For conditional models pass ``condition``: a scalar label for all samples, or an
        array with one label per sample.
        """
        if self.cond_dim > 0:
            if condition is None:
                raise ValueError("condition labels must be provided when cond_dim > 0")
            if self.step_cond:
                condition = self._prep_labels(condition, num_samples)
            else:
                if np.isscalar(condition):
                    condition = np.full(num_samples, condition, dtype=np.float32)
                condition = np.asarray(condition, dtype=np.float32)
                if len(condition) != num_samples:
                    raise ValueError("condition must have one label per requested sample")

        self.generator.eval()
        self.supervisor.eval()
        self.recovery.eval()
        out = []
        with torch.no_grad():
            for start in range(0, num_samples, chunk_size):
                n = min(chunk_size, num_samples - start)
                z = self._sample_noise(n)
                if self.cond_dim > 0:
                    z = self._with_cond(z, self._format_condition(condition[start:start + n]))
                x_hat = self.recovery(self.supervisor(self.generator(z)))
                out.append(x_hat.cpu().numpy())
        self.generator.train()
        self.supervisor.train()
        self.recovery.train()
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.seq_len, self.feature_dim), np.float32)

    def generate_balanced(
        self, n_normal: int, n_fraud: int, seed: Optional[int] = None,
        fraud_masks: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample a shuffled synthetic set with an explicit class mix; labels are the conditions.
        Step-conditioned models need ``fraud_masks``, a pool of real per-row fraud flags
        (M, seq_len); each synthetic fraud window gets a mask drawn from it, so the number and
        position of fraud rows per window follow the real data. Normal windows get all-zero flags.
        """
        if self.cond_dim != 1:
            raise ValueError("generate_balanced needs a conditional model with cond_dim == 1")
        if self.step_cond:
            if fraud_masks is None or len(fraud_masks) == 0:
                raise ValueError("a step-conditioned model needs fraud_masks (real per-row fraud flags)")
            pool = np.asarray(fraud_masks, dtype=np.float32)
            rng = np.random.default_rng(seed)
            masks = pool[rng.integers(0, len(pool), size=n_fraud)]
            zeros = np.zeros((n_normal, self.seq_len), dtype=np.float32)
            x = np.concatenate([self.sample(n_normal, condition=zeros), self.sample(n_fraud, condition=masks)])
        else:
            x = np.concatenate([self.sample(n_normal, condition=0.0), self.sample(n_fraud, condition=1.0)])
        y = np.concatenate([np.zeros(n_normal, dtype=int), np.ones(n_fraud, dtype=int)])
        order = np.random.default_rng(seed).permutation(len(y))
        return x[order], y[order]

    # ---------------------------------------------------------------- diagnose
    @torch.no_grad()
    def diagnostics(self, data: np.ndarray, labels: Optional[np.ndarray] = None, n: int = 512) -> Dict[str, float]:
        """Latent spread and discriminator probabilities on a random subset of real data."""
        idx = np.random.default_rng(0).choice(len(data), size=min(n, len(data)), replace=False)
        x = torch.as_tensor(np.asarray(data, dtype=np.float32)[idx], device=self.device)
        cond = None
        if self.cond_dim > 0:
            if labels is None:
                cond = self._format_condition(None)
            elif self.step_cond:
                cond = self._format_condition(self._prep_labels(np.asarray(labels)[idx], len(idx)))
            else:
                cond = self._format_condition(np.asarray(labels)[idx])
        h = self.embedder(self._with_cond(x, cond))
        z = self._with_cond(self._sample_noise(len(idx)), cond)
        h_hat = self.supervisor(self.generator(z))
        d_real = torch.sigmoid(self.discriminator(self._with_cond(h, cond))).mean().item()
        d_fake = torch.sigmoid(self.discriminator(self._with_cond(h_hat, cond))).mean().item()
        return {
            "latent_std_real": h.std(dim=(0, 1)).mean().item(),
            "latent_std_fake": h_hat.std(dim=(0, 1)).mean().item(),
            "d_real_prob": d_real,
            "d_fake_prob": d_fake,
        }

    # -------------------------------------------------------------- save / load
    def _config(self) -> Dict[str, Union[int, float, None]]:
        return dict(
            feature_dim=self.feature_dim, seq_len=self.seq_len, hidden_dim=self.hidden_dim,
            num_layers=self.num_layers, cond_dim=self.cond_dim, step_cond=self.step_cond, lr=self.lr, gamma=self.gamma,
            w_s=self.w_s, w_v=self.w_v, grad_clip=self.grad_clip, d_threshold=self.d_threshold,
        )

    def save(self, path: str) -> None:
        """Save network weights and constructor settings (optimiser state is not saved)."""
        torch.save(
            {
                "config": self._config(),
                "state": {
                    "embedder": self.embedder.state_dict(),
                    "recovery": self.recovery.state_dict(),
                    "generator": self.generator.state_dict(),
                    "supervisor": self.supervisor.state_dict(),
                    "discriminator": self.discriminator.state_dict(),
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: Optional[torch.device] = None) -> "TimeGAN":
        device = device or get_device()
        ckpt = torch.load(path, map_location=device)
        model = cls(**ckpt["config"], device=device)
        for name, state in ckpt["state"].items():
            getattr(model, name).load_state_dict(state)
        return model
