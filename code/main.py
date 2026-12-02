"""Training, autoregressive rollout, evaluation, and checkpointing entry point.

Ties together data loading (utilize.py), neural closures (encoder.py),
the spherical FEM+SUPG solver (model.py, SUPG.py), and metrics (evaluation.py).
See docs/project-report.md (Section 2.2, 3.1 & 4.1) and docs/theory-cxb.md (Section 5).
"""

from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F

from encoder import features
from evaluation import H1Seminorm, L2Norm, ml_errors
from model import Model, d_t
from utilize import test_datasets, train_datasets

# One 3-hour frame per step. Change these to match the NetCDF files in datasets/.
TRAIN = (2022, 1, 2022, 4)
# Held-out month for evaluate(). None scores the end of the training series instead.
EVAL = None
EVAL_STEPS = 120
ROLLOUT_STEPS = 1  # Number of 3-hour autoregressive steps per training update
LOG_WINDOW = 50  # Sliding-window size for console metric averaging
SCORE_KEYS = ("l2", "h1", "rmse", "mae", "nmb", "r2")


def load_model(months, device, split="train"):
    """Load ERA5 wind and meteorology with EAC4 PM2.5 into a Model on device.

    PM2.5 is μg/m³, ssrd is W/m², and each frame is one 3-hour step.
    Frame t is the input and frame t+1 the target, so steps is frames - 1.
    """
    loader = train_datasets if split == "train" else test_datasets
    data = loader(*months)
    conc = data.pm2p5
    start_year, start_month, end_year, end_month = months
    print(
        f"{split} {start_year}-{start_month:02d} .. {end_year}-{end_month:02d}  "
        f"frames {conc.shape[0]}  steps {len(data)}  grid {tuple(conc.shape[1:])}  "
        f"pm2.5 [{float(conc.min()):.2f}, {float(conc.max()):.2f}] ug/m3",
        flush=True,
    )
    # Enable SUPG streamline stabilization to prevent ripples in high-wind regions.
    return Model(*data(), SUPG=True).to(device)


def scales(net):
    """Per-cell multipliers on the encoder outputs: source, removal, diffusivity."""
    return net.source.source_scale, net.source.lambda_scale, net.diffusivity.k_scale


def start_frames(net):
    """Number of frames that have ROLLOUT_STEPS observed frames after them."""
    return net.pm2p5.shape[0] - ROLLOUT_STEPS


def advance(net, conc, t):
    """One 3-hour step from conc with the wind and meteorology of frame t.

    The same update as Model.C_predict, which always starts from the observed
    frame t. A rollout starts its later steps from its own forecast.
    """
    u, v, wind, blh, t2m, d2m, ssrd, lsm = (
        net._frame(field, t)
        for field in (
            net.u,
            net.v,
            net.wind,
            net.blh,
            net.t2m,
            net.d2m,
            net.ssrd,
            net.lsm,
        )
    )
    K = net.diffusivity(blh, t2m, d2m, ssrd, wind, lsm)
    S = net.source(conc, blh, t2m, d2m, ssrd, wind, lsm)
    # Forward Euler: C^{n+1} = max(C^n + dt * (S + M^-1 * r), 0).
    return (
        conc + d_t * (S + net.residual_vector(conc, u, v, K, d_t) / net.mass)
    ).clamp_min(0)


def rollout(net, t):
    """Forecast frames t+1 .. t+ROLLOUT_STEPS from frame t, with the observed frames.

    Only frame t is observed. Each later step starts from the previous
    forecast. Both results are (ROLLOUT_STEPS, latitude, longitude).
    """
    conc = net._frame(net.pm2p5, t)
    preds = []
    for k in range(ROLLOUT_STEPS):
        conc = advance(net, conc, t + k)
        preds.append(conc)
    preds = torch.stack(preds)
    # Match target device/dtype to preds (CPU RAM -> GPU if training on CUDA).
    return preds, net.pm2p5[t + 1 : t + 1 + ROLLOUT_STEPS].to(preds)


def prediction_loss(pred, target, weight, net):
    """Area-weighted Smooth L1, plus a penalty that keeps the three scales >= 0.

    Smooth L1 is quadratic for errors under 1 μg/m³ and linear past that, so a
    smoke plume does not dominate the step. The area weight stops polar cells,
    which are small, from counting the same as equatorial cells. The data term
    is the mean over the forecast frames.

    A negative scale flips the sign of that field, so the penalty is the mean
    square of the negative part. It is zero as long as every scale stays >= 0.
    """
    error = F.smooth_l1_loss(pred, target, reduction="none", beta=1.0)
    negative = torch.cat([scale.reshape(-1) for scale in scales(net)]).clamp(max=0)
    penalty = negative.square().mean()
    return (error * weight).sum() / len(pred) + penalty, penalty


def scorer(net):
    """Return score(pred, target): L2, H1 seminorm, and area-weighted RMSE, MAE, NMB, R²."""
    l2, h1, ml = L2Norm(net), H1Seminorm(net), ml_errors(net)

    def score(pred, target):
        pred = pred.detach()
        return {
            "l2": l2.l2_error(pred, target),
            "h1": h1.h1_error(pred, target),
            **ml(pred, target),
        }

    return score


def format_scores(metrics):
    return (
        f"l2 {float(metrics['l2']):.6e}  "
        f"h1 {float(metrics['h1']):.6e}  "
        f"rmse {float(metrics['rmse']):.4f}  "
        f"mae {float(metrics['mae']):.4f}  "
        f"nmb {float(metrics['nmb']):.2f}%  "
        f"r2 {float(metrics['r2']):.4f}"
    )


@torch.no_grad()
def evaluate(net, label, tail=False):
    """Print mean scores over EVAL_STEPS start frames of the series in net.

    Each start frame is rolled out ROLLOUT_STEPS steps, and the last forecast
    is compared with the observed frame at that time. tail scores the last
    start frames instead of the first.
    """
    nstart = start_frames(net)
    steps = min(EVAL_STEPS, nstart)
    start = nstart - steps if tail else 0
    score = scorer(net)
    total = dict.fromkeys(SCORE_KEYS, 0.0)
    for t in range(start, start + steps):
        pred, target = rollout(net, t)
        for key, value in score(pred[-1], target[-1]).items():
            total[key] = total[key] + value
    mean = {key: value / steps for key, value in total.items()}
    print(
        f"{label}  steps {start}..{start + steps - 1}  {format_scores(mean)}",
        flush=True,
    )
    return mean


def rms(value):
    """Root-mean-square magnitude, clamped below at 1e-3 to avoid division by zero."""
    return value.float().pow(2).mean().sqrt().clamp_min(1e-3)


@torch.no_grad()
def learning_rates(net):
    """Pick source, lambda, and K scale step sizes from the first frame.

    Adam's first update is about one learning rate. These caps keep a single
    step from moving concentration or K by more than a few percent.
    """
    src = net.source
    x = features(
        net.blh[0], net.t2m[0], net.d2m[0], net.ssrd[0], net.wind[0], net.lsm
    ).to(src.encoder[0].weight)
    y_L, y_lam = src.encoder(x).unbind(-1)
    y_K = net.diffusivity.encoder(x).squeeze(-1)
    # Derivative of softplus(-4) and sigmoid(-4) both use opened = sigmoid(-4);
    # for sigmoid, d/dz sigmoid(z) = sigmoid(z) * (1 - sigmoid(z)).
    opened = torch.sigmoid(y_L.new_tensor(-src.raw_bias))
    lam_sens = (
        net.pm2p5[0].to(y_lam) * src.max_removal * opened * (1.0 - opened) * y_lam
    )
    return (
        min(0.05 / float(rms(opened * y_L)), 1e-2),
        min(0.05 / float(rms(lam_sens)), 1e-2),
        min(0.01 / float(rms(y_K)), 1e-3),
    )


def train(net, opt):
    """Stream chronologically through start frames, updating scales and MLPs."""
    nstart = start_frames(net)

    # Cell area divided by the surface area of the Earth. Sums to 1.
    weight = net.mass / net.mass.sum()
    params = [p for group in opt.param_groups for p in group["params"]]
    score = scorer(net)

    # deque(maxlen=LOG_WINDOW) keeps a fixed-size sliding window of recent steps.
    history = {key: deque(maxlen=LOG_WINDOW) for key in ("loss", "neg", *SCORE_KEYS)}

    for t in range(nstart):
        pred, target = rollout(net, t)
        loss, penalty = prediction_loss(pred, target, weight, net)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {t}")

        # set_to_none=True avoids zero-filling gradient buffers for slightly lower overhead.
        opt.zero_grad(set_to_none=True)
        loss.backward()

        # Cap total L2 gradient norm at 1.0 to stabilize sharp plume spikes.
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        # The loss covers every forecast frame. The scores are for the last one.
        scores = score(pred[-1], target[-1])
        for key, value in {"loss": loss, "neg": penalty, **scores}.items():
            history[key].append(float(value.detach()))

        if t % LOG_WINDOW == 0 or t + 1 == nstart:
            mean = {key: sum(values) / len(values) for key, values in history.items()}
            print(
                f"step {t:4d}  loss {mean['loss']:.4f}  neg {mean['neg']:.4f}  "
                f"{format_scores(mean)}",
                flush=True,
            )


def main():
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_model(TRAIN, device)

    source_lr, lambda_lr, k_lr = learning_rates(net)
    encoders = [*net.source.encoder.parameters(), *net.diffusivity.encoder.parameters()]
    # Separate Adam param groups: per-cell scales get adaptive LRs, shared MLPs use 1e-5.
    opt = torch.optim.Adam(
        [
            *(
                {"params": [scale], "lr": lr}
                for scale, lr in zip(scales(net), (source_lr, lambda_lr, k_lr))
            ),
            {"params": encoders, "lr": 1e-5},
        ]
    )
    print(
        f"device {device}  width {net.source.encoder[0].out_features}  "
        f"steps {start_frames(net)}  rollout {ROLLOUT_STEPS}  "
        f"source_lr {source_lr:.3e}  lambda_lr {lambda_lr:.3e}  k_lr {k_lr:.3e}",
        flush=True,
    )

    train(net, opt)
    changed = zip(("source", "lambda", "K"), scales(net))
    print(
        "updated "
        + "  ".join(f"{name} {int((s != 0).sum())}/{s.numel()}" for name, s in changed),
        flush=True,
    )

    if EVAL is None:
        evaluate(net, "eval train-tail", tail=True)
    else:
        held_out = load_model(EVAL, device, split="eval")
        held_out.load_state_dict(net.state_dict())
        evaluate(held_out, "eval held-out")

    ckpt = Path(__file__).with_name("checkpoint.pt")
    torch.save({"model": net.state_dict(), "months": TRAIN}, ckpt)
    print(f"saved {ckpt}", flush=True)
    return net


if __name__ == "__main__":
    main()
