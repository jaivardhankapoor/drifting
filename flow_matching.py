"""Conditional OT flow matching: loss computation + Euler ODE sampler.

Path:   x_t = (1 - t) * noise + t * data
Target: v = data - noise
Loss:   ||model(x_t, t, class) - v||^2
"""

import torch
import torch.nn.functional as F


def flow_matching_loss(model, x_data, class_labels):
    """One-step flow matching loss.

    Args:
        model:  DiT model that takes (x, class_labels, t) -> velocity
        x_data: (B, 3, 32, 32) real images
        class_labels: (B,) int class indices

    Returns:
        scalar loss
    """
    B = x_data.shape[0]
    device = x_data.device

    noise = torch.randn_like(x_data)
    t = torch.rand(B, device=device)

    # interpolate: x_t = (1-t)*noise + t*data
    t_expand = t[:, None, None, None]
    x_t = (1 - t_expand) * noise + t_expand * x_data

    # target velocity: data - noise
    v_target = x_data - noise

    # predict
    v_pred = model(x_t, class_labels, t=t)

    return F.mse_loss(v_pred, v_target)


@torch.no_grad()
def euler_sample(model, class_labels, n_steps=50, image_shape=(3, 32, 32)):
    """Generate images via Euler ODE integration.

    x_0 = noise, x_1 = data
    dx/dt = model(x_t, class, t)

    Args:
        model: DiT model
        class_labels: (B,) int class indices
        n_steps: number of Euler steps (NFE)
        image_shape: (C, H, W)

    Returns:
        (B, C, H, W) generated images
    """
    B = class_labels.shape[0]
    device = class_labels.device

    x = torch.randn(B, *image_shape, device=device)
    dt = 1.0 / n_steps
    ts = torch.linspace(0, 1 - dt, n_steps, device=device)

    for t_val in ts:
        t = torch.full((B,), t_val, device=device)
        v = model(x, class_labels, t=t)
        x = x + v * dt

    return x


if __name__ == "__main__":
    from model import DiT

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DiT().to(device)

    # test interpolation properties
    print("--- test: interpolation ---")
    data = torch.randn(4, 3, 32, 32, device=device)
    noise = torch.randn(4, 3, 32, 32, device=device)
    t0 = torch.zeros(4, device=device)
    t1 = torch.ones(4, device=device)

    x_at_0 = (1 - t0[:, None, None, None]) * noise + t0[:, None, None, None] * data
    x_at_1 = (1 - t1[:, None, None, None]) * noise + t1[:, None, None, None] * data
    print(f"  x(t=0) == noise: {torch.allclose(x_at_0, noise)}")
    print(f"  x(t=1) == data:  {torch.allclose(x_at_1, data)}")

    # test loss computation
    print("\n--- test: flow_matching_loss ---")
    labels = torch.randint(0, 10, (4,), device=device)
    loss = flow_matching_loss(model, data, labels)
    print(f"  loss: {loss.item():.4f}")

    # test euler sampling
    print("\n--- test: euler_sample ---")
    for nfe in [1, 10, 50]:
        samples = euler_sample(model, labels, n_steps=nfe)
        print(
            f"  nfe={nfe}: shape={samples.shape}, range=[{samples.min():.2f}, {samples.max():.2f}]"
        )
