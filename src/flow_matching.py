import torch


def sample_flow_matching_batch(x1):
    batch_size = x1.shape[0]
    device = x1.device
    x0 = torch.randn_like(x1)
    t = torch.rand(batch_size, device=device)
    t_image = t[:, None, None, None]
    xt = (1.0 - t_image) * x0 + t_image * x1
    target_velocity = x1 - x0

    return xt, t, target_velocity


def flow_matching_loss(model, x1):
    xt, t, target_velocity = sample_flow_matching_batch(x1)
    predicted_velocity = model(xt, t)
    loss = torch.mean((predicted_velocity - target_velocity) ** 2)

    return loss