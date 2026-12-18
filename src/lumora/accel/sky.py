"""Dense sky operations. Keep robust sample rejection and reports on CPU."""

from lumora.accel.photo import photo_device
from lumora.accel.stack import torch_name


def attempt(device, operation, *args):
    backend = photo_device(device)
    if backend == "cpu":
        return None
    import torch

    try:
        return operation(torch_name(backend), *args)
    except torch.OutOfMemoryError:
        return None


def polynomial(dev, h, w, degree, coefficients):
    import torch

    # Separate x and y powers avoid the full H x W x terms design matrix.
    dtype = torch.float32 if dev == "mps" else torch.float64
    x = torch.arange(w, dtype=dtype, device=dev) / w
    y = torch.arange(h, dtype=dtype, device=dev) / h
    c = torch.as_tensor(coefficients, dtype=dtype, device=dev)
    out = torch.zeros((h, w, 3), dtype=dtype, device=dev)
    k = 0
    for i in range(degree + 1):
        column = torch.zeros((h, 3), dtype=dtype, device=dev)
        for j in range(degree + 1 - i):
            column += y[:, None].pow(j) * c[k]
            k += 1
        out.addcmul_(column[:, None], x[None, :, None].pow(i))
    return out.float().cpu().numpy()


def correct(dev, img, surf, pedestal, strength, v, loss, weight):
    import torch

    x = torch.as_tensor(img, device=dev)
    field = torch.as_tensor(v, device=dev)[..., None]
    w = torch.as_tensor(weight, device=dev)
    corr = (torch.as_tensor(surf, device=dev) - torch.as_tensor(pedestal, device=dev)) * strength
    flat = (x / field - corr).clamp_min_(0)
    if loss > 0 and strength < 1:
        flat *= field.pow(1 - strength)
    out = torch.where(w > 0, flat * w + x * (1 - w), x)
    return out.float().cpu().numpy(), torch.where(w > 0, corr, 0).float().cpu().numpy()


def colour(dev, img, up, strength, ratios):
    import torch

    signal = torch.as_tensor(up, device=dev) * strength
    add = signal[..., None] * torch.as_tensor(ratios, device=dev)
    out = torch.as_tensor(img, device=dev) + add
    return out.float().cpu().numpy(), add.float().cpu().numpy()


def diffuse(dev, layer, kernels, faded):
    import torch
    import torch.nn.functional as fn

    def blur(x, kernel):
        radius = len(kernel) // 2
        filt = torch.as_tensor(kernel, device=dev).view(1, 1, -1, 1)
        x = fn.conv2d(fn.pad(x, (radius, radius, 0, 0), "reflect"), filt.transpose(2, 3))
        return fn.conv2d(fn.pad(x, (0, 0, radius, radius), "reflect"), filt)

    if min(layer.shape[:2]) <= len(kernels[-1][1]) // 2:
        return None
    x = torch.as_tensor(layer, device=dev).permute(2, 0, 1).unsqueeze(1).contiguous()
    out = torch.zeros_like(x)
    for weight, kernel in kernels:
        out.add_(blur(x, kernel), alpha=weight)
    if faded is not None:
        y = torch.as_tensor(faded, device=dev).permute(2, 0, 1).unsqueeze(1).contiguous()
        out.add_(blur(y, kernels[-1][1]))
    return out[:, 0].permute(1, 2, 0).contiguous().cpu().numpy()
