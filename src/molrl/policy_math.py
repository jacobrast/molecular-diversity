"""Numerically stable advantage normalization shared by finite and token PPO."""


def normalization_parts(values, dim=None, epsilon=1e-6):
    anchor=values.reshape(-1)[0] if dim is None else values.select(dim,0).unsqueeze(dim)
    shifted=values-anchor
    center=shifted.mean(dim=dim,keepdim=dim is not None)
    centered=shifted-center
    scale=centered.square().mean(dim=dim,keepdim=dim is not None).sqrt().clamp_min(epsilon)
    return anchor,center,scale


def standardize(values, dim=None):
    anchor,center,scale=normalization_parts(values,dim)
    return (values-anchor-center)/scale
