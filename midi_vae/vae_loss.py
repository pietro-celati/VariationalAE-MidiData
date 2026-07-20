import torch


def kl_divergence(mu, logvar):
    kl = -0.5 * (
        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    kl = kl.mean()

    return kl