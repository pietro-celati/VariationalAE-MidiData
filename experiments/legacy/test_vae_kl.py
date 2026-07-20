import torch

from vae_model import MidiVAE
from vae_loss import kl_divergence


MODEL_PATH = "best_autoencoder.pth"


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# CARICAMENTO CHECKPOINT AE
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False,
)


model_config = checkpoint["model_config"]


# ============================================================
# CREAZIONE VAE + TRASFERIMENTO PESI
# ============================================================

vae = MidiVAE(
    **model_config
).to(device)


vae.autoencoder.load_state_dict(
    checkpoint["model_state"]
)


vae.eval()


# ============================================================
# INPUT DI TEST
# ============================================================

x = torch.zeros(
    8,
    17,
    128,
    200,
    device=device,
)


# ============================================================
# CALCOLO KL
# ============================================================

with torch.no_grad():
    mu, logvar = vae.encode(x)

    kl = kl_divergence(
        mu,
        logvar,
    )


print()
print("Mu mean:", mu.mean().item())
print("Mu std:", mu.std().item())

print()

print("Logvar mean:", logvar.mean().item())
print("Logvar std:", logvar.std().item())

print()

print("KL divergence:", kl.item())