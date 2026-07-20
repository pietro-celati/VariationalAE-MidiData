import torch

from vae_model import MidiVAE


MODEL_PATH = "best_autoencoder.pth"


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# CARICAMENTO CHECKPOINT AUTOENCODER
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False,
)


model_config = checkpoint["model_config"]


print()
print("Configurazione modello:")
print(model_config)


# ============================================================
# CREAZIONE VAE
# ============================================================

vae = MidiVAE(
    **model_config
).to(device)


# ============================================================
# TRASFERIMENTO PESI AUTOENCODER
# ============================================================

vae.autoencoder.load_state_dict(
    checkpoint["model_state"]
)


print()
print("Pesi autoencoder caricati nel VAE.")


# ============================================================
# TEST FORWARD
# ============================================================

vae.eval()


x = torch.zeros(
    2,
    17,
    128,
    200,
    device=device,
)


with torch.no_grad():
    note_logits, velocity, mu, logvar = vae(x)


print()
print("Shape input:", x.shape)

print("Shape note logits:", note_logits.shape)
print("Shape velocity:", velocity.shape)

print("Shape mu:", mu.shape)
print("Shape logvar:", logvar.shape)


print()
print("Mu mean:", mu.mean().item())
print("Logvar mean:", logvar.mean().item())


print()
print("Test VAE completato.")