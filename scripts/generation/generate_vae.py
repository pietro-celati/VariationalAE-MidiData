from pathlib import Path

import torch

from midi_vae.vae_model import MidiVAE
from midi_vae.midi_conversion import dense_tensor_to_midi


# ============================================================
# CONFIGURAZIONE
# ============================================================

MODEL_PATH = "checkpoints/best_vae.pth"

OUTPUT_DIR = Path("output/generated")

NUM_SAMPLES = 5

# Ogni campione corrisponde a una finestra da 10 secondi.
RANDOM_SEED = 42

# 1.0 significa campionamento standard dal prior N(0, I).
LATENT_TEMPERATURE = 1.0


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = device.type == "cuda"

print("Device:", device)
print("Mixed precision:", USE_AMP)


# ============================================================
# SEED
# ============================================================

torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# CHECKPOINT
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False,
)


model_config = checkpoint["model_config"]
threshold = checkpoint["threshold"]


print()
print("Configurazione modello:")
print(model_config)

print("Threshold validation:", threshold)
print("Numero campioni:", NUM_SAMPLES)
print("Temperatura latent:", LATENT_TEMPERATURE)


# ============================================================
# MODELLO
# ============================================================

model = MidiVAE(
    **model_config
).to(device)


model.load_state_dict(
    checkpoint["model_state"]
)


model.eval()


# ============================================================
# CAMPIONAMENTO DAL PRIOR
# ============================================================

latent_size = model_config["latent_size"]


z = torch.randn(
    NUM_SAMPLES,
    latent_size,
    device=device,
)


z = z * LATENT_TEMPERATURE


print()
print("Shape z:", z.shape)
print("Media z:", z.mean().item())
print("Std z:", z.std().item())


# ============================================================
# DECODIFICA
# ============================================================

with torch.no_grad():

    with torch.autocast(
        device_type=device.type,
        enabled=USE_AMP,
    ):

        note_logits, velocity = model.decode(z)


presence_probability = torch.sigmoid(
    note_logits
)


presence_probability = (
    presence_probability
    .float()
    .cpu()
)

velocity = (
    velocity
    .float()
    .cpu()
)


print()
print(
    "Shape presence:",
    presence_probability.shape,
)

print(
    "Shape velocity:",
    velocity.shape,
)


# ============================================================
# CONVERSIONE DEI CAMPIONI IN MIDI
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


for sample_index in range(NUM_SAMPLES):

    sample_presence = presence_probability[
        sample_index
    ]

    sample_velocity = velocity[
        sample_index
    ]


    predicted_notes = (
        sample_presence > threshold
    ).sum().item()


    mean_presence = (
        sample_presence.mean().item()
    )

    max_presence = (
        sample_presence.max().item()
    )


    output_path = OUTPUT_DIR / (
        f"vae_generated_"
        f"{sample_index + 1:02d}.mid"
    )


    print()
    print("-" * 60)

    print(
        f"Campione {sample_index + 1}"
    )

    print(
        "Celle sopra threshold:",
        predicted_notes,
    )

    print(
        "Presence media:",
        mean_presence,
    )

    print(
        "Presence massima:",
        max_presence,
    )


    dense_tensor_to_midi(
        presence_probability=sample_presence,
        velocity=sample_velocity,
        output_path=str(output_path),
        threshold=threshold,
    )


    print(
        "Output:",
        output_path,
    )


print()
print("=" * 80)
print("GENERAZIONE COMPLETATA")
print("=" * 80)