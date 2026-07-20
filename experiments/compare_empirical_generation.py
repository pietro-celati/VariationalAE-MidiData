from pathlib import Path

import torch

from midi_vae.vae_model import MidiVAE
from midi_vae.midi_conversion import dense_tensor_to_midi


MODEL_PATH = "checkpoints/best_vae_prior.pth"
STATS_PATH = "checkpoints/empirical_prior_stats.pth"

OUTPUT_DIR = Path(
    "output/empirical_prior_comparison"
)

NUM_SAMPLES = 5

THRESHOLDS = [
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80
]

RANDOM_SEED = 42


device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


# ============================================================
# CARICAMENTO MODELLO
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False,
)

model_config = checkpoint["model_config"]

model = MidiVAE(
    **model_config
).to(device)

model.load_state_dict(
    checkpoint["model_state"]
)

model.eval()


# ============================================================
# CARICAMENTO STATISTICHE EMPIRICHE
# ============================================================

stats = torch.load(
    STATS_PATH,
    map_location=device,
    weights_only=False,
)

latent_mean = stats[
    "latent_mean"
].to(device)

mu_std = stats[
    "mu_std"
].to(device)

aggregated_z_std = stats[
    "aggregated_z_std"
].to(device)


print(
    "latent_mean shape:",
    latent_mean.shape,
)

print(
    "mu_std shape:",
    mu_std.shape,
)

print(
    "aggregated_z_std shape:",
    aggregated_z_std.shape,
)


# ============================================================
# STESSO RUMORE PER TUTTI I METODI
# ============================================================

generator = torch.Generator(
    device=device
)

generator.manual_seed(
    RANDOM_SEED
)

epsilon = torch.randn(
    NUM_SAMPLES,
    model_config["latent_size"],
    generator=generator,
    device=device,
)


latent_samples = {
    "standard": epsilon,

    "empirical_mu": (
        latent_mean.unsqueeze(0)
        + mu_std.unsqueeze(0) * epsilon
    ),

    "empirical_aggregated": (
        latent_mean.unsqueeze(0)
        + aggregated_z_std.unsqueeze(0)
        * epsilon
    ),
}


# ============================================================
# GENERAZIONE
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


for method_name, z_samples in (
    latent_samples.items()
):

    print()
    print("=" * 80)
    print("Metodo:", method_name)
    print("=" * 80)


    with torch.no_grad():

        note_logits, velocity = (
            model.decode(z_samples)
        )

        presence = torch.sigmoid(
            note_logits
        )


    print(
        "Presence max:",
        presence.max().item(),
    )

    print(
        "Presence mean:",
        presence.mean().item(),
    )


    method_dir = (
        OUTPUT_DIR / method_name
    )

    method_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    for sample_index in range(
        NUM_SAMPLES
    ):

        sample_presence = (
            presence[sample_index].cpu()
        )

        sample_velocity = (
            velocity[sample_index].cpu()
        )


        for threshold in THRESHOLDS:

            active_cells = (
                sample_presence > threshold
            ).sum().item()


            print(
                f"{method_name} | "
                f"sample={sample_index} | "
                f"thr={threshold:.2f} | "
                f"active_cells={active_cells}"
            )


            output_path = (
                method_dir
                / (
                    f"sample_{sample_index:02d}"
                    f"_thr_{threshold:.2f}.mid"
                )
            )


            dense_tensor_to_midi(
                presence_probability=(
                    sample_presence
                ),
                velocity=sample_velocity,
                output_path=str(
                    output_path
                ),
                threshold=threshold,
            )


print()
print("Generazione completata.")
print("Output:", OUTPUT_DIR)