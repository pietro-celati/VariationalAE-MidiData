from pathlib import Path

import torch

from midi_vae.vae_model import MidiVAE
from midi_vae.midi_conversion import dense_tensor_to_midi


CHECKPOINTS = {
    "vae": "checkpoints/best_vae.pth",
    "vae_prior": "checkpoints/best_vae_prior.pth",
}

OUTPUT_DIR = Path("output/prior_comparison")

NUM_SAMPLES = 5

THRESHOLDS = [
    0.10,
    0.20,
    0.30,
    0.35,
]

RANDOM_SEED = 42


device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LATENT FISSI
# ============================================================

generator = torch.Generator(
    device=device
)

generator.manual_seed(
    RANDOM_SEED
)


# Usiamo gli stessi z per entrambi i checkpoint.
# Così il confronto è corretto.
reference_checkpoint = torch.load(
    CHECKPOINTS["vae"],
    map_location=device,
    weights_only=False,
)

latent_size = reference_checkpoint[
    "model_config"
]["latent_size"]


z_samples = torch.randn(
    NUM_SAMPLES,
    latent_size,
    generator=generator,
    device=device,
)


print("Shape latent:", z_samples.shape)


# ============================================================
# GENERAZIONE PER OGNI CHECKPOINT
# ============================================================

for checkpoint_name, checkpoint_path in (
    CHECKPOINTS.items()
):

    print()
    print("=" * 80)
    print("Checkpoint:", checkpoint_name)
    print("Path:", checkpoint_path)
    print("=" * 80)


    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )


    model_config = checkpoint[
        "model_config"
    ]


    model = MidiVAE(
        **model_config
    ).to(device)


    model.load_state_dict(
        checkpoint["model_state"]
    )


    model.eval()


    with torch.no_grad():

        note_logits, velocity = model.decode(
            z_samples
        )

        presence_probability = torch.sigmoid(
            note_logits
        )


    print(
        "Presence max:",
        presence_probability.max().item(),
    )

    print(
        "Presence mean:",
        presence_probability.mean().item(),
    )


    checkpoint_output_dir = (
        OUTPUT_DIR / checkpoint_name
    )

    checkpoint_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    for sample_index in range(
        NUM_SAMPLES
    ):

        sample_presence = (
            presence_probability[
                sample_index
            ].cpu()
        )

        sample_velocity = (
            velocity[
                sample_index
            ].cpu()
        )


        for threshold in THRESHOLDS:

            active_cells = (
                sample_presence > threshold
            ).sum().item()


            print(
                f"{checkpoint_name} | "
                f"sample={sample_index} | "
                f"threshold={threshold:.2f} | "
                f"active_cells={active_cells}"
            )


            output_path = (
                checkpoint_output_dir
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