from pathlib import Path
import random

import pretty_midi


OUTPUT_DIR = Path(
    "output/random_baseline"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


RANDOM_SEED = 42

NUM_SAMPLES = 5

DURATION_SECONDS = 10.0

# Circa la densità dei sample empirici a threshold 0.20.
NOTES_PER_SAMPLE = [
    190,
    257,
    246,
    317,
    323,
]

# Usiamo strumenti simili come numero,
# ma scelti casualmente.
NUM_INSTRUMENTS = [
    12,
    10,
    9,
    13,
    10,
]


rng = random.Random(
    RANDOM_SEED
)


for sample_index in range(
    NUM_SAMPLES
):

    midi = pretty_midi.PrettyMIDI()


    instruments = []

    for _ in range(
        NUM_INSTRUMENTS[sample_index]
    ):

        program = rng.randint(
            0,
            127,
        )

        instrument = pretty_midi.Instrument(
            program=program,
            is_drum=False,
        )

        instruments.append(
            instrument
        )

        midi.instruments.append(
            instrument
        )


    for _ in range(
        NOTES_PER_SAMPLE[sample_index]
    ):

        instrument = rng.choice(
            instruments
        )

        pitch = rng.randint(
            36,
            96,
        )

        start = rng.uniform(
            0.0,
            DURATION_SECONDS - 0.05,
        )

        duration = rng.uniform(
            0.05,
            1.0,
        )

        end = min(
            start + duration,
            DURATION_SECONDS,
        )

        velocity = rng.randint(
            30,
            120,
        )


        note = pretty_midi.Note(
            velocity=velocity,
            pitch=pitch,
            start=start,
            end=end,
        )

        instrument.notes.append(
            note
        )


    output_path = (
        OUTPUT_DIR
        / f"random_sample_{sample_index:02d}.mid"
    )


    midi.write(
        str(output_path)
    )


    print(
        "File salvato:",
        output_path,
    )