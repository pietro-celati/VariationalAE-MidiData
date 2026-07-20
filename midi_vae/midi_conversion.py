import numpy as np
import pretty_midi
import torch

from midi_vae.config import BASELINE_REPRESENTATION

MAX_GAP_FRAMES = 0


# Programma MIDI rappresentativo
# scelto per ciascuna delle 16 famiglie General MIDI.
FAMILY_PROGRAMS = [
    0,    # Piano
    8,    # Chromatic Percussion
    16,   # Organ
    24,   # Guitar
    32,   # Bass
    40,   # Strings
    48,   # Ensemble
    56,   # Brass
    64,   # Reed
    72,   # Pipe
    80,   # Synth Lead
    88,   # Synth Pad
    96,   # Synth Effects
    104,  # Ethnic
    112,  # Percussive
    120,  # Sound Effects
]


def find_note_runs(active_frames, max_gap_frames=1):
    runs = []

    start = None
    last_active = None

    for frame, is_active in enumerate(active_frames):
        if is_active:
            if start is None:
                start = frame

            last_active = frame

        elif start is not None:
            gap_size = frame - last_active

            if gap_size > max_gap_frames:
                runs.append((start, last_active + 1))
                start = None
                last_active = None

    if start is not None:
        runs.append((start, last_active + 1))

    return runs


def dense_tensor_to_midi(
    presence_probability,
    velocity,
    output_path,
    threshold,
):
    if isinstance(presence_probability, torch.Tensor):
        presence_probability = (
            presence_probability.detach().cpu().numpy()
        )

    if isinstance(velocity, torch.Tensor):
        velocity = velocity.detach().cpu().numpy()

    if presence_probability.shape != velocity.shape:
        raise ValueError(
            "Presence e velocity devono avere la stessa shape."
        )

    if (
        presence_probability.shape[0]
        != BASELINE_REPRESENTATION.num_channels
    ):
        raise ValueError(
            f"Attesi {BASELINE_REPRESENTATION.num_channels} canali, "
            f"ricevuti {presence_probability.shape[0]}."
        )

    midi = pretty_midi.PrettyMIDI()

    total_notes = 0

    for channel in range(BASELINE_REPRESENTATION.num_channels):
        is_drum = (
            channel == BASELINE_REPRESENTATION.drum_channel
        )

        if is_drum:
            program = 0
        else:
            program = FAMILY_PROGRAMS[channel]

        instrument = pretty_midi.Instrument(
            program=program,
            is_drum=is_drum,
        )

        for pitch in range(BASELINE_REPRESENTATION.num_pitches):
            probabilities = presence_probability[
                channel,
                pitch,
                :,
            ]

            active_frames = probabilities > threshold

            note_runs = find_note_runs(
                active_frames,
                max_gap_frames=MAX_GAP_FRAMES,
            )

            for start_frame, end_frame in note_runs:
                run_velocities = velocity[
                    channel,
                    pitch,
                    start_frame:end_frame,
                ]

                mean_velocity = float(
                    np.mean(run_velocities)
                )

                midi_velocity = int(
                    round(mean_velocity * 127)
                )

                midi_velocity = max(
                    1,
                    min(127, midi_velocity),
                )

                start_seconds = (
                    start_frame
                    / BASELINE_REPRESENTATION.fs
                )

                end_seconds = (
                    end_frame
                    / BASELINE_REPRESENTATION.fs
                )

                note = pretty_midi.Note(
                    velocity=midi_velocity,
                    pitch=pitch,
                    start=start_seconds,
                    end=end_seconds,
                )

                instrument.notes.append(note)

                total_notes += 1

        if instrument.notes:
            midi.instruments.append(instrument)

    midi.write(output_path)

    print("Note MIDI create:", total_notes)
    print("Strumenti creati:", len(midi.instruments))
    print("File salvato in:", output_path)