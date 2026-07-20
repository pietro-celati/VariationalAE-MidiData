import os

import numpy as np
import pretty_midi

from midi_vae.config import BASELINE_REPRESENTATION


def reduce_channel(channel):
    if channel == 128:
        return BASELINE_REPRESENTATION.drum_channel

    return channel // 8


def preprocess_midi(midi_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    midi = pretty_midi.PrettyMIDI(midi_path)

    duration = midi.get_end_time()
    num_frames = int(
        np.ceil(duration * BASELINE_REPRESENTATION.fs)
    )
    num_windows = (
        num_frames // BASELINE_REPRESENTATION.window_frames
    )

    windows_events = [dict() for _ in range(num_windows)]

    collisions = 0

    for instrument in midi.instruments:
        if instrument.is_drum:
            channel = 128
        else:
            channel = instrument.program

        reduced_channel = reduce_channel(channel)

        for note in instrument.notes:
            pitch = note.pitch
            velocity = note.velocity / 127.0

            start_frame = int(
                np.floor(note.start * BASELINE_REPRESENTATION.fs)
            )
            end_frame = int(
                np.ceil(note.end * BASELINE_REPRESENTATION.fs)
            )

            for frame in range(start_frame, end_frame):
                window_id = (
                    frame // BASELINE_REPRESENTATION.window_frames
                )

                if window_id >= num_windows:
                    continue

                local_time = (
                    frame % BASELINE_REPRESENTATION.window_frames
                )

                key = (reduced_channel, pitch, local_time)

                if key in windows_events[window_id]:
                    collisions += 1
                    old_velocity = windows_events[window_id][key]
                    windows_events[window_id][key] = max(
                        old_velocity,
                        velocity,
                    )
                else:
                    windows_events[window_id][key] = velocity

    total_events = 0

    for window_id, events in enumerate(windows_events):
        if len(events) == 0:
            window_array = np.zeros((0, 4), dtype=np.float32)
        else:
            window_array = np.array(
                [
                    [channel, pitch, local_time, velocity]
                    for (
                        channel,
                        pitch,
                        local_time,
                    ), velocity in events.items()
                ],
                dtype=np.float32,
            )

        total_events += len(window_array)

        output_path = os.path.join(
            output_dir,
            f"window_{window_id:04d}.npy",
        )

        np.save(output_path, window_array)

    return {
        "duration": duration,
        "num_frames": num_frames,
        "num_windows": num_windows,
        "collisions": collisions,
        "total_events": total_events,
    }


def sparse_window_to_dense(events):
    window = np.zeros(
        (
            BASELINE_REPRESENTATION.num_channels,
            BASELINE_REPRESENTATION.num_pitches,
            BASELINE_REPRESENTATION.window_frames,
        ),
        dtype=np.float32,
    )

    if len(events) > 0:
        channels = events[:, 0].astype(np.int64)
        pitches = events[:, 1].astype(np.int64)
        times = events[:, 2].astype(np.int64)
        velocities = events[:, 3].astype(np.float32)

        window[channels, pitches, times] = velocities

    return window