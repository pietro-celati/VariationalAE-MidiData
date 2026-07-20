from pathlib import Path

import pretty_midi


MIDI_FILE = Path("data/raw/sunday.mid")

midi = pretty_midi.PrettyMIDI(str(MIDI_FILE))

print("========== FILE ==========")

print("Nome:", MIDI_FILE.name)

print("Durata:", round(midi.get_end_time(), 2), "secondi")

print("Numero strumenti:", len(midi.instruments))

print("\n========== STRUMENTI ==========")

for index, instrument in enumerate(midi.instruments):
    name = pretty_midi.program_to_instrument_name(instrument.program)

    print("\nStrumento", index)
    print("Nome:", name)
    print("Program:", instrument.program)
    print("Is drum:", instrument.is_drum)
    print("Numero note:", len(instrument.notes))
    if len(instrument.notes) > 0:
        pitches = [note.pitch for note in instrument.notes]
        velocities = [note.velocity for note in instrument.notes]

        print("Pitch minimo:", min(pitches))
        print("Pitch massimo:", max(pitches))
        print("Velocity media:", round(sum(velocities) / len(velocities), 2))
    else:
        print("Nessuna nota")

