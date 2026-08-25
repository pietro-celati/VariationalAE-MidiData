import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pretty_midi


INPUT_DIR = Path("output/empirical_prior_comparison")
RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

OUTPUT_JSON = RESULTS_DIR / "generation_analysis.json"
OUTPUT_FIGURE = FIGURES_DIR / "generation_note_count_vs_threshold.png"

METHODS = [
    "standard",
    "empirical_mu",
    "empirical_aggregated",
]


def count_midi_notes(midi_path):
    midi = pretty_midi.PrettyMIDI(str(midi_path))

    return sum(
        len(instrument.notes)
        for instrument in midi.instruments
    )


def extract_threshold(filename):
    match = re.search(
        r"_thr_([0-9.]+)\.mid$",
        filename,
    )

    if match is None:
        raise ValueError(
            f"Impossibile estrarre threshold da {filename}"
        )

    return float(match.group(1))


def analyze_method(method):
    method_dir = INPUT_DIR / method

    if not method_dir.exists():
        raise FileNotFoundError(
            f"Cartella non trovata: {method_dir}"
        )

    threshold_notes = {}

    midi_files = sorted(method_dir.glob("*.mid"))

    for midi_path in midi_files:
        threshold = extract_threshold(midi_path.name)

        num_notes = count_midi_notes(midi_path)

        threshold_notes.setdefault(
            threshold,
            [],
        ).append(num_notes)

    results = {}

    for threshold in sorted(threshold_notes):
        note_counts = threshold_notes[threshold]

        results[f"{threshold:.2f}"] = {
            "num_samples": len(note_counts),
            "note_counts": note_counts,
            "mean_notes": float(np.mean(note_counts)),
            "std_notes": float(np.std(note_counts)),
            "min_notes": int(np.min(note_counts)),
            "max_notes": int(np.max(note_counts)),
        }

    return results


def main():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = {}

    for method in METHODS:
        print("=" * 70)
        print(method)
        print("=" * 70)

        method_results = analyze_method(method)
        all_results[method] = method_results

        for threshold, stats in method_results.items():
            print(
                f"thr={threshold} | "
                f"mean_notes={stats['mean_notes']:.1f} | "
                f"std={stats['std_notes']:.1f} | "
                f"range=[{stats['min_notes']}, "
                f"{stats['max_notes']}]"
            )

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            all_results,
            file,
            indent=2,
        )

    print()
    print("Statistiche salvate in:")
    print(OUTPUT_JSON)

    plt.figure(figsize=(9, 6))

    for method in METHODS:
        method_results = all_results[method]

        thresholds = np.array(
            [
                float(threshold)
                for threshold in method_results
            ]
        )

        means = np.array(
            [
                method_results[threshold]["mean_notes"]
                for threshold in method_results
            ]
        )

        stds = np.array(
            [
                method_results[threshold]["std_notes"]
                for threshold in method_results
            ]
        )

        plt.plot(
            thresholds,
            means,
            marker="o",
            label=method,
        )

        plt.fill_between(
            thresholds,
            means - stds,
            means + stds,
            alpha=0.15,
        )

    plt.xlabel("Presence threshold")
    plt.ylabel("Mean number of generated MIDI notes")
    plt.title(
        "Generated note activity across latent sampling methods"
    )

    plt.grid(
        True,
        alpha=0.3,
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_FIGURE,
        dpi=200,
    )

    plt.close()

    print()
    print("Grafico salvato in:")
    print(OUTPUT_FIGURE)


if __name__ == "__main__":
    main()
