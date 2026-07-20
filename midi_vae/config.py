from dataclasses import dataclass


@dataclass(frozen=True)
class RepresentationConfig:
    """Configuration of the tensor representation used for MIDI data."""

    fs: int
    window_seconds: int
    num_channels: int
    num_pitches: int
    drum_channel: int

    def __post_init__(self) -> None:
        if self.fs <= 0:
            raise ValueError("fs must be greater than zero.")

        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be greater than zero.")

        if self.num_channels <= 0:
            raise ValueError("num_channels must be greater than zero.")

        if self.num_pitches <= 0:
            raise ValueError("num_pitches must be greater than zero.")

        if not 0 <= self.drum_channel < self.num_channels:
            raise ValueError(
                "drum_channel must be between 0 and num_channels - 1."
            )

    @property
    def window_frames(self) -> int:
        return self.fs * self.window_seconds


BASELINE_REPRESENTATION = RepresentationConfig(
    fs=20,
    window_seconds=10,
    num_channels=17,
    num_pitches=128,
    drum_channel=16,
)