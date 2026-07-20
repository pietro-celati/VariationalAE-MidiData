import torch
import torch.nn as nn


class MidiAutoencoder(nn.Module):
    """
    Convolutional autoencoder for fixed-length MIDI windows.

    Each input sample is represented as a dense tensor with shape:

        [17 instrument channels, 128 MIDI pitches, 200 time frames]

    The encoder compresses the input into a latent vector. The decoder then
    reconstructs it through two separate output heads:

    - note_head: predicts note-presence logits;
    - velocity_head: predicts normalized note velocities in [0, 1].

    The number of convolutional downsampling layers, latent dimensionality,
    kernel size, batch normalization, and dropout can be configured when the
    model is instantiated.
    """

    def __init__(
        self,
        latent_size=512,
        base_channels=32,
        num_downsampling_layers=4,
        kernel_size=3,
        use_batch_norm=False,
        dropout=0.0,
    ):
        """
        Initialize the convolutional autoencoder.

        Parameters
        ----------
        latent_size:
            Number of values in the latent representation.

        base_channels:
            Number of output channels produced by the first convolutional
            layer. The following layers progressively double this value.

        num_downsampling_layers:
            Number of convolutional layers used to reduce the spatial
            dimensions of the MIDI tensor. Only 3 or 4 layers are supported.

        kernel_size:
            Size of the convolutional kernels. Only 3 or 5 are supported.

        use_batch_norm:
            If True, add batch-normalization layers after convolutions.

        dropout:
            Dropout probability applied to the latent representation.
        """
        super().__init__()

        # Fixed shape of every preprocessed MIDI window:
        #
        # 17 channels:
        #     16 General MIDI instrument families + 1 drum channel
        #
        # 128 pitches:
        #     all possible MIDI pitch values
        #
        # 200 time frames:
        #     10 seconds sampled at 20 frames per second
        self.input_channels = 17
        self.input_height = 128
        self.input_width = 200

        # Dimensionality of the compressed latent representation.
        self.latent_size = latent_size

        # The decoder architecture assumes either three or four
        # downsampling stages.
        if num_downsampling_layers not in (3, 4):
            raise ValueError(
                "num_downsampling_layers deve essere 3 oppure 4."
            )

        # Only the kernel sizes tested during model selection are supported.
        if kernel_size not in (3, 5):
            raise ValueError(
                "kernel_size deve essere 3 oppure 5."
            )

        # Using kernel_size // 2 approximately preserves the spatial size
        # before stride-based downsampling.
        padding = kernel_size // 2

        # ------------------------------------------------------------------
        # Convolutional encoder
        # ------------------------------------------------------------------

        # Build the sequence of encoder channel sizes.
        #
        # Example with:
        #     base_channels = 32
        #     num_downsampling_layers = 4
        #
        # Channel progression:
        #     17 -> 32 -> 64 -> 128 -> 256
        encoder_channels = [
            base_channels * (2 ** i)
            for i in range(num_downsampling_layers)
        ]

        encoder_layers = []
        in_channels = self.input_channels

        # Each convolution uses stride=2, so pitch and time dimensions
        # are progressively reduced while the number of feature channels
        # increases.
        for out_channels in encoder_channels:
            encoder_layers.append(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=2,
                    padding=padding,
                )
            )

            if use_batch_norm:
                encoder_layers.append(
                    nn.BatchNorm2d(out_channels)
                )

            encoder_layers.append(nn.ReLU())

            in_channels = out_channels

        # Feature extractor that transforms the MIDI tensor into a smaller
        # high-level convolutional representation.
        self.encoder_conv = nn.Sequential(*encoder_layers)

        # ------------------------------------------------------------------
        # Automatic computation of the encoded tensor shape
        # ------------------------------------------------------------------

        # The final convolutional shape depends on:
        #
        # - input dimensions;
        # - number of downsampling layers;
        # - kernel size;
        # - stride and padding.
        #
        # Instead of calculating this shape manually, a dummy tensor is passed
        # through the encoder once during initialization.
        #
        # torch.no_grad() avoids constructing a computational graph, since this
        # operation is used only to inspect tensor dimensions.
        with torch.no_grad():
            dummy_input = torch.zeros(
                1,
                self.input_channels,
                self.input_height,
                self.input_width,
            )

            dummy_encoded = self.encoder_conv(dummy_input)

        # Shape excluding the batch dimension.
        #
        # Example:
        #     [1, channels, height, width]
        # becomes:
        #     (channels, height, width)
        self.encoded_shape = tuple(dummy_encoded.shape[1:])

        # Number of scalar values contained in one encoded sample.
        # This is needed by the fully connected bottleneck.
        self.encoded_size = dummy_encoded[0].numel()

        # ------------------------------------------------------------------
        # Latent bottleneck
        # ------------------------------------------------------------------

        # Convert the convolutional representation into a one-dimensional
        # latent vector.
        self.encoder_linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.encoded_size, latent_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Map the latent vector back to the size required by the
        # convolutional decoder.
        self.decoder_linear = nn.Sequential(
            nn.Linear(latent_size, self.encoded_size),
            nn.ReLU(),
        )

        # ------------------------------------------------------------------
        # Convolutional decoder
        # ------------------------------------------------------------------

        # Reverse the encoder channel progression.
        #
        # The first encoder channel is excluded because the final upsampling
        # step is performed separately by the two output heads.
        #
        # Example:
        #     encoder_channels = [32, 64, 128, 256]
        #
        # decoder_channels becomes:
        #     [128, 64, 32]
        decoder_channels = list(
            reversed(encoder_channels[:-1])
        )

        decoder_layers = []

        # The decoder starts from the final encoder channel count.
        current_channels = encoder_channels[-1]

        # ConvTranspose2d layers progressively restore the original
        # pitch and time dimensions.
        for out_channels in decoder_channels:
            decoder_layers.append(
                nn.ConvTranspose2d(
                    in_channels=current_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=2,
                    padding=padding,
                    output_padding=1,
                )
            )

            if use_batch_norm:
                decoder_layers.append(
                    nn.BatchNorm2d(out_channels)
                )

            decoder_layers.append(nn.ReLU())

            current_channels = out_channels

        # Decoder shared by both output heads.
        self.decoder_base = nn.Sequential(*decoder_layers)

        # ------------------------------------------------------------------
        # Output heads
        # ------------------------------------------------------------------

        # Note-presence head.
        #
        # It returns raw logits rather than probabilities because the training
        # loss uses BCEWithLogitsLoss, which applies the sigmoid operation
        # internally in a numerically stable way.
        self.note_head = nn.ConvTranspose2d(
            in_channels=current_channels,
            out_channels=self.input_channels,
            kernel_size=kernel_size,
            stride=2,
            padding=padding,
            output_padding=1,
        )

        # Velocity head.
        #
        # Velocity values were normalized during preprocessing, so the sigmoid
        # constrains every prediction to the interval [0, 1].
        self.velocity_head = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=current_channels,
                out_channels=self.input_channels,
                kernel_size=kernel_size,
                stride=2,
                padding=padding,
                output_padding=1,
            ),
            nn.Sigmoid(),
        )

    def encode(self, x):
        """
        Encode a batch of MIDI windows into latent vectors.

        Parameters
        ----------
        x:
            Tensor with shape:

                [batch_size, 17, 128, 200]

        Returns
        -------
        z:
            Latent tensor with shape:

                [batch_size, latent_size]
        """

        # Extract convolutional features.
        h = self.encoder_conv(x)

        # Flatten and compress them into the latent representation.
        z = self.encoder_linear(h)

        return z

    def decode(self, z):
        """
        Decode latent vectors into note-presence and velocity predictions.

        Parameters
        ----------
        z:
            Latent tensor with shape:

                [batch_size, latent_size]

        Returns
        -------
        note_logits:
            Raw note-presence logits with shape:

                [batch_size, 17, 128, 200]

        velocity:
            Normalized velocity predictions with shape:

                [batch_size, 17, 128, 200]
        """

        batch_size = z.shape[0]

        # Expand the latent representation back to the number of scalar values
        # required by the convolutional decoder.
        h = self.decoder_linear(z)

        # Restore the convolutional tensor shape:
        #
        # [batch_size, encoded_size]
        # ->
        # [batch_size, channels, encoded_height, encoded_width]
        h = h.reshape(
            batch_size,
            *self.encoded_shape,
        )

        # Shared transposed-convolutional decoding.
        h = self.decoder_base(h)

        # Produce the two final reconstructions.
        note_logits = self.note_head(h)
        velocity = self.velocity_head(h)

        # Depending on convolution parameters, ConvTranspose2d may produce
        # one or more extra rows or columns.
        #
        # Cropping guarantees that both outputs exactly match the original
        # MIDI tensor dimensions.
        note_logits = note_logits[
            :,
            :self.input_channels,
            :self.input_height,
            :self.input_width,
        ]

        velocity = velocity[
            :,
            :self.input_channels,
            :self.input_height,
            :self.input_width,
        ]

        return note_logits, velocity

    def forward(self, x):
        """
        Run the complete autoencoder forward pass.

        Input
        -----
        x:
            MIDI windows with shape:

                [batch_size, 17, 128, 200]

        Output
        ------
        note_logits:
            Raw note-presence predictions.

        velocity:
            Normalized velocity predictions.
        """

        # Encoder:
        # MIDI tensor -> latent representation
        z = self.encode(x)

        # Decoder:
        # latent representation -> reconstructed MIDI tensor
        note_logits, velocity = self.decode(z)

        return note_logits, velocity