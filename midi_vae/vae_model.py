import torch
import torch.nn as nn

from midi_vae.model import MidiAutoencoder


class MidiVAE(nn.Module):
    def __init__(
        self,
        latent_size=512,
        base_channels=32,
        num_downsampling_layers=4,
        kernel_size=3,
        use_batch_norm=False,
        dropout=0.0,
    ):
        super().__init__()

        self.latent_size = latent_size

        self.autoencoder = MidiAutoencoder(
            latent_size=latent_size,
            base_channels=base_channels,
            num_downsampling_layers=num_downsampling_layers,
            kernel_size=kernel_size,
            use_batch_norm=use_batch_norm,
            dropout=dropout,
        )

        self.mu_layer = nn.Linear(
            latent_size,
            latent_size,
        )

        self.logvar_layer = nn.Linear(
            latent_size,
            latent_size,
        )

        nn.init.eye_(self.mu_layer.weight)
        nn.init.zeros_(self.mu_layer.bias)

        nn.init.zeros_(self.logvar_layer.weight)
        nn.init.constant_(
            self.logvar_layer.bias,
            -6.0,
        )

    def encode(self, x):
        z_ae = self.autoencoder.encode(x)

        mu = self.mu_layer(z_ae)

        raw_logvar = self.logvar_layer(z_ae)

        logvar = torch.clamp(
            raw_logvar,
            min=-10.0,
            max=4.0,
        )

        return mu, logvar
    
    def encode_with_debug(self, x):
        z_ae = self.autoencoder.encode(x)

        mu = self.mu_layer(z_ae)

        raw_logvar = self.logvar_layer(z_ae)

        logvar = torch.clamp(
            raw_logvar,
            min=-10.0,
            max=4.0,
        )

        return (
            mu,
            logvar,
            raw_logvar,
        )

    def reparameterize(self, mu, logvar):
        mu_float = mu.float()

        logvar_float = logvar.float()

        logvar_float = torch.clamp(
            logvar_float,
            min=-12.0,
            max=8.0,
        )

        std = torch.exp(
            0.5 * logvar_float
        )

        epsilon = torch.randn_like(std)

        z = mu_float + std * epsilon

        return z

    def decode(self, z):
        note_logits, velocity = self.autoencoder.decode(z)

        return note_logits, velocity

    def forward(self, x):
        mu, logvar = self.encode(x)

        z = self.reparameterize(
            mu,
            logvar,
        )

        note_logits, velocity = self.decode(z)

        return (
            note_logits,
            velocity,
            mu,
            logvar,
        )