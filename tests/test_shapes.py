"""Required test 2: output shapes of the encoder, decoder and loss are correct."""

import unittest

import torch

from src.loss import vae_loss
from src.model import VAE


class TestShapes(unittest.TestCase):
    batch = 8

    def test_encoder_decoder_and_loss_shapes(self):
        torch.manual_seed(0)
        # Our two Appendix A latent sizes at 28x28, plus a 14x14 input to check image size is configurable.
        for latent_dim, image_size in ((2, 28), (16, 28), (3, 14)):
            with self.subTest(latent_dim=latent_dim, image_size=image_size):
                model = VAE(latent_dim=latent_dim, image_size=image_size)
                x = torch.rand(self.batch, 1, image_size, image_size)

                # Encoder: image -> mu, logvar, each (B, d)
                mu, logvar = model.encode(x)
                self.assertEqual(mu.shape, (self.batch, latent_dim))
                self.assertEqual(logvar.shape, (self.batch, latent_dim))

                # Reparameterisation: z has the same shape as mu
                z = model.reparameterize(mu, logvar)
                self.assertEqual(z.shape, (self.batch, latent_dim))

                # Decoder: z -> one logit per pixel, same shape as the input image
                logits = model.decode(z)
                self.assertEqual(logits.shape, x.shape)

                # Full forward pass
                out = model(x)
                self.assertEqual(out.logits.shape, x.shape)
                self.assertEqual(out.mu.shape, (self.batch, latent_dim))
                self.assertEqual(out.logvar.shape, (self.batch, latent_dim))
                self.assertEqual(out.z.shape, (self.batch, latent_dim))

                # Loss: four scalars plus a per-dimension KL vector of length d
                losses = vae_loss(out.logits, x, out.mu, out.logvar, beta=1.0)
                for name in ("total", "recon", "kl", "neg_elbo"):
                    self.assertEqual(getattr(losses, name).shape, torch.Size([]), msg=name)
                self.assertEqual(losses.kl_per_dim.shape, (latent_dim,))
                self.assertTrue(torch.allclose(losses.kl_per_dim.sum(), losses.kl))

                # Prior samples and reconstructions are images with pixel probabilities in [0, 1]
                samples = model.sample(5)
                self.assertEqual(samples.shape, (5, 1, image_size, image_size))
                self.assertTrue(((samples >= 0) & (samples <= 1)).all())
                self.assertEqual(model.reconstruct(x).shape, x.shape)


if __name__ == "__main__":
    unittest.main()
