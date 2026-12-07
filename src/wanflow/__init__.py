"""wanflow: pretrained video models (Wan 2.1) as surrogates for compressible-flow simulations. Wan-specific code
lives only in `vae`, `dit`, `corrector` and `REPO`; the rest is backbone-neutral."""

REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"  # the 1.3B pipeline; its VAE is the one of every Wan 2.1 variant
