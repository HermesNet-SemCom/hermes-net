# 17. LGSemCom: Lightweight Generative Image Semantic Communication over Packet Erasure Channels

- **Title**: *Lightweight Generative Image Semantic Communication over Packet Erasure Channels*
- **Authors**: Yufei Bo, Haoshuo Zhang, Meixia Tao (Shanghai Jiao Tong University), Jing He, Xinming Huang (National University of Defense Technology)
- **Source**: [arXiv:2609.06989v1](https://arxiv.org/abs/2609.06989) (`eess.SP`, Sep 2026)
- **Tags**: `Packet Erasure Channel`, `Erasure-Aware Weighting`, `Partial Delivery`, `3-State Markov Burst Loss`, `Edge Inference`

---

## 1. Problem & Motivation

Digital semantic communication bitstreams transmitted over IP/UDP networks still suffer **packet erasures** from wireless fading and congestion. Traditional ARQ adds unacceptable latency, high-overhead FEC wastes bandwidth, and MSE-trained erasure concealment produces blurry averages over missing regions. Meanwhile, Transformer-based masked token codecs (e.g., ResiComp) are too heavy (`128M` params, `~250 ms` decode) for latency-sensitive edge devices.

---

## 2. Core Methodology & Architecture

1. **Bit-Level Packetized Semantic Codec (`BitSem` + `ELAB`)**:
   - Encodes images via 4-stage convolutional **Efficient Long-Range Attention Blocks (ELABs)** (shift convolutions + accelerated group self-attention) and a Gumbel-Softmax learnable bit mapper into a binary feature map $b \in \{0, 1\}^{H/16 \times W/16 \times C_{\mathrm{out}}}$.
   - Applies an interleaver to spread bits evenly across $N = 16$ packets so burst erasures become spatially dispersed bit erasures.
   - At the receiver, **exact packet-loss detection identifies missing packet indices** and substitutes a learnable mask token $\rho$ at the exact erased coordinates before running the generative BitSem decoder $\hat{x} = g_\psi(\hat{b}, \rho)$.
2. **Erasure-Aware Weighting (EAW) Adversarial Objective**:
   - Constructs a spatial weight matrix $M = 1 + \omega E$ ($\omega = 2$) from the receiver's binary erasure mask $E \in \{0, 1\}^{H_{\mathrm{out}} \times W_{\mathrm{out}}}$ ($E_{i,j} = 1$ on erased positions, `0` on intact received positions).
   - Weighting the PatchGAN adversarial loss by $M$ (Eqs. 8–12) concentrates generative synthesis strictly on **erased regions** while keeping **distortion-accurate pixel fidelity** on intact received packets.

---

## 3. Experimental Setup & Quantitative Findings

- **Dataset & Loss Models**: `DIV2K` (`256×256` crops), `N = 16` packets, evaluated under i.i.d. PLR (`0–87.5%`) and realistic **3-state Markov burst loss** (`M`: `PLR = 13.8%, \gamma = 1.69`; `S`: `PLR = 32.3%, \gamma = 2.71`) at `bpp = 0.5`.
- **Harsh Burst-Loss Superiority (Table I, `S` scenario: 32.3% burst loss)**:
  - **LGSemCom (Proposed)**: **`PSNR = 26.19 dB`**, **`LPIPS = 0.1931`**, **`FID = 146.58`** — outperforming `BPG+50%FEC` (`25.74 / 0.3581 / 184.74`), `JPEG AI+50%FEC` (`25.57 / 0.3467 / 177.85`), `Cheng2020-GMM+50%FEC` (`25.96 / 0.3697 / 210.98`), and `Light ResiComp` (`25.48 / 0.2692 / 188.52`) across **every metric**.
  - EAW ablation cuts LPIPS by up to `0.02` and FID by `3` with negligible PSNR cost.
- **20× Faster Edge Inference (Table II)**:
  - Only **`6.15M` params** (`18.06 GFLOPs`), **`11.2 ms` encode / `11.3 ms` decode** vs. `246.9 / 249.7 ms` for Light ResiComp and `391.2 / 886.9 ms` for Cheng2020-GMM.

---

## 4. Critical Assessment & Limitations

- **Assumes Perfect Transport-Layer Erasure Signaling**: Section V explicitly notes that the decoder relies on accurate receiver-side identification of *which* packets were erased; standard UDP sockets or naive partial-delivery buffers that silently zero-fill without exposing an erasure map starve the decoder of this critical mask $E$.

---

## 5. Systems & Protocol Takeaways

1. **Zero-Wire-Cost Erasure-Aware Delivery Metadata**: Hermes-Net's `ReassemblyBuffer` *already tracks* exact per-fragment arrival flags (`received_flags`), contiguous prefix length, and FEC recovery counts! Surfacing a structured `DeliveryMeta` (`is_partial`, `received_prefix_bytes`, `total_payload_bytes`, `received_fragments`, `total_fragments`, `fec_recovered_fragments`, `missing_fragment_indices`) via `recv_with_meta()` (Rust) and `recv_packet()["delivery_meta"]` (Python) gives neural decoders (LGSemCom EAW, SkillCom unit repair, masked token predictors) the exact erasure mask $E$ with **zero wire format overhead**.
