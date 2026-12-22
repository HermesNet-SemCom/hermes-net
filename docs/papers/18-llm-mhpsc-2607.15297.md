# 18. Large Language Model-Enhanced Multi-hop Parallel Image Semantic Communication (LLM-MHPSC)

## 1. Metadata
- **Title**: Large Language Model-Enhanced Multi-hop Parallel Image Semantic Communication
- **Authors**: Bingyan Xie, Jihong Park (SUTD), Rui Mao, Longyu Zhou, Tianhao Liang (HIT-SZ), Yongpeng Wu (SJTU), Wenjun Zhang (SJTU)
- **Venue / Year**: arXiv preprint (`eess.IV`, Jul 2026; earlier conference version accepted at *IEEE ICC 2026*)
- **arXiv Link**: [https://arxiv.org/abs/2607.15297](https://arxiv.org/abs/2607.15297) (companion MHPSC: [arXiv:2510.26844](https://arxiv.org/abs/2510.26844))

---

## 2. Problem & Motivation
- Single-hop JSCC semantic codecs (e.g., WITT, ADJSCC) degrade severely over **multi-hop** wireless chains ($N = 10\text{--}20$ hops) because lossy reconstruction errors compound across successive hops even with recursive multi-hop training.
- Deploying an always-on parallel residual compensation link at every hop mitigates distortion accumulation, but incurs substantial extra channel bandwidth ratio (CBR) and computational latency (`3×` runtime overhead when active at all 20 hops).

---

## 3. Architecture, Formulation & Algorithms
- **Dual-Link Multi-Hop Architecture**: Each hop pairs a primary semantic link ($f_{\mathrm{en}} \to \text{Rayleigh+MMSE} \to f_{\mathrm{dn}}$) with an optional parallel **residual compensation link** carrying coarse-to-fine compressed residuals ($r_n = s_n - \check{s}_n$) via a DL residual compressor + Adaptive Arithmetic Coding (AAC) + SSCC (LDPC + QAM).
- **LLM-Enhanced Residual Transmission Optimizer (LLM-RTO)**: Projects reference image embeddings $v_n^1$, residual embeddings $v_n^2$, and Supplemental Enhancement Information (SEI: fading $h_n$, $\mathrm{SNR}_n$, hop indicator $K_n$) $v_n^3$ into a partially fine-tuned pretrained LLM (only last Transformer block, LayerNorm, and `lm_head` updated) to jointly predict AAC symbol distributions and hop/CSI-aware masking lengths $L_m$.
- **Adaptive Hop Selection (AHS)**: A lightweight gate network $\Lambda(h_n, \mathrm{SNR}_n, K_n)$ outputs dynamic hop activation probabilities $P_n$ regulated by a compensation budget $N_c / N$, activating the parallel link selectively ($T_n \in \{0, 1\}$) only at bottleneck hops.

---

## 4. Experimental Setup & Quantitative Findings
- **Setup**: UDIS-D dataset (`> 10,000` real-world images), WITT semantic backbone, Rayleigh fading (`SNR = 2..10 dB`), up to $N = 20$ hops.
- **Multi-Hop Quality vs. Baselines**: At `CBR = 0.035`, $N = 10$, LLM-MHPSC outperforms single-link WITT by **`> 1 dB` PSNR** on average (with larger gains in low SNR `2–6 dB`) and avoids the cliff effect of `BPG + 5G LDPC + QAM/BPSK`.
- **Selective Parallel Link Efficiency (Table I & Table II, $N = 20$, avg SNR `6.1 dB`)**:
  - **Random Channel Variation**: AHS activates the parallel link on only **`2.41 / 20` hops**, lifting PSNR by **`+1.86 dB`** (`29.17 -> 31.03 dB`) while cutting extra CBR by **`-31.7%`** (`0.0041` vs `0.0060`) and runtime by **`-67.2%`** (`0.202 s` vs `0.616 s`) compared to always-on compensation (`w/o HS`).
  - **Abrupt Channel Variation** (avg SNR `6.8 dB`): AHS uses **`2.34 / 20` hops** for **`+1.47 dB`** PSNR (`30.21 -> 31.68 dB`) and **`-38.0%`** extra CBR.
  - **LLM-RTO vs. CNN Estimator**: Replacing LLM-RTO with a CNN increases extra CBR by **`+126.8%`** (`0.0093` vs `0.0041`).

---

## 5. Critical Assessment & Limitations
- Running a pretrained LLM inside the per-hop wireless encoding loop (`~202 ms` per image on RTX 5090) is far too heavy for sub-10 ms closed-loop robotic control or resource-constrained edge microcontrollers.
- Assumes hop-by-hop decode-and-forward with plaintext access to intermediate reconstructions, which clashes with zero-knowledge end-to-end encrypted relays.

---

## 6. Protocol & Systems Takeaways for Hermes-Net (`v0.8.0`)
1. **Short-Circuit Unnecessary Relay Hops**: Multi-hop forwarding compounds both latency and loss. Hermes-Net's **Automatic UDP NAT Hole-Punching & Relay-to-Direct P2P Upgrade** uses encrypted `ControlFrame::EndpointOffer` + `DirectProbe` over `RelayTransport` to collapse 2-hop relayed paths into 1-hop direct P2P links seamlessly.
2. **Selective Dual-Link / Multi-Path Activation (`MultiPathTransport`)**: Rather than naively duplicating 100% of traffic across all interfaces (wasting bandwidth), Hermes-Net's `MultiPathTransport` pairs **Active-Standby / Health-Aware Failover** for bulk latent tensors with **Selective Critical Redundancy** duplicating *only* `FLAG_CRITICAL_CONTROL` frames across parallel links (deduplicated zero-cost by the receiver's 64-bit `ReplayFilter`).
