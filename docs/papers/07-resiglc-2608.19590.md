# 07. ResiGLC: Loss-Resilient Semantic Communication over Packet-Loss Networks

- **Title**: *Loss-Resilient Semantic Communication over Packet-Loss Networks at Extreme-Low Bandwidth*
- **Authors**: Shengshi Yao, Jincheng Dai, Kai Niu, Wenjun Xu, Ping Zhang (BUPT); Sixian Wang, Guo Lu, Wenjun Zhang (Shanghai Jiao Tong University)
- **Source**: Accepted to appear in *IEEE Transactions on Mobile Computing (TMC)* — [arXiv:2608.19590v1](https://arxiv.org/abs/2608.19590) (`eess.IV`, Aug 2026)
- **Tags**: `Packet Erasure Channels`, `3-State Markov Channel`, `Burst Loss`, `Packet Loss Concealment (PLC)`, `Generative Latent Coding`

---

## 1. Problem & Motivation

Extreme-low bandwidth wireless deployments (deep-sea, deep-space, emergency communications, congested mobile edge) experience **volatile burst packet loss** and prohibitive RTTs where:
1. **ARQ fails** due to non-deterministic retransmission delays.
2. **Fixed-rate FEC suffers a cliff effect**: over-provisioning wastes scarce bandwidth, while under-provisioning causes catastrophic decoding failure whenever a burst exceeds FEC redundancy—especially for entropy-coded neural codecs where losing one context packet triggers severe error propagation across downstream slices.
3. **Analog DeepJSCC** faces deployment incompatibility with standardized digital IP/UDP packet networks.

---

## 2. Core Methodology & Realistic Packet-Loss Channel Model

### A. Dual-Functional Masked Modeling Transformer (MMT) & Progressive Decoding
- Encodes images into a generative latent token space $\mathbf{l} = \mathcal{E}(\mathbf{x})$, quantizes latent codes $\hat{\mathbf{y}} = Q(g_a(\mathbf{l}))$, and partitions $\hat{\mathbf{y}}$ via a Quantized Low-Discrepancy Sequence (QLDS) into $K$ packet slices ($K=4$ at $0.05\text{–}0.1\text{ bpp}$, $K=6$ at $>0.1\text{ bpp}$) plus an optional tiny global text caption packet $\mathcal{P}_{K+1}$ ($\approx 0.002\text{ bpp}$, piggybacked as prioritized redundancy on non-contextualized packets).
- **Controllable Context Map $\mathbf{G} \in \{0,1\}^{K\times K}$**: Trades coding efficiency against burst-loss isolation across three modes: *autoregressive* (lower triangular), *dual-autoregressive*, and *independent* ($\mathbf{G} = \mathbf{I}_K$).
- **Two-Stage Resilient Decoding**:
  - *Stage I (Packet Loss Concealment)*: Replaces erased slices with mask tokens and reuses the bidirectional MMT to predict lost latent codes $\check{\mathbf{y}}$.
  - *Stage II (Conditional Latent Diffusion)*: Generates the final token sequence conditioned on both concealed latents $\check{\mathbf{y}}$ and global text caption $\mathbf{c}$ (gracefully degrading to text-only synthesis even under 95% latent packet loss).

### B. Standardized 3-State Markov Burst Packet-Loss Channel Model (Fig. 7 & Table I)
To evaluate real wireless networks beyond naive i.i.d. Bernoulli drops, ResiGLC adopts the **3-state Markov packet-loss channel** (Yajnik et al., *IEEE INFOCOM '99*; Milner & James, *COST278*):
- **States**: Two loss-free states $S_{C_1}$ (long good runs, self-loop $q_1$) and $S_{C_2}$ (short good bursts, self-loop $q_2$), plus one loss state $S_L$ with burst-continuation probability $q_C$ and recovery transition $Q$ to $S_{C_1}$ (and $1 - q_C - Q$ to $S_{C_2}$).
- **Published Wireless Channel Presets (Table I)**:

| Channel Preset | $q_C$ (burst stay) | $q_1$ (long-good stay) | $q_2$ (short-good stay) | $Q$ ($S_L \to S_{C_1}$) | Wireless Profile |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **EP1 (WLAN)** | `0.4072` | `0.9363` | `0.5652` | `0.3631` | Bursty Wi-Fi / WLAN |
| **EP2 (GSM)** | `0.2742` | `0.9400` | `0.5821` | `0.6977` | Moderate cellular link |
| **EP3 (GSM)** | `0.6305` | `0.8508` | `0.2000` | `0.2982` | Harsh bursty cellular link |

---

## 3. Experimental Setup & Quantitative Findings

- **Datasets**: Trained on OpenImages; evaluated on CLIC2020 ($512\times 512$) and Kodak ($512\times 768$) below $0.06\text{–}0.15\text{ bpp}$.
- **Key Findings**:
  - **Eliminates the FEC Cliff Effect**: Under 3-state Markov WLAN (EP1) and GSM (EP2/EP3) burst traces, traditional perceptual codecs + static FEC (`BPG+50% FEC`, `MS-ILLM+20% FEC`, `PerCo+40% FEC`) suffer outright decoding failures whenever burst length exceeds the FEC budget; ResiGLC degrades smoothly across 0%–95% packet loss.
  - **Two-Stage Ablation (Table IV, EP1 WLAN)**: Full ResiGLC achieves `DISTS = 0.146, FID = 19.76` vs. without Stage I PLC (`DISTS = 0.177, FID = 33.65`) and without Stage II diffusion (`DISTS = 0.324, FID = 106.88`).
  - **Complexity**: Encoder takes `36 ms` on RTX 4090 (Stage I PLC ~`40 ms`); Stage II diffusion takes `150–615 ms` ($T=2..10$ steps, `969M` params), fitting asymmetric edge-to-cloud links rather than ultra-low-latency MARL loops.

---

## 4. Critical Assessment & Limitations

- **Heavy Generative Decoder Latency**: `150–615 ms` GPU diffusion decoding (`969M` parameters) is prohibitive for sub-millisecond multi-agent control or edge-to-edge robotics; it targets visual media delivery to well-provisioned ground stations.
- **Explicit Packet-Loss Detection Relies on Transport Headers**: Section III-E explicitly assumes *"packet loss can be accurately detected at the receiver via packet headers"* so the decoder knows the exact reception mask $\mathbf{M}$.

---

## 5. Systems & Protocol Takeaways

1. **Realistic Academic Evaluation Demands Correlated Burst-Loss Channel Models**: Testing a semantic transport only on i.i.d. Bernoulli drops hides burst-induced FEC cliff failures. Implementing a reproducible, seeded **`ChannelSimTransport`** supporting **2-state Gilbert-Elliott**, **ResiGLC's exact 3-state Markov presets (`EP1_WLAN`, `EP2_GSM`, `EP3_GSM`)**, **token-bucket bandwidth caps**, and **jitter/latency profiles** makes overlay transport benchmarks academically rigorous and directly comparable to *IEEE TMC* literature.
2. **Independent/Bounded Context Slices + Critical Metadata Piggybacking**: Isolating packet dependencies (as in Hermes-Net's independent AEAD fragments + Prefix UEP-FEC) and giving tiny critical semantic descriptors prioritized protection prevents single-burst collapse.
3. **Validating Our Architectural Boundary**: Heavy generative PLC belongs in user-space decoders (L3), while the transport overlay (L1/L2) provides exact loss masks, prioritized critical frames, Prefix UEP-FEC, and burst-aware channel telemetry.
