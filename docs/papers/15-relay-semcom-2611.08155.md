# 15. Relay SemCom Security: AI-Native Task-Oriented Semantic Communications over a Relay — Benefits and Vulnerabilities

- **Title**: *AI-Native Task-Oriented Semantic Communications over a Relay: Benefits and Vulnerabilities*
- **Authors**: Yalin E. Sagduyu, Tugba Erpek (Nexcepta), Aylin Yener (The Ohio State University)
- **Source**: [arXiv:2611.08155v1](https://arxiv.org/abs/2611.08155) (`cs.IT`, Nov 2026); companion privacy study [arXiv:2606.31973](https://arxiv.org/abs/2606.31973) (Jun 2026)
- **Tags**: `Relay SemCom`, `Byzantine Adversary`, `Semantic Leakage`, `Insider Threat`, `End-to-End Authentication`

---

## 1. Problem & Motivation

Practical multi-agent and edge deployments frequently lack clean direct paths between source and destination due to weak wireless SNR, NAT boundaries, or physical obstructions. Relay-assisted semantic communication bridges unreachable endpoints, yet prior relay SemCom designs (Amplify-and-Forward, Decode-and-Forward, and Learn-and-Forward) expose raw/analog intermediate semantic latents to the relay node. This creates two severe insider vulnerabilities: **semantic privacy leakage** (companion paper `arXiv:2606.31973`) and **Byzantine perturbation injection** (`arXiv:2611.08155`).

---

## 2. Core Methodology & Architecture

1. **Two-Phase Relay SemCom Model**:
   - Source encodes CIFAR-10 image $s \in \mathbb{R}^{3 \times 32 \times 32}$ into power-normalized complex I/Q latent $x \in \mathbb{C}^n$ ($n = 16$, 8.68M-param CNN).
   - Compares three relay mappings $x_R = f_\phi^R(y_R)$ over Rayleigh fading channels:
     - **AF**: Fixed power normalization $x_R = \mathcal{N}(y_R)$ (`0` relay params).
     - **DF**: Full image reconstruction + re-encoding (`26.17M` relay params).
     - **LF (Learn-and-Forward)**: Lightweight latent-to-latent 1D residual CNN (`199K` params).
   - Destination concatenates direct + relay observations $y_D = [y_D^{(1)}, y_D^{(2)}] \in \mathbb{C}^{2n}$ and runs dual heads: classification (`167K` params) and reconstruction (`17.52M` params), trained jointly with $\mathcal{L} = \lambda_{\mathrm{cls}}\mathcal{L}_{\mathrm{cls}} + 5\mathcal{L}_{\mathrm{rec}} + 2\mathcal{L}_{\mathrm{ssim}} + 0.05\mathcal{L}_{\mathrm{psnr}}$.
2. **Byzantine Relay Perturbation Attack**:
   - A malicious relay injects a single-pass learned perturbation $\tilde{x}_R = \mathcal{N}(f_\phi^R(y_R) + \alpha \delta(y_R))$ ($\alpha = 0.2$), where $\delta(\cdot)$ is a lightweight `51K`-param 1D CNN trained offline (with communication weights frozen) via:
     $$\mathcal{L}_{\mathrm{attack}} = -\lambda_{\mathrm{ent}}\mathcal{L}_{\mathrm{ent}} - \lambda_{\mathrm{kl}}\mathcal{L}_{\mathrm{kl}} + \lambda_{\mathrm{pow}}\mathcal{L}_{\mathrm{pow}}$$
     maximizing destination prediction entropy and KL divergence from clean predictions under a transmit-power cap. At test time, it requires **zero ground-truth labels and zero iterative gradient steps**.

---

## 3. Experimental Setup & Quantitative Findings

- **Dataset & Geometry**: CIFAR-10 (`32×32×3`, 10 classes), relay placed midway with path-loss exponent `4`, evaluated over direct link SNRs `[-9, +6] dB`.
- **Relay Reachability Benefit (Fig. 2)**:
  - All relay modes (AF/DF/LF) outperform direct transmission, especially at low SNR: up to **`+0.4248`** absolute semantic accuracy gain, **`+2.58 dB`** PSNR gain, and **`+0.1362`** SSIM gain.
- **Byzantine Relay Vulnerability (Fig. 4)**:
  - The single-pass learned relay perturbation reduces destination semantic accuracy by up to **`89.42%`** relative to clean LF relaying, degrading PSNR by up to **`5.75 dB`** and SSIM by **`0.2317`**—driving performance *below* direct unassisted transmission!

---

## 4. Critical Assessment & Limitations

- **Analog Unencrypted Relay Assumption**: The vulnerability arises fundamentally because the relay observes and transforms unencrypted, unauthenticated analog latent representations.
- **No Cryptographic Defense Evaluated**: The paper leaves secure relay architecture design as open future work.

---

## 5. Systems & Protocol Takeaways

1. **Zero-Knowledge End-to-End Encrypted Relay**: In digital semantic overlay networking (Track 2), a relay should NEVER inspect, decode, or transform semantic payloads. By routing opaque `GuardedPacket<Encrypted>` frames strictly by authenticated `NodeId` inside a signed-registration UDP relay (`RelayServer` + `RelayTransport`), Hermes-Net achieves the full reachability/NAT-traversal benefits of relaying with **0% semantic leakage** (confidentiality via ChaCha20-Poly1305) and **0% Byzantine perturbation** (any single bit flip at the relay fails Poly1305 authentication and is silently dropped at the destination).
2. **Authenticated Direct-Path Migration (Roaming)**: Once peers bootstrap via a zero-knowledge relay (or roam between Wi-Fi and 5G), authenticating source-address updates strictly *after* AEAD + ReplayFilter verification enables zero-downtime address migration without allowing spoofed relay/route hijacking.
