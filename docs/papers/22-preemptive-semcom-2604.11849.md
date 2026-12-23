# 22. Channel-Aware Preemptive Scheduling for Semantic Communication with Truncated Diffusion and Path Compensation (CAPS-TDPC)

## 1. Metadata
- **Title**: Channel-Aware Preemptive Scheduling for Semantic Communication with Truncated Diffusion and Path Compensation
- **Authors**: Chengyang Liang, Dong Li (Macau University of Science and Technology)
- **Venue / Year**: arXiv preprint (`cs.IT`, Apr 2026)
- **arXiv Link**: [https://arxiv.org/abs/2604.11849](https://arxiv.org/abs/2604.11849)

---

## 2. Problem & Motivation
- Multi-step generative/diffusion semantic encoders take dozens to hundreds of iterations, conflicting with millisecond-scale wireless channel coherence times and tight control deadlines.
- Waiting for full encoding/transmission completion before scheduling causes links to miss favorable channel windows, inflating end-to-end latency and causing stale packets to arrive after the wireless channel has degraded.

---

## 3. Architecture, Formulation & Algorithms
- **Channel-Aware Preemptive Scheduling**: Assigns each user a countdown $T_u^c = 1 / |h_u|^2$ inversely proportional to instantaneous channel gain; the winning user preemptively truncates forward diffusion at $t_{\mathrm{trunc}}$ and transmits its intermediate latent $z_u(t_{\mathrm{trunc}})$ immediately rather than waiting for $t = T$.
- **Flow-Matching Path Deficit Compensation**: Quantifies the missing generative evolution as a manifold path deficit $\Delta D_p = \|\lambda_p(t_{\mathrm{trunc}}) - \lambda_p(0)\|_2$ and solves a conditional ODE $\mathrm{d}s/\mathrm{d}\tau = v_\theta(s, \tau, h)$ at the receiver to recover full semantics from arbitrary interrupted states.
- **Patch-Wise Value-to-Cost Allocation ($G_p = V_p / T_p$)**: Dynamically allocates receiver decoding budget toward high-semantic-value, low-recovery-cost patches rather than uniform effort.

---

## 4. Experimental Setup & Quantitative Findings
- **Datasets & Channels**: CIFAR-100 and ImageNet-256 over AWGN and Rayleigh fast-fading channels.
- **Latency & Quality Gains (Table I, ImageNet-256, `SNR = 10 dB`)**:
  - **Full CAPS-TDPC**: **`28.00 dB` PSNR**, **`0.955` MS-SSIM**, **`0.055` LPIPS** in **`128` steps** (`-74.4%` latency vs. Fixed `t = 500`: `26.25 dB`, `0.921` MS-SSIM, `0.079` LPIPS).
  - **Rayleigh Fading CDF**: Median transmission latency drops **`72%`** (`140` vs. `500` steps); at `10 dB` Rayleigh, `68%` mean latency reduction (`159` steps) with only `0.77 dB` trade-off.
  - **Ablations**: Removing path deficit compensation drops PSNR by `-3.94 dB` (`24.06 dB`); uniform patch allocation drops PSNR to `24.23 dB` while inflating latency to `300` steps.

---

## 5. Critical Assessment & Limitations
- Assumes tight physical-layer CSI countdown coordination across multi-user uplinks and requires specialized flow-matching neural decoders trained jointly on truncated diffusion states.
- Demonstrates a universal transport truth: **transmitting stale or deadline-exceeded semantic frames wastes channel opportunities** that belong to fresh, high-value updates.

---

## 6. Protocol & Systems Takeaways for Hermes-Net (`v0.9.0`)
1. **Deadline / TTL-Aware Pre-Encryption Pruning (`SendOptions::with_ttl` / `with_deadline`)**: Under congestion or channel stalls, queued frames whose real-time deadline has already elapsed must be **dropped in `OutboundScheduler` before AEAD encryption and wire transmission**, freeing bandwidth for fresh high-priority frames (`packets_dropped_expired` + OpenMetrics `reason="expired"`).
2. **Preemptive / Progressive Delivery Compatibility**: Pairs directly with `DeliveryPolicy::ProgressivePrefix` so receivers can act on early partial prefixes whenever channel deadlines tighten.
