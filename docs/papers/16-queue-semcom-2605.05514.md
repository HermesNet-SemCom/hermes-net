# 16. Queue-Aware SemCom: When Semantic Communication Meets Queueing — Cross-Layer Latency and Task Fidelity Optimization

- **Title**: *When Semantic Communication Meets Queueing: Cross-Layer Latency and Task Fidelity Optimization*
- **Authors**: Yalin E. Sagduyu, Tugba Erpek (Nexcepta)
- **Source**: [arXiv:2605.05514v1](https://arxiv.org/abs/2605.05514) (`cs.IT`, May 2026)
- **Tags**: `Queue-Aware ABR`, `Lyapunov Drift-Plus-Penalty`, `Age of Information`, `Cross-Layer Control`, `Semantic Rate Adaptation`

---

## 1. Problem & Motivation

In semantic communication, increasing the latent representation size $N$ (channel uses / transmitted bytes per sample) improves task accuracy and fading resilience—but exhibits **diminishing returns (saturation)** while **linearly increasing service time** $S_k = N_k$ and queue utilization $\rho = \lambda \mathbb{E}[N]$. Fixed-rate semantic encoders face an unavoidable trap: a small fixed $N$ violates task fidelity targets under fading, whereas a large fixed $N$ saturates the outbound queue and triggers catastrophic queueing delay blow-up as arrival rate $\lambda$ grows.

---

## 2. Core Methodology & Architecture

1. **Coupled SemCom–Queueing Model**:
   - Multi-task ResNet+SE semantic autoencoder over Rayleigh fading + AWGN (noncoherent receiver conditioning without CSI), mapping input images to $N \in \mathcal{N} = \{N_1, \dots, N_M\}$ complex symbols.
   - Single-server queue with Poisson arrival rate $\lambda$, system backlog $Q_{\mathrm{sys}}(t) = Q(t) + \mathbf{1}\{\text{busy}\}$, and per-rate semantic error probability $p_e(N)$.
   - Objective: minimize long-term average delay $\bar{W} = \bar{Q}_{\mathrm{sys}}/\lambda$ (Little's Law) or time-average AoI $\bar{\Delta}$ subject to a long-term semantic error cap $\bar{E} \le \varepsilon$ with **zero retransmissions**.
2. **Virtual Fidelity Queue & Online Lyapunov Drift-Plus-Penalty Policies**:
   - Maintains a lightweight deficit virtual queue enforcing $\bar{E} \le \varepsilon$:
     $$Z(k+1) = \max\{Z(k) + E_k - \varepsilon,\, 0\}$$
   - **Queue-Aware Delay-Minimizing Rule (Eq. 15)**:
     $$N_k = \arg\min_{N \in \mathcal{N}} \left\{ Q_k N + V Z_k \hat{p}_e(N) \right\}$$
     When outbound backlog $Q_k$ rises, the term $Q_k N$ aggressively downshifts representation size $N$ to drain congestion; when fidelity debt $Z_k$ rises, $V Z_k \hat{p}_e(N)$ upshifts $N$ to recover accuracy.
   - **AoI-Aware Freshness-Minimizing Rule (Eq. 24)**:
     $$N_k = \arg\min_{N \in \mathcal{N}} \left\{ \Delta_k N + \tfrac{1}{2} N^2 + V Z_k \hat{p}_e(N) \right\}$$
     Directly penalizes long transmission service time quadratically when information is already stale ($\Delta_k$ large).

---

## 3. Experimental Setup & Quantitative Findings

- **Dataset & Backbone**: CIFAR-10 (10 classes), ResNet + Squeeze-and-Excitation semantic autoencoder, reconstruction achieves `18.16 dB` PSNR / `0.60` SSIM; evaluated at SNRs `3 / 5 / 10 dB` and error caps $\varepsilon \in \{0.20, 0.25, 0.30\}$ against fixed-$N$ baselines ($N \in \{10, 15, 20\}$).
- **Accuracy Saturation & Stability Expansion (Figs. 3–4)**:
  - Classification accuracy saturates quickly with $N$ (`N=10..20`), while service time scales linearly.
  - Fixed $N=10$ only satisfies $\varepsilon=0.30$; fixed $N=20$ satisfies $\varepsilon=0.20$ but diverges early in queueing delay as $\lambda$ increases.
  - Dynamic queue-aware $N_k$ strictly dominates all fixed-$N$ baselines in minimum delay across feasible arrival rates and **expands the stable arrival-rate region** by compressing aggressively under backlog spikes.

---

## 4. Critical Assessment & Limitations

- **Single-Hop Unicast & Known Error Table $\hat{p}_e(N)$**: Assumes a calibrated offline lookup table mapping $(N, \text{SNR}) \to \hat{p}_e(N)$ for a single point-to-point link without multi-peer multicast bottlenecks or packet-loss burst correlation.

---

## 5. Systems & Protocol Takeaways

1. **Backlog-Driven Cross-Layer Semantic ABR**: Outbound scheduler backlog ($Q_k = \text{outbound\_backlog}$) is a first-class, zero-RTT congestion signal that reacts *before* remote RTT/loss telemetry even completes one round-trip. Incorporating continuous queue-pressure scoring (`QueueAwareAbrConfig`) alongside RTT/jitter/loss into Hermes-Net's `compute_link_advice` prevents queue collapse under bursty multi-agent traffic.
2. **Unified Rust Multicast Quantile ABR**: Combining queue-aware per-peer advice with **RQ-NAC**'s coverage-quantile aggregation (`compute_multicast_link_advice(metrics, coverage_quantile)`) inside `hermes-net-core` ensures Rust and Python agents share identical, deterministic cross-layer rate control.
