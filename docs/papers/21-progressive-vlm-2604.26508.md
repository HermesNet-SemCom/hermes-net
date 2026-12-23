# 21. Progressive Semantic Communication for Efficient Edge-Cloud Vision-Language Models (ProSemComVLM)

## 1. Metadata
- **Title**: Progressive Semantic Communication for Efficient Edge-Cloud Vision-Language Models
- **Authors**: Cyril Shih-Huan Hsu (Univ. of Amsterdam), Wig Yuan-Cheng Cheng (Open-EP), Chrysa Papagianni (Univ. of Amsterdam)
- **Venue / Year**: Accepted at *IEEE GLOBECOM 2026* (`cs.LG`, Aug 2026)
- **arXiv Link**: [https://arxiv.org/abs/2604.26508](https://arxiv.org/abs/2604.26508)

---

## 2. Problem & Motivation
- Running full Vision-Language Models (VLMs) on low-power edge SoCs exceeds compute/memory budgets, while offloading raw images to cloud GPUs suffers prohibitive uplink latency under constrained wireless links (e.g., `1 Mbps`).
- Existing edge-cloud VLM partitioning schemes transmit fixed-size features or retransmit entire higher-resolution representations independently upon uncertainty, incurring $O(K^2)$ cumulative bandwidth overhead across $K$ refinement levels instead of reusing already-received prefixes.

---

## 3. Architecture, Formulation & Algorithms
- **Plug-and-Play Meta AutoEncoder (MetaAE)**: A lightweight 2-layer Transformer autoencoder (`576` hidden dim, trained on 50k unlabeled COCO images while keeping the backbone VLM completely frozen) compresses visual tokens into an ordered sequence $r = (r_1, \dots, r_K)$.
- **Prefix Masking & Monotonic Refinement (Propositions 1–3)**:
  - Training randomly samples Latent Transmission Levels $\ell \in \{25\%, 50\%, 75\%, 100\%\}$ and zero-masks trailing tokens, imparting $K - i + 1$ gradient paths to token $i$ so leading tokens capture coarse scene semantics while trailing tokens refine detail.
  - Cumulative incremental transmission scales linearly $O(K)$ ($Kb$) versus quadratic $O(K^2)$ ($\frac{K(K+1)}{2}b$) for non-progressive retransmission.
- **Semantic Quality-Aware Closed-Loop Control**: A prepended learnable error token predicts reconstruction MSE $\hat{e}(\ell)$ mapped to $q(\ell) = \exp(-c \cdot \hat{e}(\ell)) \in [0, 1]$, letting the receiver stop early once $q(\ell) \ge \epsilon$.

---

## 4. Experimental Setup & Quantitative Findings
- **Hardware Testbed**: Custom NXP i.MX95 edge board (6-core Cortex-A55 + 2 TOPS Neutron NPU) + RTX 2080 Super cloud server running 4-bit `SmolVLM-256M`, shaped via Linux `tc tbf` (`1 Mbps` rate, `32 kbit` burst, `200 ms` latency).
- **COCO Captioning & POPE (1,000 test instances × 10 runs)**:
  - At **`25%` LTL ratio**, transmission delay drops by **`75%`** while incurring **`< 5%` Semantic Consistency (SC) degradation** (`SC > 80%`).
  - Quality proxy $q(\ell)$ achieves **`SRCC = 1.0`** rank correlation with downstream COCO Semantic Consistency.
  - **Table III (worst-case 100% LTL, `1 Mbps`)**: Edge-Cloud E2E delay `6.94 s` vs. Full Edge `7.98 s` (`625 MB` RAM, `23.31 J`) and Full Cloud `9.32 s` (`8.75 s` network delay); Edge-Cloud cuts edge RAM to `344 MB` and NPU energy to `11.27 J`, with MetaAE adding only `0.01 s` and `0.35%` energy overhead.

---

## 5. Critical Assessment & Limitations
- Prototype serializes latent segments into JSON over HTTP/Flask REST requests, adding heavy text serialization, TCP handshake/HOL overhead, and full RTT stalls between progressive rounds.
- Running progressive streaming over a binary AEAD UDP/SHM overlay eliminates JSON bloat and allows the receiver to decode incrementally as fragments arrive in one flight.

---

## 6. Protocol & Systems Takeaways for Hermes-Net (`v0.9.0`)
1. **Zero-Wire-Change Progressive Prefix Delivery (`DeliveryPolicy::ProgressivePrefix`)**: In `ReassemblyBuffer`, when a large fragmented `LatentTensor` crosses configured contiguous prefix milestones (e.g., `step_ratio = 0.25`: `25% -> 50% -> 75% -> 100%`), `HermesPort` can emit incremental `ReceivedPacket` snapshots *immediately upon fragment arrival* (without waiting for `assembly_timeout`), letting edge-cloud VLM/VLA decoders start inference or early-stop as soon as `q(ℓ) >= ε`!
2. **Reinforces Mechanism/Policy Separation**: MetaAE stays in user-space PyTorch/ONNX while Hermes-Net provides binary zero-copy progressive fragment delivery + exact `DeliveryMeta` byte boundaries.
