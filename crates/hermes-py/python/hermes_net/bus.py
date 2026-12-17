"""Lightweight AI/MARL/VLA semantic communication bus layered over ``PyHermesPort``.

Implements two research-backed adapter patterns without coupling policy into the Rust kernel:

- **ISC3 (arXiv:2505.03127)**: Event-triggered AoIS outbound gating tracking real transmission
  duty cycle (``eta_dc``) plus receiver-side non-blocking state continuity (hold-last-state or
  user-provided ``predictor(prev_state, silence_ms)``) during silent intervals.
- **ComVLA (arXiv:2609.07838) & RQ-NAC (arXiv:2610.10886)**: Channel-budget representation
  adaptation mapping per-peer or coverage-quantile ``link_advice()`` onto ``fp32`` / ``fp16`` /
  ``int8`` quantization and ISFR prefix truncation ratios.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from ._native import PyHermesPort, PySemanticGate

StatePredictor = Callable[[Any, float], Any]


@dataclass
class PeerStateEntry:
    """Latest semantic state cached for a remote peer."""

    source_node: bytes
    payload: Any
    task_id: int
    sequence_id: int
    received_at_monotonic: float
    packet_timestamp_ms: int


class SemanticAgentBus:
    """Thin MARL / embodied-VLA adapter combining ``PyHermesPort`` and ``PySemanticGate``.

    Parameters
    ----------
    port:
        Underlying authenticated ``PyHermesPort`` instance.
    gate:
        Optional ``PySemanticGate`` for AoIS event-triggered outbound gating.
    auto_adapt:
        When ``True``, automatically selects quantization and ISFR prefix ratio from live
        ``port.link_advice()`` using ``coverage_quantile``.
    coverage_quantile:
        RQ-NAC multicast coverage target in ``(0.0, 1.0]`` (default ``0.9``). Selects the
        ``ceil(coverage_quantile * N)``-th worst peer's link advice rather than letting a single
        extreme outlier throttle the entire multicast mesh.
    predictor:
        Optional ISC3 receiver state predictor ``fn(prev_payload, silence_ms) -> predicted_payload``
        invoked by :meth:`get_peer_state` when no new frame has arrived within ``silence_ms``.
    as_dlpack:
        If ``True``, received latent tensors are kept as zero-copy ``DlpackTensor`` objects
        ready for ``torch.from_dlpack`` / ``numpy.from_dlpack`` / ``jax.dlpack.from_dlpack``.
    """

    def __init__(
        self,
        port: PyHermesPort,
        gate: Optional[PySemanticGate] = None,
        *,
        auto_adapt: bool = True,
        coverage_quantile: float = 0.9,
        predictor: Optional[StatePredictor] = None,
        as_dlpack: bool = False,
    ) -> None:
        if not (0.0 < coverage_quantile <= 1.0):
            raise ValueError(
                f"coverage_quantile must be in (0.0, 1.0], got {coverage_quantile}"
            )
        self.port = port
        self.gate = gate
        self.auto_adapt = auto_adapt
        self.coverage_quantile = coverage_quantile
        self.predictor = predictor
        self.as_dlpack = as_dlpack

        self._peer_states: Dict[bytes, PeerStateEntry] = {}
        self._steps_evaluated: int = 0
        self._steps_sent: int = 0
        self._steps_suppressed: int = 0
        self._estimated_bytes_saved: int = 0

    def _select_abr_tier(
        self, peer_node_id: Optional[bytes]
    ) -> Tuple[Optional[str], Optional[float]]:
        """Selects (quantize, prefix_ratio) via peer-specific or RQ-NAC coverage-quantile ABR."""
        advices = self.port.link_advice()
        if not advices:
            return None, None

        if peer_node_id is not None:
            for item in advices:
                if bytes(item["peer_node_id"]) == peer_node_id:
                    prefix = float(item["prefix_ratio"])
                    return str(item["quantize"]), (prefix if prefix < 1.0 else None)
            return None, None

        # Rank peers from best to worst (loss_rate, srtt_ms); pick coverage_quantile rank.
        ranked = sorted(
            advices,
            key=lambda a: (float(a["loss_rate"]), float(a["srtt_ms"])),
        )
        idx = min(
            len(ranked) - 1,
            max(0, math.ceil(self.coverage_quantile * len(ranked)) - 1),
        )
        chosen = ranked[idx]
        prefix = float(chosen["prefix_ratio"])
        return str(chosen["quantize"]), (prefix if prefix < 1.0 else None)

    @staticmethod
    def _estimate_tensor_bytes(tensor: Any) -> int:
        nbytes = getattr(tensor, "nbytes", None)
        if isinstance(nbytes, int):
            return nbytes
        if hasattr(tensor, "element_size") and hasattr(tensor, "nelement"):
            try:
                return int(tensor.element_size()) * int(tensor.nelement())
            except Exception:
                return 0
        return 0

    def publish_state(
        self,
        tensor: Any,
        *,
        task_id: Optional[int] = None,
        peer_node_id: Optional[bytes] = None,
        compress: Optional[bool] = None,
        quantize: Optional[str] = None,
        prefix_ratio: Optional[float] = None,
        critical: bool = False,
        priority: int = 128,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Evaluates AoIS semantic gating (if configured) and transmits ``tensor`` when warranted.

        Returns a telemetry dict with ``sent``, ``aois_score``, ``cosine_similarity``,
        ``quantize``, ``prefix_ratio``, and ``duty_cycle``.
        """
        self._steps_evaluated += 1
        est_bytes = self._estimate_tensor_bytes(tensor)

        eff_quantize = quantize
        eff_prefix = prefix_ratio
        if self.auto_adapt and not critical and (eff_quantize is None or eff_prefix is None):
            abr_q, abr_p = self._select_abr_tier(peer_node_id)
            if eff_quantize is None:
                eff_quantize = abr_q
            if eff_prefix is None:
                eff_prefix = abr_p

        cost_bytes = est_bytes
        if eff_quantize == "fp16":
            cost_bytes = max(1, est_bytes // 2)
        elif eff_quantize in ("int8", "qint8"):
            cost_bytes = max(1, est_bytes // 4)
        if eff_prefix is not None and 0.0 < eff_prefix < 1.0:
            cost_bytes = max(1, int(math.ceil(cost_bytes * eff_prefix)))

        aois_score = 0.0
        cosine_sim = 1.0
        should_send = True
        if self.gate is not None and not critical and not force:
            decision = self.gate.evaluate(
                tensor, cost_bytes=cost_bytes if cost_bytes > 0 else None
            )
            should_send = bool(decision["should_send"])
            aois_score = float(decision["aois_score"])
            cosine_sim = float(decision["cosine_similarity"])

        if should_send:
            self.port.send_tensor(
                tensor,
                task_id=task_id,
                compress=compress,
                quantize=eff_quantize,
                critical=critical,
                peer_node_id=list(peer_node_id) if peer_node_id is not None else None,
                prefix_ratio=eff_prefix,
                auto_adapt=False,
                priority=priority,
            )
            self._steps_sent += 1
        else:
            self._steps_suppressed += 1
            self._estimated_bytes_saved += cost_bytes

        return {
            "sent": should_send,
            "aois_score": aois_score,
            "cosine_similarity": cosine_sim,
            "quantize": eff_quantize or "fp32",
            "prefix_ratio": eff_prefix if eff_prefix is not None else 1.0,
            "duty_cycle": self.duty_cycle,
        }

    def poll_inbound(
        self,
        *,
        max_packets: int = 64,
        first_timeout_ms: int = 0,
    ) -> int:
        """Drains up to ``max_packets`` inbound semantic packets into the per-peer state cache.

        Returns the number of packets ingested during this poll call.
        """
        ingested = 0
        for i in range(max_packets):
            timeout_ms = first_timeout_ms if i == 0 else 0
            try:
                pkt = self.port.recv_packet(
                    timeout_ms=timeout_ms, as_dlpack=self.as_dlpack
                )
            except TimeoutError:
                break

            src = bytes(pkt["source_node"])
            self._peer_states[src] = PeerStateEntry(
                source_node=src,
                payload=pkt["payload"],
                task_id=int(pkt["task_id"]),
                sequence_id=int(pkt["sequence_id"]),
                received_at_monotonic=time.monotonic(),
                packet_timestamp_ms=int(pkt["timestamp_ms"]),
            )
            ingested += 1
        return ingested

    def get_peer_state(
        self,
        peer_node_id: bytes,
        *,
        use_predictor: bool = True,
    ) -> Optional[Any]:
        """Returns the latest (or ISC3-predicted) semantic state for ``peer_node_id``."""
        entry = self._peer_states.get(peer_node_id)
        if entry is None:
            return None
        silence_ms = (time.monotonic() - entry.received_at_monotonic) * 1000.0
        if use_predictor and self.predictor is not None and silence_ms > 0.0:
            return self.predictor(entry.payload, silence_ms)
        return entry.payload

    def get_all_states(self, *, use_predictor: bool = True) -> Dict[bytes, Any]:
        """Returns a dict mapping each known ``peer_node_id`` to its latest/predicted state."""
        now = time.monotonic()
        result: Dict[bytes, Any] = {}
        for node_id, entry in self._peer_states.items():
            silence_ms = (now - entry.received_at_monotonic) * 1000.0
            if use_predictor and self.predictor is not None and silence_ms > 0.0:
                result[node_id] = self.predictor(entry.payload, silence_ms)
            else:
                result[node_id] = entry.payload
        return result

    @property
    def duty_cycle(self) -> float:
        """Observed outbound transmission duty cycle ``steps_sent / steps_evaluated`` in ``[0, 1]``."""
        if self._steps_evaluated == 0:
            return 0.0
        return self._steps_sent / self._steps_evaluated

    def metrics(self) -> Dict[str, Any]:
        """Returns bus-level ISC3 duty-cycle, suppression, and cached-peer telemetry."""
        return {
            "steps_evaluated": self._steps_evaluated,
            "steps_sent": self._steps_sent,
            "steps_suppressed": self._steps_suppressed,
            "duty_cycle": self.duty_cycle,
            "estimated_bytes_saved": self._estimated_bytes_saved,
            "cached_peers": len(self._peer_states),
        }

    def reset_metrics(self) -> None:
        """Resets duty-cycle counters and optionally drains the underlying semantic gate."""
        self._steps_evaluated = 0
        self._steps_sent = 0
        self._steps_suppressed = 0
        self._estimated_bytes_saved = 0
        if self.gate is not None:
            self.gate.reset()
