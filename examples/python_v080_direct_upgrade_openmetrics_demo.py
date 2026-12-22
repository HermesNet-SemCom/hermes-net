#!/usr/bin/env python3
"""Hermes-Net v0.8.0 Python Demo:
- Automatic UDP NAT Hole-Punching & Relay-to-Direct P2P Upgrade (`direct_upgrades_completed`)
- Post-upgrade direct P2P data delivery completely bypassing `PyRelayServer`
- Zero-dependency Prometheus / OpenMetrics 1.0 telemetry export (`render_openmetrics()`)
"""

import time
import numpy as np

from hermes_net import DlpackTensor, PyHermesPort, PyRelayServer


def main() -> None:
    relay = PyRelayServer("127.0.0.1:0")
    print(f"[Relay] Started zero-knowledge relay at {relay.local_addr}")

    port_b = PyHermesPort(
        node_name="edge_agent_b",
        task_id=801,
        listen_addr="127.0.0.1:0",
        relay_addr=relay.local_addr,
        direct_upgrade_interval_ms=150,
    )
    port_a = PyHermesPort(
        node_name="edge_agent_a",
        task_id=801,
        listen_addr="127.0.0.1:0",
        peer_addr=port_b.local_addr,  # Bootstraps strictly via "relay://<64-hex>"
        relay_addr=relay.local_addr,
        direct_upgrade_interval_ms=150,
    )

    events_a = port_a.subscribe_events()
    port_a.wait_ready(timeout_ms=3000)
    port_b.wait_ready(timeout_ms=3000)

    # Wait for automatic encrypted EndpointOffer + DirectProbe hole-punching upgrade!
    upgraded_event = None
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        ev = events_a.recv(timeout_ms=200)
        if ev and ev["kind"] == "address_migrated" and not ev["new_addr"].startswith("relay://"):
            upgraded_event = ev
            break
    assert upgraded_event is not None, "Expected automatic relay:// -> direct IP:port upgrade"
    print(
        f"[NAT Upgrade] A migrated automatically: {upgraded_event['old_addr'][:24]}... "
        f"-> {upgraded_event['new_addr']}"
    )

    # Give symmetric ack a moment to finish on B, then verify traffic bypasses the relay.
    time.sleep(0.1)
    forwarded_before = relay.stats()["frames_forwarded"]

    tx = np.linspace(-1.0, 1.0, 512, dtype=np.float32).reshape(1, 512)
    port_a.send_tensor(tx)
    pkt = port_b.recv_packet(timeout_ms=3000, as_dlpack=True)
    assert isinstance(pkt["payload"], DlpackTensor)
    assert np.allclose(np.from_dlpack(pkt["payload"]), tx)
    assert relay.stats()["frames_forwarded"] == forwarded_before

    # Verify zero-dependency Prometheus / OpenMetrics exposition on both Port & Relay.
    port_om = port_a.render_openmetrics()
    relay_om = relay.render_openmetrics()
    assert "hermes_direct_upgrades_completed_total 1" in port_om
    assert "hermes_active_peers 1" in port_om
    assert "hermes_relay_active_peers 2" in relay_om
    assert port_a.stats()["direct_upgrades_completed"] >= 1

    print(
        f"[OpenMetrics] Exported {len(port_om.splitlines())} port lines & "
        f"{len(relay_om.splitlines())} relay lines; post-upgrade relay_forwarded_delta=0"
    )
    relay.stop()
    print("ALL v0.8.0 PYTHON DIRECT UPGRADE + OPENMETRICS CHECKS PASSED!")


if __name__ == "__main__":
    main()
