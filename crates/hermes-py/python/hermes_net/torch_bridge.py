"""GPU-aware DLPack & host-pinned staging bridge for PyTorch / NumPy / JAX tensors.

Provides a lightweight, zero-hard-dependency staging path for embodied-VLA and MARL agents
running on CPU, CUDA, or Apple Silicon MPS devices without coupling PyTorch into the Rust kernel:

- :func:`stage_tensor_for_send`: converts a CPU/CUDA/MPS tensor (or DLPack producer) into a
  C-contiguous host ``numpy.ndarray`` ready for :meth:`PyHermesPort.send_tensor`, using
  non-blocking host-pinned DMA when ``non_blocking=True`` on CUDA.
- :func:`restore_tensor_to_device`: zero-copy imports a received :class:`DlpackTensor` (or
  ``numpy.ndarray``) into PyTorch (when installed) and optionally transfers it to ``device``
  (e.g. ``"cuda:0"``, ``"mps"``, or ``"cpu"``), gracefully falling back to NumPy when PyTorch
  is not installed.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def _try_import_torch() -> Optional[Any]:
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except Exception:
        return None


def stage_tensor_for_send(tensor: Any, *, non_blocking: bool = False) -> np.ndarray:
    """Stages a NumPy array, PyTorch CPU/CUDA/MPS tensor, or DLPack object onto contiguous host memory.

    Parameters
    ----------
    tensor:
        Input ``numpy.ndarray``, ``torch.Tensor``, or any object implementing ``__dlpack__``.
    non_blocking:
        When ``True`` and ``tensor`` resides on a CUDA device, stages into pinned host memory
        with ``non_blocking=True`` before exposing the contiguous host view.
    """
    if isinstance(tensor, np.ndarray):
        return np.ascontiguousarray(tensor)

    torch = _try_import_torch()
    if torch is not None and isinstance(tensor, torch.Tensor):
        t = tensor.detach()
        if t.device.type != "cpu":
            if t.device.type == "cuda" and non_blocking:
                host = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
                host.copy_(t, non_blocking=True)
                torch.cuda.current_stream(t.device).synchronize()
                t = host
            else:
                t = t.to(device="cpu", non_blocking=False)
        return np.ascontiguousarray(t.contiguous().numpy())

    if hasattr(tensor, "__dlpack__"):
        return np.ascontiguousarray(np.from_dlpack(tensor))

    return np.ascontiguousarray(np.asarray(tensor))


def restore_tensor_to_device(
    payload: Any,
    device: Optional[Any] = None,
    *,
    non_blocking: bool = False,
) -> Any:
    """Restores a received ``DlpackTensor`` or ``numpy.ndarray`` onto CPU/CUDA/MPS via zero-copy DLPack.

    When PyTorch is installed, returns a ``torch.Tensor`` (transferred to ``device`` when given).
    When PyTorch is not installed and ``device`` is ``None`` or ``"cpu"``, returns a zero-copy
    ``numpy.ndarray`` via ``numpy.from_dlpack``.
    """
    torch = _try_import_torch()
    if torch is not None:
        if hasattr(payload, "__dlpack__"):
            t = torch.from_dlpack(payload)
        elif isinstance(payload, np.ndarray):
            arr = payload if payload.flags.writeable else payload.copy()
            t = torch.from_numpy(arr)
        elif isinstance(payload, torch.Tensor):
            t = payload
        else:
            t = torch.as_tensor(payload)

        if device is not None:
            target = torch.device(device)
            if t.device != target:
                if target.type == "cuda" and non_blocking and t.device.type == "cpu":
                    t = t.pin_memory().to(target, non_blocking=True)
                else:
                    t = t.to(target, non_blocking=non_blocking)
        return t

    if device is not None and str(device).lower() not in ("cpu",):
        raise RuntimeError(
            f"cannot restore tensor to accelerator device '{device}' because PyTorch is not installed"
        )
    if isinstance(payload, np.ndarray):
        return payload
    if hasattr(payload, "__dlpack__"):
        return np.from_dlpack(payload)
    return np.asarray(payload)
