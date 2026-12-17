//! Zero-copy DLPack / NumPy / PyTorch contiguous memory slice conversions + online
//! FP16/QINT8 quantization and ISFR prefix truncation support for `hermes-py`.

use bytes::Bytes;
use hermes_net_core::{
    dequantize_fp16_to_fp32, dequantize_qint8_to_fp32, expand_prefix_fp16_to_fp32,
    expand_prefix_fp32, quantize_fp32_to_fp16, quantize_fp32_to_qint8, truncate_prefix_fp16,
    truncate_prefix_fp32, SemanticPayload, DTYPE_FP16, DTYPE_FP16_PREFIX, DTYPE_FP32,
    DTYPE_FP32_PREFIX, DTYPE_INT8, DTYPE_QINT8_SYM,
};
use numpy::ndarray::IxDyn;
use numpy::{PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::dlpack::{
    non_cpu_device_error, with_dlpack_cpu_bytes, DlpackSkipReason, DlpackTensor,
};

/// Packs a dynamic tensor shape (`1..=4` dimensions) into Hermes-Net's fixed `[u16; 4]` header.
///
/// Unused trailing axes are padded with `0` so the original rank is restored losslessly on decode.
pub fn pack_shape(shape: &[usize]) -> PyResult<[u16; 4]> {
    if shape.is_empty() || shape.len() > 4 {
        return Err(PyValueError::new_err(format!(
            "Hermes-Net LatentTensor supports 1..=4 dimensions, got {}D shape {:?}",
            shape.len(),
            shape
        )));
    }
    let mut dims = [0u16; 4];
    for (i, &dim) in shape.iter().enumerate() {
        dims[i] = u16::try_from(dim).map_err(|_| {
            PyValueError::new_err(format!(
                "tensor dimension {dim} at axis {i} exceeds u16::MAX (65535)"
            ))
        })?;
    }
    Ok(dims)
}

/// Restores a dynamic `Vec<usize>` shape from a packed `[u16; 4]` dimension array.
pub fn unpack_shape(dims: [u16; 4]) -> Vec<usize> {
    let rank = dims
        .iter()
        .rposition(|&d| d != 0)
        .map(|idx| idx + 1)
        .unwrap_or(1);
    dims[..rank].iter().map(|&d| d as usize).collect()
}

/// Extracts a flat `Vec<f32>` from any CPU DLPack tensor (`torch.Tensor`, `numpy.ndarray`,
/// `jax.Array`), C-contiguous NumPy `ndarray`, or PyTorch `Tensor` (used by `PySemanticGate`).
pub fn py_tensor_to_f32_vec(tensor: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    // 1. Standard zero-copy DLPack CPU fast path (PyTorch CPU, NumPy >= 1.22, JAX CPU, DlpackTensor)
    match with_dlpack_cpu_bytes(tensor, |_shape, dtype, raw_bytes| {
        if dtype != DTYPE_FP32 {
            return Err(PyTypeError::new_err(
                "PySemanticGate.evaluate expects a float32 tensor",
            ));
        }
        let out = raw_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok(out)
    }) {
        Ok(Ok(vec)) => return Ok(vec),
        Ok(Err(DlpackSkipReason::NotDlpack)) => {}
        Ok(Err(DlpackSkipReason::NonCpuDevice {
            device_type,
            device_id,
        })) => {
            if tensor.hasattr("detach")? && tensor.hasattr("cpu")? && tensor.hasattr("contiguous")?
            {
                let host = tensor
                    .call_method0("detach")?
                    .call_method0("cpu")?
                    .call_method0("contiguous")?;
                return py_tensor_to_f32_vec(&host);
            }
            return Err(non_cpu_device_error(device_type, device_id));
        }
        Err(err) => return Err(err),
    }

    // 2. Direct NumPy fallback (older NumPy versions without __dlpack__)
    if let Ok(array) = tensor.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let slice = array.as_slice().map_err(|_| {
            PyValueError::new_err(
                "tensor memory is not C-contiguous; call np.ascontiguousarray(tensor) first",
            )
        })?;
        return Ok(slice.to_vec());
    }

    // 3. Duck-typed PyTorch fallback
    if tensor.hasattr("detach")? && tensor.hasattr("cpu")? && tensor.hasattr("numpy")? {
        let np_obj = tensor
            .call_method0("detach")?
            .call_method0("cpu")?
            .call_method0("numpy")?;
        if let Ok(array) = np_obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            let slice = array.as_slice().map_err(|_| {
                PyValueError::new_err(
                    "tensor memory is not C-contiguous; call tensor.contiguous() first",
                )
            })?;
            return Ok(slice.to_vec());
        }
    }

    Err(PyTypeError::new_err(
        "expected a C-contiguous float32 DLPack tensor, numpy.ndarray, or torch.Tensor",
    ))
}

/// Extracts a contiguous tensor payload from any CPU DLPack producer (`torch.Tensor`,
/// `numpy.ndarray`, `jax.Array`, `DlpackTensor`), NumPy `ndarray`, or PyTorch `Tensor`,
/// optionally applying online `fp16` / symmetric `int8` quantization and ISFR prefix truncation.
pub fn py_tensor_to_latent(
    tensor: &Bound<'_, PyAny>,
    quantize: Option<&str>,
    prefix_ratio: Option<f32>,
) -> PyResult<([u16; 4], u8, Bytes)> {
    // 1. Standard zero-copy DLPack CPU fast path
    match with_dlpack_cpu_bytes(tensor, |shape, dtype, raw_bytes| {
        raw_tensor_slice_to_latent(shape, dtype, raw_bytes, quantize, prefix_ratio)
    }) {
        Ok(Ok(latent)) => return Ok(latent),
        Ok(Err(DlpackSkipReason::NotDlpack)) => {}
        Ok(Err(DlpackSkipReason::NonCpuDevice {
            device_type,
            device_id,
        })) => {
            if tensor.hasattr("detach")? && tensor.hasattr("cpu")? && tensor.hasattr("contiguous")?
            {
                let host = tensor
                    .call_method0("detach")?
                    .call_method0("cpu")?
                    .call_method0("contiguous")?;
                return py_tensor_to_latent(&host, quantize, prefix_ratio);
            }
            return Err(non_cpu_device_error(device_type, device_id));
        }
        Err(err) => return Err(err),
    }

    // 2. Direct NumPy float32 fallback
    if let Ok(array) = tensor.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        let shape = array.shape().to_vec();
        let slice = array.as_slice().map_err(|_| {
            PyValueError::new_err(
                "tensor memory is not C-contiguous; call np.ascontiguousarray(tensor) first",
            )
        })?;
        let raw_slice = unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
        };
        return raw_tensor_slice_to_latent(&shape, DTYPE_FP32, raw_slice, quantize, prefix_ratio);
    }

    // 3. Direct NumPy int8 fallback
    if let Ok(array) = tensor.extract::<PyReadonlyArrayDyn<'_, i8>>() {
        let shape = array.shape().to_vec();
        let slice = array.as_slice().map_err(|_| {
            PyValueError::new_err(
                "tensor memory is not C-contiguous; call np.ascontiguousarray(tensor) first",
            )
        })?;
        let raw_slice = unsafe {
            std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
        };
        return raw_tensor_slice_to_latent(&shape, DTYPE_INT8, raw_slice, quantize, prefix_ratio);
    }

    // 4. Duck-typed PyTorch fallback
    if tensor.hasattr("detach")? && tensor.hasattr("cpu")? && tensor.hasattr("numpy")? {
        let np_obj = tensor
            .call_method0("detach")?
            .call_method0("cpu")?
            .call_method0("numpy")?;
        if let Ok(array) = np_obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            let shape = array.shape().to_vec();
            let slice = array.as_slice().map_err(|_| {
                PyValueError::new_err(
                    "tensor memory is not C-contiguous; call tensor.contiguous() first",
                )
            })?;
            let raw_slice = unsafe {
                std::slice::from_raw_parts(
                    slice.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(slice),
                )
            };
            return raw_tensor_slice_to_latent(
                &shape,
                DTYPE_FP32,
                raw_slice,
                quantize,
                prefix_ratio,
            );
        }
    }

    Err(PyTypeError::new_err(
        "expected a C-contiguous float32/int8 DLPack tensor, numpy.ndarray, or torch.Tensor",
    ))
}

fn raw_tensor_slice_to_latent(
    shape: &[usize],
    input_dtype: u8,
    raw_slice: &[u8],
    quantize: Option<&str>,
    prefix_ratio: Option<f32>,
) -> PyResult<([u16; 4], u8, Bytes)> {
    let dims = pack_shape(shape)?;
    if input_dtype == DTYPE_INT8 {
        if quantize.is_some() || prefix_ratio.is_some_and(|r| r < 1.0) {
            return Err(PyValueError::new_err(
                "quantize/prefix_ratio options are only supported for float32 input tensors",
            ));
        }
        return Ok((dims, DTYPE_INT8, Bytes::copy_from_slice(raw_slice)));
    }

    let trunc = prefix_ratio.filter(|&r| r < 1.0);
    match (quantize, trunc) {
        (None | Some("fp32"), None) => Ok((dims, DTYPE_FP32, Bytes::copy_from_slice(raw_slice))),
        (None | Some("fp32"), Some(ratio)) => {
            let bytes = truncate_prefix_fp32(raw_slice, ratio)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((dims, DTYPE_FP32_PREFIX, bytes))
        }
        (Some("fp16"), None) => {
            let bytes = quantize_fp32_to_fp16(raw_slice)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((dims, DTYPE_FP16, bytes))
        }
        (Some("fp16"), Some(ratio)) => {
            let bytes = truncate_prefix_fp16(raw_slice, ratio)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((dims, DTYPE_FP16_PREFIX, bytes))
        }
        (Some("int8") | Some("qint8"), None) => {
            let bytes = quantize_fp32_to_qint8(raw_slice)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((dims, DTYPE_QINT8_SYM, bytes))
        }
        (Some("int8") | Some("qint8"), Some(ratio)) => {
            let total_elems = raw_slice.len() / 4;
            if total_elems == 0 {
                let bytes = quantize_fp32_to_qint8(&[])
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                return Ok((dims, DTYPE_QINT8_SYM, bytes));
            }
            let keep_elems = ((total_elems as f32 * ratio.clamp(0.0, 1.0)).ceil() as usize)
                .clamp(1, total_elems);
            let mut masked = vec![0u8; raw_slice.len()];
            let keep_bytes = (keep_elems * 4).min(raw_slice.len());
            masked[..keep_bytes].copy_from_slice(&raw_slice[..keep_bytes]);
            let bytes = quantize_fp32_to_qint8(&masked)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((dims, DTYPE_QINT8_SYM, bytes))
        }
        (Some(other), _) => Err(PyValueError::new_err(format!(
            "unsupported quantize mode '{other}'; expected None, 'fp32', 'fp16', or 'int8'"
        ))),
    }
}

/// Converts a decoded [`SemanticPayload`] into a Python object:
/// - `LatentTensor`: `numpy.ndarray` (when `as_dlpack=False`) or zero-copy [`DlpackTensor`]
///   (when `as_dlpack=True`, auto-dequantizing FP16/QINT8/prefix payloads into `float32`).
/// - `DiscreteTokens`: `list[int]`
/// - `RawBytes`: `bytes`
pub fn payload_to_py<'py>(
    py: Python<'py>,
    payload: SemanticPayload,
    as_dlpack: bool,
) -> PyResult<Bound<'py, PyAny>> {
    match payload {
        SemanticPayload::LatentTensor {
            dims,
            dtype,
            raw_bytes,
        } => {
            let shape = unpack_shape(dims);
            let numel: usize = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| PyValueError::new_err("tensor shape element count overflow"))?;

            let (resolved_dtype, resolved_bytes) = match dtype {
                DTYPE_FP32 => (DTYPE_FP32, raw_bytes),
                DTYPE_FP32_PREFIX => (
                    DTYPE_FP32,
                    expand_prefix_fp32(&raw_bytes, numel)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                ),
                DTYPE_FP16 => (
                    DTYPE_FP32,
                    dequantize_fp16_to_fp32(&raw_bytes)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                ),
                DTYPE_FP16_PREFIX => (
                    DTYPE_FP32,
                    expand_prefix_fp16_to_fp32(&raw_bytes, numel)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                ),
                DTYPE_QINT8_SYM => (
                    DTYPE_FP32,
                    dequantize_qint8_to_fp32(&raw_bytes)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                ),
                DTYPE_INT8 => (DTYPE_INT8, raw_bytes),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported tensor dtype code {other} for Python conversion"
                    )));
                }
            };

            if as_dlpack {
                let dl = match resolved_dtype {
                    DTYPE_INT8 => DlpackTensor::from_int8_bytes(shape, resolved_bytes)?,
                    _ => DlpackTensor::from_fp32_bytes(shape, resolved_bytes)?,
                };
                return Ok(Py::new(py, dl)?.into_bound(py).into_any());
            }

            match resolved_dtype {
                DTYPE_INT8 => {
                    if resolved_bytes.len() != numel {
                        return Err(PyValueError::new_err(format!(
                            "INT8 tensor length mismatch for shape {shape:?}: expected {numel} bytes, got {}",
                            resolved_bytes.len()
                        )));
                    }
                    let arr = PyArrayDyn::<i8>::zeros_bound(py, IxDyn(&shape), false);
                    unsafe {
                        let dst = arr.as_slice_mut().map_err(|e| {
                            PyValueError::new_err(format!("failed accessing NumPy buffer: {e}"))
                        })?;
                        std::ptr::copy_nonoverlapping(
                            resolved_bytes.as_ptr(),
                            dst.as_mut_ptr().cast::<u8>(),
                            resolved_bytes.len(),
                        );
                    }
                    Ok(arr.into_any())
                }
                _ => fp32_bytes_to_numpy(py, &shape, numel, &resolved_bytes),
            }
        }
        SemanticPayload::DiscreteTokens(tokens) => Ok(tokens.into_py(py).into_bound(py)),
        SemanticPayload::RawBytes(raw) => Ok(PyBytes::new_bound(py, &raw).into_any()),
    }
}

fn fp32_bytes_to_numpy<'py>(
    py: Python<'py>,
    shape: &[usize],
    numel: usize,
    raw_bytes: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    let expected_bytes = numel
        .checked_mul(4)
        .ok_or_else(|| PyValueError::new_err("FP32 tensor byte length overflow"))?;
    if raw_bytes.len() != expected_bytes {
        return Err(PyValueError::new_err(format!(
            "FP32 tensor length mismatch for shape {shape:?}: expected {expected_bytes} bytes, got {}",
            raw_bytes.len()
        )));
    }

    let arr = PyArrayDyn::<f32>::zeros_bound(py, IxDyn(shape), false);
    // SAFETY: `arr` is freshly allocated, exclusively owned, and C-contiguous (`is_fortran = false`).
    unsafe {
        let dst = arr
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(format!("failed accessing NumPy buffer: {e}")))?;
        std::ptr::copy_nonoverlapping(
            raw_bytes.as_ptr(),
            dst.as_mut_ptr().cast::<u8>(),
            raw_bytes.len(),
        );
    }
    Ok(arr.into_any())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_pack_and_unpack_roundtrip() {
        assert_eq!(pack_shape(&[128]).unwrap(), [128, 0, 0, 0]);
        assert_eq!(unpack_shape([128, 0, 0, 0]), vec![128]);

        assert_eq!(pack_shape(&[1, 128]).unwrap(), [1, 128, 0, 0]);
        assert_eq!(unpack_shape([1, 128, 0, 0]), vec![1, 128]);

        assert_eq!(pack_shape(&[2, 3, 4, 5]).unwrap(), [2, 3, 4, 5]);
        assert_eq!(unpack_shape([2, 3, 4, 5]), vec![2, 3, 4, 5]);
    }
}
