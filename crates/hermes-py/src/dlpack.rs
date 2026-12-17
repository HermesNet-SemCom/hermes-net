//! Pure-Rust standard DLPack (v0.8 / v1.0) C ABI zero-copy tensor import & export.
//!
//! Enables zero-copy CPU tensor exchange with PyTorch (`torch.Tensor`), NumPy (`numpy.ndarray`),
//! JAX (`jax.Array`), and any framework implementing `__dlpack__` / `__dlpack_device__` without
//! pulling in C++ or libtorch build dependencies.

use std::ffi::{c_char, c_void};
use std::sync::Arc;

use bytes::Bytes;
use hermes_net_core::{DTYPE_FP32, DTYPE_INT8};
use numpy::ndarray::IxDyn;
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;

/// DLPack `DLDeviceType` constants.
pub const K_DL_CPU: i32 = 1;
/// Pinned CUDA host memory (directly readable from host CPU).
pub const K_DL_CUDA_HOST: i32 = 3;
/// Pinned ROCm host memory (directly readable from host CPU).
pub const K_DL_ROCM_HOST: i32 = 11;

/// DLPack `DLDataTypeCode` constants.
pub const K_DL_INT: u8 = 0;
/// IEEE-754 floating point.
pub const K_DL_FLOAT: u8 = 2;

const DLTENSOR_NAME: &[u8] = b"dltensor\0";
const USED_DLTENSOR_NAME: &[u8] = b"used_dltensor\0";

/// Standard DLPack `DLDevice` C ABI struct.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}

/// Standard DLPack `DLDataType` C ABI struct.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}

/// Standard DLPack `DLTensor` C ABI struct.
#[repr(C)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}

/// Standard DLPack `DLManagedTensor` C ABI struct.
#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

#[inline]
fn is_cpu_readable_device(device_type: i32) -> bool {
    matches!(device_type, K_DL_CPU | K_DL_CUDA_HOST | K_DL_ROCM_HOST)
}

fn device_type_name(device_type: i32) -> &'static str {
    match device_type {
        1 => "CPU",
        2 => "CUDA",
        3 => "CUDAHost",
        4 => "OpenCL",
        7 => "Vulkan",
        8 => "Metal",
        10 => "ROCM",
        11 => "ROCMHost",
        13 => "CUDAManaged",
        14 => "OneAPI",
        15 => "WebGPU",
        _ => "Unknown",
    }
}

/// RAII guard owning a consumed `DLManagedTensor` pointer and invoking its `deleter` on drop.
struct ManagedTensorGuard(*mut DLManagedTensor);

impl Drop for ManagedTensorGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Ownership was exclusively claimed by renaming the capsule to `used_dltensor`.
            unsafe {
                if let Some(deleter) = (*self.0).deleter {
                    deleter(self.0);
                }
            }
        }
    }
}

/// Reason a Python object was not directly imported via CPU DLPack zero-copy access.
pub enum DlpackSkipReason {
    /// Object does not expose `__dlpack__` / `__dlpack_device__`.
    NotDlpack,
    /// Object exposes DLPack on a non-CPU device (e.g. CUDA / Metal / MPS).
    NonCpuDevice { device_type: i32, device_id: i32 },
}

/// Validates C-contiguity of a DLPack tensor (tolerating arbitrary strides on size-1 dimensions,
/// which NumPy and PyTorch frequently emit).
fn is_c_contiguous(shape: &[i64], strides: Option<&[i64]>) -> bool {
    let Some(strides) = strides else {
        // Per DLPack spec, NULL strides explicitly indicates compact row-major (C-contiguous).
        return true;
    };
    if shape.len() != strides.len() {
        return false;
    }
    let mut expected: i64 = 1;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim == 0 {
            return true;
        }
        if dim > 1 && stride != expected {
            return false;
        }
        expected = match expected.checked_mul(dim) {
            Some(v) => v,
            None => return false,
        };
    }
    true
}

/// Attempts zero-copy CPU inspection of any Python object implementing the standard DLPack
/// protocol (`__dlpack__` and `__dlpack_device__`), passing the raw contiguous byte view to `f`.
///
/// The underlying `DLManagedTensor` is guaranteed to remain alive for the entire duration of `f`
/// and is freed via its `deleter` immediately after `f` returns.
pub fn with_dlpack_cpu_bytes<R, F>(
    tensor: &Bound<'_, PyAny>,
    f: F,
) -> PyResult<Result<R, DlpackSkipReason>>
where
    F: FnOnce(&[usize], u8, &[u8]) -> PyResult<R>,
{
    if !tensor.hasattr("__dlpack__")? || !tensor.hasattr("__dlpack_device__")? {
        return Ok(Err(DlpackSkipReason::NotDlpack));
    }

    let (device_type, device_id): (i32, i32) =
        tensor.call_method0("__dlpack_device__")?.extract()?;
    if !is_cpu_readable_device(device_type) {
        return Ok(Err(DlpackSkipReason::NonCpuDevice {
            device_type,
            device_id,
        }));
    }

    let capsule = tensor.call_method0("__dlpack__")?;
    // SAFETY: Validate PyCapsule name `"dltensor"`, claim ownership, and mark `"used_dltensor"`.
    let managed_ptr = unsafe {
        let cap_ptr = capsule.as_ptr();
        if ffi::PyCapsule_IsValid(cap_ptr, DLTENSOR_NAME.as_ptr().cast::<c_char>()) == 0 {
            return Err(PyTypeError::new_err(
                "__dlpack__() did not return a valid 'dltensor' PyCapsule",
            ));
        }
        let raw_ptr =
            ffi::PyCapsule_GetPointer(cap_ptr, DLTENSOR_NAME.as_ptr().cast::<c_char>())
                as *mut DLManagedTensor;
        if raw_ptr.is_null() {
            return Err(PyValueError::new_err(
                "DLPack PyCapsule contained a null DLManagedTensor pointer",
            ));
        }
        if ffi::PyCapsule_SetName(cap_ptr, USED_DLTENSOR_NAME.as_ptr().cast::<c_char>()) != 0 {
            return Err(PyErr::fetch(tensor.py()));
        }
        raw_ptr
    };

    let _guard = ManagedTensorGuard(managed_ptr);
    // SAFETY: `managed_ptr` is non-null and exclusively owned until `_guard` drops.
    let dl = unsafe { &(*managed_ptr).dl_tensor };

    if !is_cpu_readable_device(dl.device.device_type) {
        return Ok(Err(DlpackSkipReason::NonCpuDevice {
            device_type: dl.device.device_type,
            device_id: dl.device.device_id,
        }));
    }

    let (hermes_dtype, itemsize): (u8, usize) = match (dl.dtype.code, dl.dtype.bits, dl.dtype.lanes)
    {
        (K_DL_FLOAT, 32, 1) => (DTYPE_FP32, 4),
        (K_DL_INT, 8, 1) => (DTYPE_INT8, 1),
        (code, bits, lanes) => {
            return Err(PyTypeError::new_err(format!(
                "unsupported DLPack dtype (code={code}, bits={bits}, lanes={lanes}); expected float32 or int8"
            )));
        }
    };

    if dl.ndim <= 0 || dl.ndim > 4 {
        return Err(PyValueError::new_err(format!(
            "Hermes-Net LatentTensor supports 1..=4 dimensions, got DLPack ndim={}",
            dl.ndim
        )));
    }
    let ndim = dl.ndim as usize;
    if dl.shape.is_null() {
        return Err(PyValueError::new_err("DLPack tensor has null shape pointer"));
    }

    // SAFETY: `dl.shape` has `ndim` valid `i64` entries per DLPack specification.
    let shape_i64 = unsafe { std::slice::from_raw_parts(dl.shape, ndim) };
    let strides_i64 = if dl.strides.is_null() {
        None
    } else {
        // SAFETY: `dl.strides`, when non-null, has `ndim` valid `i64` entries.
        Some(unsafe { std::slice::from_raw_parts(dl.strides, ndim) })
    };

    if !is_c_contiguous(shape_i64, strides_i64) {
        return Err(PyValueError::new_err(
            "DLPack tensor is not C-contiguous; call .contiguous() or np.ascontiguousarray() first",
        ));
    }

    let mut shape = Vec::with_capacity(ndim);
    let mut numel: usize = 1;
    for &dim in shape_i64 {
        if dim < 0 {
            return Err(PyValueError::new_err(format!(
                "DLPack tensor contains negative dimension {dim}"
            )));
        }
        let d = dim as usize;
        shape.push(d);
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("DLPack tensor element count overflow"))?;
    }

    let total_bytes = numel
        .checked_mul(itemsize)
        .ok_or_else(|| PyValueError::new_err("DLPack tensor byte length overflow"))?;

    let slice: &[u8] = if total_bytes == 0 {
        &[]
    } else {
        if dl.data.is_null() {
            return Err(PyValueError::new_err(
                "non-empty DLPack tensor has null data pointer",
            ));
        }
        // SAFETY: `dl.data + dl.byte_offset` points to `total_bytes` valid readable host bytes.
        unsafe {
            let base = dl.data.cast::<u8>().add(dl.byte_offset as usize);
            std::slice::from_raw_parts(base, total_bytes)
        }
    };

    Ok(Ok(f(&shape, hermes_dtype, slice)?))
}

/// Formats a clear user-facing error for non-CPU DLPack tensors that cannot be auto-moved.
pub fn non_cpu_device_error(device_type: i32, device_id: i32) -> PyErr {
    PyValueError::new_err(format!(
        "DLPack tensor resides on non-CPU device {}:{device_id}; call tensor.cpu() before sending over Hermes-Net",
        device_type_name(device_type)
    ))
}

/// Backing host buffer for [`DlpackTensor`], ensuring proper alignment for `float32` consumers
/// (PyTorch / NumPy / JAX) while staying zero-copy whenever the incoming wire buffer is already
/// aligned.
#[derive(Clone)]
enum AlignedHostBuffer {
    Bytes(Bytes),
    AlignedF32(Arc<Vec<f32>>),
}

impl AlignedHostBuffer {
    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Bytes(b) => b.as_ptr(),
            Self::AlignedF32(v) => v.as_ptr().cast::<u8>(),
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Bytes(b) => b.as_ref(),
            Self::AlignedF32(v) => unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(&**v))
            },
        }
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

struct ExportedDlpackContext {
    _buffer: AlignedHostBuffer,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

unsafe extern "C" fn exported_dlpack_deleter(self_ptr: *mut DLManagedTensor) {
    if !self_ptr.is_null() {
        let ctx_ptr = (*self_ptr).manager_ctx as *mut ExportedDlpackContext;
        if !ctx_ptr.is_null() {
            drop(Box::from_raw(ctx_ptr));
        }
        drop(Box::from_raw(self_ptr));
    }
}

unsafe extern "C" fn dlpack_capsule_destructor(capsule: *mut ffi::PyObject) {
    // Only invoke deleter if the capsule was never consumed (still named "dltensor").
    if ffi::PyCapsule_IsValid(capsule, DLTENSOR_NAME.as_ptr().cast::<c_char>()) != 0 {
        let ptr = ffi::PyCapsule_GetPointer(capsule, DLTENSOR_NAME.as_ptr().cast::<c_char>())
            as *mut DLManagedTensor;
        if !ptr.is_null() {
            if let Some(deleter) = (*ptr).deleter {
                deleter(ptr);
            }
        }
    }
}

fn compute_row_major_strides(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![1i64; shape.len()];
    let mut acc: i64 = 1;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i].max(1));
    }
    strides
}

/// Zero-copy DLPack CPU tensor returned by `PyHermesPort.recv_tensor(..., as_dlpack=True)` and
/// `recv_packet(..., as_dlpack=True)`.
///
/// Implements the standard Python DLPack producer protocol (`__dlpack__` and `__dlpack_device__`),
/// allowing `torch.from_dlpack(t)`, `numpy.from_dlpack(t)`, or `jax.dlpack.from_dlpack(t)` to
/// adopt the underlying Rust buffer without copying.
#[pyclass(name = "DlpackTensor")]
#[derive(Clone)]
pub struct DlpackTensor {
    buffer: AlignedHostBuffer,
    shape: Vec<usize>,
    dtype: u8,
}

impl DlpackTensor {
    /// Wraps decoded `float32` bytes into a 4-byte-aligned [`DlpackTensor`] (zero-copy if `raw`
    /// is already 4-byte aligned, single aligned copy otherwise).
    pub fn from_fp32_bytes(shape: Vec<usize>, raw: Bytes) -> PyResult<Self> {
        let numel: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| PyValueError::new_err("FP32 tensor element count overflow"))?;
        let expected = numel
            .checked_mul(4)
            .ok_or_else(|| PyValueError::new_err("FP32 tensor byte length overflow"))?;
        if raw.len() != expected {
            return Err(PyValueError::new_err(format!(
                "FP32 tensor length mismatch for shape {shape:?}: expected {expected} bytes, got {}",
                raw.len()
            )));
        }

        let buffer = if raw.is_empty()
            || (raw.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>())
        {
            AlignedHostBuffer::Bytes(raw)
        } else {
            let mut aligned = vec![0.0f32; numel];
            // SAFETY: `aligned` has exact length `numel * 4 == raw.len()` and exclusive ownership.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    raw.as_ptr(),
                    aligned.as_mut_ptr().cast::<u8>(),
                    raw.len(),
                );
            }
            AlignedHostBuffer::AlignedF32(Arc::new(aligned))
        };

        Ok(Self {
            buffer,
            shape,
            dtype: DTYPE_FP32,
        })
    }

    /// Wraps decoded `int8` bytes into a zero-copy [`DlpackTensor`].
    pub fn from_int8_bytes(shape: Vec<usize>, raw: Bytes) -> PyResult<Self> {
        let numel: usize = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| PyValueError::new_err("INT8 tensor element count overflow"))?;
        if raw.len() != numel {
            return Err(PyValueError::new_err(format!(
                "INT8 tensor length mismatch for shape {shape:?}: expected {numel} bytes, got {}",
                raw.len()
            )));
        }
        Ok(Self {
            buffer: AlignedHostBuffer::Bytes(raw),
            shape,
            dtype: DTYPE_INT8,
        })
    }
}

#[pymethods]
impl DlpackTensor {
    /// Tensor dimensions as a Python tuple of ints.
    #[getter]
    pub fn shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    /// Element dtype name (`"float32"` or `"int8"`).
    #[getter]
    pub fn dtype(&self) -> &'static str {
        match self.dtype {
            DTYPE_INT8 => "int8",
            _ => "float32",
        }
    }

    /// Total payload size in bytes.
    #[getter]
    pub fn nbytes(&self) -> usize {
        self.buffer.len()
    }

    /// Standard DLPack device descriptor `(kDLCPU, 0)`.
    pub fn __dlpack_device__(&self) -> (i32, i32) {
        (K_DL_CPU, 0)
    }

    /// Exports a standard `"dltensor"` `PyCapsule` sharing this buffer with zero copies.
    ///
    /// Compatible with `numpy.from_dlpack(t)`, `torch.from_dlpack(t)`, and `jax.dlpack.from_dlpack(t)`.
    #[pyo3(signature = (stream=None, max_version=None, dl_device=None, copy=None))]
    pub fn __dlpack__(
        &self,
        py: Python<'_>,
        stream: Option<&Bound<'_, PyAny>>,
        max_version: Option<&Bound<'_, PyAny>>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<PyObject> {
        let _ = (stream, max_version);
        if let Some((dev_type, dev_id)) = dl_device {
            if dev_type != K_DL_CPU || dev_id != 0 {
                return Err(PyValueError::new_err(format!(
                    "DlpackTensor only supports CPU device (1, 0), got ({dev_type}, {dev_id})"
                )));
            }
        }

        let buffer = if copy == Some(true) {
            match self.dtype {
                DTYPE_INT8 => AlignedHostBuffer::Bytes(Bytes::copy_from_slice(self.buffer.as_slice())),
                _ => {
                    let bytes = self.buffer.as_slice();
                    let numel = bytes.len() / 4;
                    let mut v = vec![0.0f32; numel];
                    if !bytes.is_empty() {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                bytes.as_ptr(),
                                v.as_mut_ptr().cast::<u8>(),
                                bytes.len(),
                            );
                        }
                    }
                    AlignedHostBuffer::AlignedF32(Arc::new(v))
                }
            }
        } else {
            self.buffer.clone()
        };

        let shape_i64: Vec<i64> = self.shape.iter().map(|&d| d as i64).collect();
        let strides_i64 = compute_row_major_strides(&shape_i64);
        let data_ptr = if buffer.len() == 0 {
            std::ptr::null_mut()
        } else {
            buffer.as_ptr() as *mut c_void
        };

        let dl_dtype = match self.dtype {
            DTYPE_INT8 => DLDataType {
                code: K_DL_INT,
                bits: 8,
                lanes: 1,
            },
            _ => DLDataType {
                code: K_DL_FLOAT,
                bits: 32,
                lanes: 1,
            },
        };

        let mut ctx = Box::new(ExportedDlpackContext {
            _buffer: buffer,
            shape: shape_i64,
            strides: strides_i64,
        });
        let shape_ptr = ctx.shape.as_mut_ptr();
        let strides_ptr = ctx.strides.as_mut_ptr();
        let ndim = ctx.shape.len() as i32;
        let ctx_ptr = Box::into_raw(ctx);

        let managed = Box::new(DLManagedTensor {
            dl_tensor: DLTensor {
                data: data_ptr,
                device: DLDevice {
                    device_type: K_DL_CPU,
                    device_id: 0,
                },
                ndim,
                dtype: dl_dtype,
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset: 0,
            },
            manager_ctx: ctx_ptr as *mut c_void,
            deleter: Some(exported_dlpack_deleter),
        });
        let managed_ptr = Box::into_raw(managed);

        // SAFETY: `PyCapsule_New` takes ownership of `managed_ptr` via `dlpack_capsule_destructor`.
        unsafe {
            let cap = ffi::PyCapsule_New(
                managed_ptr as *mut c_void,
                DLTENSOR_NAME.as_ptr().cast::<c_char>(),
                Some(dlpack_capsule_destructor),
            );
            if cap.is_null() {
                exported_dlpack_deleter(managed_ptr);
                return Err(PyErr::fetch(py));
            }
            Ok(PyObject::from_owned_ptr(py, cap))
        }
    }

    /// Convenience conversion into a NumPy `ndarray` (copies into a writable NumPy array).
    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let bytes = self.buffer.as_slice();
        match self.dtype {
            DTYPE_INT8 => {
                let arr = PyArrayDyn::<i8>::zeros_bound(py, IxDyn(&self.shape), false);
                unsafe {
                    let dst = arr.as_slice_mut().map_err(|e| {
                        PyValueError::new_err(format!("failed accessing NumPy buffer: {e}"))
                    })?;
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        dst.as_mut_ptr().cast::<u8>(),
                        bytes.len(),
                    );
                }
                Ok(arr.into_any())
            }
            _ => {
                let arr = PyArrayDyn::<f32>::zeros_bound(py, IxDyn(&self.shape), false);
                unsafe {
                    let dst = arr.as_slice_mut().map_err(|e| {
                        PyValueError::new_err(format!("failed accessing NumPy buffer: {e}"))
                    })?;
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        dst.as_mut_ptr().cast::<u8>(),
                        bytes.len(),
                    );
                }
                Ok(arr.into_any())
            }
        }
    }
}
