// SPDX-License-Identifier: MIT OR Apache-2.0
//! The storage behind a constant built from host data on a device whose memory is not host memory.
//!
//! It holds the data on the host. A realize reads it with `to_host_buffer_dyn` and uploads it to
//! the card, so nothing is computed on this type: every operation returns a typed error.

use std::any::Any;
use std::sync::Arc;

use fuel_ir::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D, ParamsConvTranspose2D};
use fuel_ir::op::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use fuel_ir::{DType, Error, HostBuffer, Layout, Result, Scalar};

use crate::dyn_backend::{DynBackendDevice, DynBackendStorage, SharedHostArray};

/// The host data of one constant: a buffer the storage took over, or an array the caller keeps.
enum HostData {
    Owned(HostBuffer),
    Shared(SharedHostArray),
}

/// A constant's data, held on the host until a realize uploads it to `device`.
pub struct HostStagedStorage {
    data: HostData,
    device: Arc<dyn DynBackendDevice>,
}

impl HostStagedStorage {
    /// Take over `buf`.
    pub fn owned(buf: HostBuffer, device: Arc<dyn DynBackendDevice>) -> Self {
        Self {
            data: HostData::Owned(buf),
            device,
        }
    }

    /// Hold on to `array`, which the caller keeps as well.
    pub fn shared(array: SharedHostArray, device: Arc<dyn DynBackendDevice>) -> Self {
        Self {
            data: HostData::Shared(array),
            device,
        }
    }
}

impl std::fmt::Debug for HostStagedStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostStagedStorage")
            .field("dtype", &self.dtype_dyn())
            .field("device", &self.device)
            .finish()
    }
}

fn not_computable(method: &'static str) -> Error {
    Error::Msg(format!(
        "HostStagedStorage::{method}: this constant is held on the host and nothing is computed \
         on it; a realize uploads it to the device first",
    ))
}

impl DynBackendStorage for HostStagedStorage {
    fn dtype_dyn(&self) -> DType {
        match &self.data {
            HostData::Owned(buf) => buf.dtype(),
            HostData::Shared(array) => array.dtype(),
        }
    }

    fn device_dyn(&self) -> &dyn DynBackendDevice {
        self.device.as_ref()
    }

    fn device_arc_dyn(&self) -> Arc<dyn DynBackendDevice> {
        Arc::clone(&self.device)
    }

    fn to_host_buffer_dyn(&self) -> Result<HostBuffer> {
        Ok(match &self.data {
            HostData::Owned(buf) => buf.clone(),
            HostData::Shared(array) => array.to_host_buffer(),
        })
    }

    fn shared_host_array(&self) -> Option<SharedHostArray> {
        match &self.data {
            HostData::Owned(_) => None,
            HostData::Shared(array) => Some(array.clone()),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn try_clone_dyn(&self, _layout: &Layout) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("try_clone_dyn"))
    }

    fn affine_dyn(
        &self,
        _layout: &Layout,
        _mul: f64,
        _add: f64,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("affine_dyn"))
    }

    fn powf_dyn(&self, _layout: &Layout, _e: f64) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("powf_dyn"))
    }

    fn elu_dyn(&self, _layout: &Layout, _alpha: f64) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("elu_dyn"))
    }

    fn reduce_op_dyn(
        &self,
        _op: ReduceOp,
        _layout: &Layout,
        _axes: &[usize],
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("reduce_op_dyn"))
    }

    fn cmp_dyn(
        &self,
        _op: CmpOp,
        _rhs: &dyn DynBackendStorage,
        _lhs_layout: &Layout,
        _rhs_layout: &Layout,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("cmp_dyn"))
    }

    fn to_dtype_dyn(&self, _layout: &Layout, _dtype: DType) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("to_dtype_dyn"))
    }

    fn unary_op_dyn(&self, _layout: &Layout, _op: UnaryOp) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("unary_op_dyn"))
    }

    fn binary_op_dyn(
        &self,
        _rhs: &dyn DynBackendStorage,
        _lhs_layout: &Layout,
        _rhs_layout: &Layout,
        _op: BinaryOp,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("binary_op_dyn"))
    }

    fn where_cond_dyn(
        &self,
        _cond_layout: &Layout,
        _on_true: &dyn DynBackendStorage,
        _on_true_layout: &Layout,
        _on_false: &dyn DynBackendStorage,
        _on_false_layout: &Layout,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("where_cond_dyn"))
    }

    fn conv1d_dyn(
        &self,
        _l: &Layout,
        _kernel: &dyn DynBackendStorage,
        _kernel_l: &Layout,
        _params: &ParamsConv1D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("conv1d_dyn"))
    }

    fn conv_transpose1d_dyn(
        &self,
        _l: &Layout,
        _kernel: &dyn DynBackendStorage,
        _kernel_l: &Layout,
        _params: &ParamsConvTranspose1D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("conv_transpose1d_dyn"))
    }

    fn conv2d_dyn(
        &self,
        _l: &Layout,
        _kernel: &dyn DynBackendStorage,
        _kernel_l: &Layout,
        _params: &ParamsConv2D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("conv2d_dyn"))
    }

    fn conv_transpose2d_dyn(
        &self,
        _l: &Layout,
        _kernel: &dyn DynBackendStorage,
        _kernel_l: &Layout,
        _params: &ParamsConvTranspose2D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("conv_transpose2d_dyn"))
    }

    fn avg_pool2d_dyn(
        &self,
        _layout: &Layout,
        _kernel: (usize, usize),
        _stride: (usize, usize),
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("avg_pool2d_dyn"))
    }

    fn max_pool2d_dyn(
        &self,
        _layout: &Layout,
        _kernel: (usize, usize),
        _stride: (usize, usize),
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("max_pool2d_dyn"))
    }

    fn upsample_nearest1d_dyn(
        &self,
        _layout: &Layout,
        _target_size: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("upsample_nearest1d_dyn"))
    }

    fn upsample_nearest2d_dyn(
        &self,
        _layout: &Layout,
        _target_h: usize,
        _target_w: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("upsample_nearest2d_dyn"))
    }

    fn upsample_bilinear2d_dyn(
        &self,
        _layout: &Layout,
        _target_h: usize,
        _target_w: usize,
        _align_corners: bool,
        _scale_h: Option<f64>,
        _scale_w: Option<f64>,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("upsample_bilinear2d_dyn"))
    }

    fn gather_dyn(
        &self,
        _src_layout: &Layout,
        _ids: &dyn DynBackendStorage,
        _ids_layout: &Layout,
        _dim: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("gather_dyn"))
    }

    fn scatter_set_dyn(
        &mut self,
        _self_layout: &Layout,
        _src: &dyn DynBackendStorage,
        _src_layout: &Layout,
        _ids: &dyn DynBackendStorage,
        _ids_layout: &Layout,
        _dim: usize,
    ) -> Result<()> {
        Err(not_computable("scatter_set_dyn"))
    }

    fn scatter_add_set_dyn(
        &mut self,
        _self_layout: &Layout,
        _src: &dyn DynBackendStorage,
        _src_layout: &Layout,
        _ids: &dyn DynBackendStorage,
        _ids_layout: &Layout,
        _dim: usize,
    ) -> Result<()> {
        Err(not_computable("scatter_add_set_dyn"))
    }

    fn index_select_dyn(
        &self,
        _ids: &dyn DynBackendStorage,
        _src_layout: &Layout,
        _ids_layout: &Layout,
        _dim: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("index_select_dyn"))
    }

    fn index_add_dyn(
        &self,
        _self_layout: &Layout,
        _ids: &dyn DynBackendStorage,
        _ids_layout: &Layout,
        _src: &dyn DynBackendStorage,
        _src_layout: &Layout,
        _dim: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("index_add_dyn"))
    }

    fn matmul_dyn(
        &self,
        _rhs: &dyn DynBackendStorage,
        _bmnk: (usize, usize, usize, usize),
        _lhs_layout: &Layout,
        _rhs_layout: &Layout,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(not_computable("matmul_dyn"))
    }

    fn copy_strided_src_dyn(
        &self,
        _dst: &mut dyn DynBackendStorage,
        _dst_offset: usize,
        _src_layout: &Layout,
    ) -> Result<()> {
        Err(not_computable("copy_strided_src_dyn"))
    }

    fn copy2d_dyn(
        &self,
        _dst: &mut dyn DynBackendStorage,
        _d1: usize,
        _d2: usize,
        _src_stride1: usize,
        _dst_stride1: usize,
        _src_offset: usize,
        _dst_offset: usize,
    ) -> Result<()> {
        Err(not_computable("copy2d_dyn"))
    }

    fn const_set_dyn(&mut self, _value: Scalar, _layout: &Layout) -> Result<()> {
        Err(not_computable("const_set_dyn"))
    }
}
