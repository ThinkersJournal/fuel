// SPDX-License-Identifier: MIT OR Apache-2.0
//! The storage behind a constant built from host data on a Vulkan device.
//!
//! It holds the data on the host. A realize reads it with `to_host_buffer_dyn` and uploads it to
//! the card, so nothing is computed on this type: every operation returns the typed error the rest
//! of the Vulkan `DynBackendDevice` surface returns.

use std::any::Any;
use std::sync::Arc;

use fuel_backend_contract::dyn_backend::{DynBackendDevice, DynBackendStorage, SharedHostArray};
use fuel_ir::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D, ParamsConvTranspose2D};
use fuel_ir::op::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use fuel_ir::{DType, HostBuffer, Layout, Result, Scalar};

use crate::VulkanBackend;
use crate::dyn_impl::{VulkanBackendDevice, vulkan_dyn_err};

/// The host data of one constant: a buffer the storage took over, or an array the caller keeps.
pub(crate) enum HostData {
    Owned(HostBuffer),
    Shared(SharedHostArray),
}

pub(crate) struct HostStagedStorage {
    data: HostData,
    device: VulkanBackendDevice,
}

impl HostStagedStorage {
    pub(crate) fn new(data: HostData, backend: &Arc<VulkanBackend>) -> Self {
        Self {
            data,
            device: VulkanBackendDevice::new(Arc::clone(backend)),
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

impl DynBackendStorage for HostStagedStorage {
    fn dtype_dyn(&self) -> DType {
        match &self.data {
            HostData::Owned(buf) => buf.dtype(),
            HostData::Shared(array) => array.dtype(),
        }
    }

    fn device_dyn(&self) -> &dyn DynBackendDevice {
        &self.device
    }

    fn device_arc_dyn(&self) -> Arc<dyn DynBackendDevice> {
        Arc::new(VulkanBackendDevice::new(Arc::clone(self.device.inner())))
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
        Err(vulkan_dyn_err("try_clone_dyn"))
    }

    fn affine_dyn(
        &self,
        _layout: &Layout,
        _mul: f64,
        _add: f64,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("affine_dyn"))
    }

    fn powf_dyn(&self, _layout: &Layout, _e: f64) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("powf_dyn"))
    }

    fn elu_dyn(&self, _layout: &Layout, _alpha: f64) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("elu_dyn"))
    }

    fn reduce_op_dyn(
        &self,
        _op: ReduceOp,
        _layout: &Layout,
        _axes: &[usize],
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("reduce_op_dyn"))
    }

    fn cmp_dyn(
        &self,
        _op: CmpOp,
        _rhs: &dyn DynBackendStorage,
        _lhs_layout: &Layout,
        _rhs_layout: &Layout,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("cmp_dyn"))
    }

    fn to_dtype_dyn(&self, _layout: &Layout, _dtype: DType) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("to_dtype_dyn"))
    }

    fn unary_op_dyn(&self, _layout: &Layout, _op: UnaryOp) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("unary_op_dyn"))
    }

    fn binary_op_dyn(
        &self,
        _rhs: &dyn DynBackendStorage,
        _lhs_layout: &Layout,
        _rhs_layout: &Layout,
        _op: BinaryOp,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("binary_op_dyn"))
    }

    fn where_cond_dyn(
        &self,
        _cond_layout: &Layout,
        _on_true: &dyn DynBackendStorage,
        _on_true_layout: &Layout,
        _on_false: &dyn DynBackendStorage,
        _on_false_layout: &Layout,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("where_cond_dyn"))
    }

    fn conv1d_dyn(
        &self,
        _l: &Layout,
        _kernel: &dyn DynBackendStorage,
        _kernel_l: &Layout,
        _params: &ParamsConv1D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("conv1d_dyn"))
    }

    fn conv_transpose1d_dyn(
        &self,
        _l: &Layout,
        _kernel: &dyn DynBackendStorage,
        _kernel_l: &Layout,
        _params: &ParamsConvTranspose1D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("conv_transpose1d_dyn"))
    }

    fn conv2d_dyn(
        &self,
        _l: &Layout,
        _kernel: &dyn DynBackendStorage,
        _kernel_l: &Layout,
        _params: &ParamsConv2D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("conv2d_dyn"))
    }

    fn conv_transpose2d_dyn(
        &self,
        _l: &Layout,
        _kernel: &dyn DynBackendStorage,
        _kernel_l: &Layout,
        _params: &ParamsConvTranspose2D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("conv_transpose2d_dyn"))
    }

    fn avg_pool2d_dyn(
        &self,
        _layout: &Layout,
        _kernel: (usize, usize),
        _stride: (usize, usize),
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("avg_pool2d_dyn"))
    }

    fn max_pool2d_dyn(
        &self,
        _layout: &Layout,
        _kernel: (usize, usize),
        _stride: (usize, usize),
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("max_pool2d_dyn"))
    }

    fn upsample_nearest1d_dyn(
        &self,
        _layout: &Layout,
        _target_size: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("upsample_nearest1d_dyn"))
    }

    fn upsample_nearest2d_dyn(
        &self,
        _layout: &Layout,
        _target_h: usize,
        _target_w: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("upsample_nearest2d_dyn"))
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
        Err(vulkan_dyn_err("upsample_bilinear2d_dyn"))
    }

    fn gather_dyn(
        &self,
        _src_layout: &Layout,
        _ids: &dyn DynBackendStorage,
        _ids_layout: &Layout,
        _dim: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("gather_dyn"))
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
        Err(vulkan_dyn_err("scatter_set_dyn"))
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
        Err(vulkan_dyn_err("scatter_add_set_dyn"))
    }

    fn index_select_dyn(
        &self,
        _ids: &dyn DynBackendStorage,
        _src_layout: &Layout,
        _ids_layout: &Layout,
        _dim: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("index_select_dyn"))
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
        Err(vulkan_dyn_err("index_add_dyn"))
    }

    fn matmul_dyn(
        &self,
        _rhs: &dyn DynBackendStorage,
        _bmnk: (usize, usize, usize, usize),
        _lhs_layout: &Layout,
        _rhs_layout: &Layout,
    ) -> Result<Box<dyn DynBackendStorage>> {
        Err(vulkan_dyn_err("matmul_dyn"))
    }

    fn copy_strided_src_dyn(
        &self,
        _dst: &mut dyn DynBackendStorage,
        _dst_offset: usize,
        _src_layout: &Layout,
    ) -> Result<()> {
        Err(vulkan_dyn_err("copy_strided_src_dyn"))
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
        Err(vulkan_dyn_err("copy2d_dyn"))
    }

    fn const_set_dyn(&mut self, _value: Scalar, _layout: &Layout) -> Result<()> {
        Err(vulkan_dyn_err("const_set_dyn"))
    }
}
