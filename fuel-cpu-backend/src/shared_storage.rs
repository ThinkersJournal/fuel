// SPDX-License-Identifier: MIT OR Apache-2.0
//! CPU storage that reads a caller's shared array in place.

use std::any::Any;
use std::sync::{Arc, OnceLock};

use fuel_backend_contract::dyn_backend::{DynBackendDevice, DynBackendStorage, SharedHostArray};
use fuel_ir::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D, ParamsConvTranspose2D};
use fuel_ir::op::{BinaryOp, CmpOp, ReduceOp, UnaryOp};
use fuel_ir::{DType, Error, HostBuffer, Layout, Result, Scalar};

use crate::dyn_impl::{CpuBackendDevice, CpuStorage};

/// A [`CpuStorage`] that has not been copied yet: it holds the shared array, and makes its
/// own [`CpuStorage`] only when something operates on it or downcasts it. Reading it out with
/// `to_host_buffer_dyn` does not make that copy.
#[derive(Debug)]
pub(crate) struct SharedCpuStorage {
    source: SharedHostArray,
    owned: OnceLock<CpuStorage>,
}

impl SharedCpuStorage {
    pub(crate) fn new(source: SharedHostArray) -> Self {
        Self {
            source,
            owned: OnceLock::new(),
        }
    }

    fn owned(&self) -> &CpuStorage {
        self.owned
            .get_or_init(|| CpuStorage(self.source.to_host_buffer()))
    }

    fn owned_mut(&mut self) -> Result<&mut CpuStorage> {
        self.owned();
        self.owned
            .get_mut()
            .ok_or_else(|| Error::Msg("shared CPU storage has no owned copy".into()).bt())
    }
}

impl DynBackendStorage for SharedCpuStorage {
    fn dtype_dyn(&self) -> DType {
        self.source.dtype()
    }

    fn device_dyn(&self) -> &dyn DynBackendDevice {
        &CpuBackendDevice
    }

    fn device_arc_dyn(&self) -> Arc<dyn DynBackendDevice> {
        Arc::new(CpuBackendDevice)
    }

    fn to_host_buffer_dyn(&self) -> Result<HostBuffer> {
        match self.owned.get() {
            Some(owned) => owned.to_host_buffer_dyn(),
            None => Ok(self.source.to_host_buffer()),
        }
    }

    fn shared_host_array(&self) -> Option<SharedHostArray> {
        // Once an owned copy exists it may have been written to.
        self.owned.get().is_none().then(|| self.source.clone())
    }

    // `as_any` hands out the owned `CpuStorage`, so every `downcast_ref::<CpuStorage>()`
    // keeps working on an operand that arrives as this type.
    fn as_any(&self) -> &dyn Any {
        self.owned()
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self.owned();
        match self.owned.get_mut() {
            Some(owned) => owned,
            // Not reachable after `owned()`; a failed downcast is the typed error.
            None => &mut self.source,
        }
    }

    fn try_clone_dyn(&self, layout: &Layout) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().try_clone_dyn(layout)
    }

    fn affine_dyn(
        &self,
        layout: &Layout,
        mul: f64,
        add: f64,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().affine_dyn(layout, mul, add)
    }

    fn powf_dyn(&self, layout: &Layout, e: f64) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().powf_dyn(layout, e)
    }

    fn elu_dyn(&self, layout: &Layout, alpha: f64) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().elu_dyn(layout, alpha)
    }

    fn reduce_op_dyn(
        &self,
        op: ReduceOp,
        layout: &Layout,
        axes: &[usize],
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().reduce_op_dyn(op, layout, axes)
    }

    fn cmp_dyn(
        &self,
        op: CmpOp,
        rhs: &dyn DynBackendStorage,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().cmp_dyn(op, rhs, lhs_layout, rhs_layout)
    }

    fn to_dtype_dyn(&self, layout: &Layout, dtype: DType) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().to_dtype_dyn(layout, dtype)
    }

    fn unary_op_dyn(&self, layout: &Layout, op: UnaryOp) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().unary_op_dyn(layout, op)
    }

    fn binary_op_dyn(
        &self,
        rhs: &dyn DynBackendStorage,
        lhs_layout: &Layout,
        rhs_layout: &Layout,
        op: BinaryOp,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().binary_op_dyn(rhs, lhs_layout, rhs_layout, op)
    }

    fn where_cond_dyn(
        &self,
        cond_layout: &Layout,
        on_true: &dyn DynBackendStorage,
        on_true_layout: &Layout,
        on_false: &dyn DynBackendStorage,
        on_false_layout: &Layout,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().where_cond_dyn(
            cond_layout,
            on_true,
            on_true_layout,
            on_false,
            on_false_layout,
        )
    }

    fn conv1d_dyn(
        &self,
        l: &Layout,
        kernel: &dyn DynBackendStorage,
        kernel_l: &Layout,
        params: &ParamsConv1D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().conv1d_dyn(l, kernel, kernel_l, params)
    }

    fn conv_transpose1d_dyn(
        &self,
        l: &Layout,
        kernel: &dyn DynBackendStorage,
        kernel_l: &Layout,
        params: &ParamsConvTranspose1D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned()
            .conv_transpose1d_dyn(l, kernel, kernel_l, params)
    }

    fn conv2d_dyn(
        &self,
        l: &Layout,
        kernel: &dyn DynBackendStorage,
        kernel_l: &Layout,
        params: &ParamsConv2D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().conv2d_dyn(l, kernel, kernel_l, params)
    }

    fn conv_transpose2d_dyn(
        &self,
        l: &Layout,
        kernel: &dyn DynBackendStorage,
        kernel_l: &Layout,
        params: &ParamsConvTranspose2D,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned()
            .conv_transpose2d_dyn(l, kernel, kernel_l, params)
    }

    fn avg_pool2d_dyn(
        &self,
        layout: &Layout,
        kernel: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().avg_pool2d_dyn(layout, kernel, stride)
    }

    fn max_pool2d_dyn(
        &self,
        layout: &Layout,
        kernel: (usize, usize),
        stride: (usize, usize),
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().max_pool2d_dyn(layout, kernel, stride)
    }

    fn upsample_nearest1d_dyn(
        &self,
        layout: &Layout,
        target_size: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().upsample_nearest1d_dyn(layout, target_size)
    }

    fn upsample_nearest2d_dyn(
        &self,
        layout: &Layout,
        target_h: usize,
        target_w: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned()
            .upsample_nearest2d_dyn(layout, target_h, target_w)
    }

    fn upsample_bilinear2d_dyn(
        &self,
        layout: &Layout,
        target_h: usize,
        target_w: usize,
        align_corners: bool,
        scale_h: Option<f64>,
        scale_w: Option<f64>,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().upsample_bilinear2d_dyn(
            layout,
            target_h,
            target_w,
            align_corners,
            scale_h,
            scale_w,
        )
    }

    fn gather_dyn(
        &self,
        src_layout: &Layout,
        ids: &dyn DynBackendStorage,
        ids_layout: &Layout,
        dim: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().gather_dyn(src_layout, ids, ids_layout, dim)
    }

    fn scatter_set_dyn(
        &mut self,
        self_layout: &Layout,
        src: &dyn DynBackendStorage,
        src_layout: &Layout,
        ids: &dyn DynBackendStorage,
        ids_layout: &Layout,
        dim: usize,
    ) -> Result<()> {
        self.owned_mut()?
            .scatter_set_dyn(self_layout, src, src_layout, ids, ids_layout, dim)
    }

    fn scatter_add_set_dyn(
        &mut self,
        self_layout: &Layout,
        src: &dyn DynBackendStorage,
        src_layout: &Layout,
        ids: &dyn DynBackendStorage,
        ids_layout: &Layout,
        dim: usize,
    ) -> Result<()> {
        self.owned_mut()?
            .scatter_add_set_dyn(self_layout, src, src_layout, ids, ids_layout, dim)
    }

    fn index_select_dyn(
        &self,
        ids: &dyn DynBackendStorage,
        src_layout: &Layout,
        ids_layout: &Layout,
        dim: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned()
            .index_select_dyn(ids, src_layout, ids_layout, dim)
    }

    fn index_add_dyn(
        &self,
        self_layout: &Layout,
        ids: &dyn DynBackendStorage,
        ids_layout: &Layout,
        src: &dyn DynBackendStorage,
        src_layout: &Layout,
        dim: usize,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned()
            .index_add_dyn(self_layout, ids, ids_layout, src, src_layout, dim)
    }

    fn matmul_dyn(
        &self,
        rhs: &dyn DynBackendStorage,
        bmnk: (usize, usize, usize, usize),
        lhs_layout: &Layout,
        rhs_layout: &Layout,
    ) -> Result<Box<dyn DynBackendStorage>> {
        self.owned().matmul_dyn(rhs, bmnk, lhs_layout, rhs_layout)
    }

    fn copy_strided_src_dyn(
        &self,
        dst: &mut dyn DynBackendStorage,
        dst_offset: usize,
        src_layout: &Layout,
    ) -> Result<()> {
        self.owned()
            .copy_strided_src_dyn(dst, dst_offset, src_layout)
    }

    fn copy2d_dyn(
        &self,
        dst: &mut dyn DynBackendStorage,
        d1: usize,
        d2: usize,
        src_stride1: usize,
        dst_stride1: usize,
        src_offset: usize,
        dst_offset: usize,
    ) -> Result<()> {
        self.owned().copy2d_dyn(
            dst,
            d1,
            d2,
            src_stride1,
            dst_stride1,
            src_offset,
            dst_offset,
        )
    }

    fn const_set_dyn(&mut self, value: Scalar, layout: &Layout) -> Result<()> {
        self.owned_mut()?.const_set_dyn(value, layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fuel_ir::Shape;

    fn values(s: &dyn DynBackendStorage) -> Vec<f32> {
        match s.to_host_buffer_dyn().unwrap() {
            HostBuffer::F32(v) => v,
            other => panic!("expected F32, got {:?}", other.dtype()),
        }
    }

    /// Reading makes no owned copy; an operation does, and the two kinds mix as operands.
    #[test]
    fn it_reads_in_place_and_operates_like_cpu_storage() {
        let source: Arc<[f32]> = vec![1.0, 2.0, 3.0].into();
        let shared = SharedCpuStorage::new(SharedHostArray::F32(Arc::clone(&source)));
        assert_eq!(values(&shared), vec![1.0, 2.0, 3.0]);
        assert!(shared.owned.get().is_none(), "a read copies nothing extra");

        let owned = CpuStorage(HostBuffer::F32(vec![10.0, 20.0, 30.0]));
        let layout = Layout::contiguous(Shape::from_dims(&[3]));
        let a = shared
            .binary_op_dyn(&owned, &layout, &layout, BinaryOp::Add)
            .unwrap();
        let b = owned
            .binary_op_dyn(&shared, &layout, &layout, BinaryOp::Add)
            .unwrap();
        assert_eq!(values(a.as_ref()), vec![11.0, 22.0, 33.0]);
        assert_eq!(values(b.as_ref()), vec![11.0, 22.0, 33.0]);
    }

    /// A write goes to the storage's own copy, never to the caller's array.
    #[test]
    fn a_write_leaves_the_source_unchanged() {
        let source: Arc<[f32]> = vec![1.0, 2.0, 3.0].into();
        let mut shared = SharedCpuStorage::new(SharedHostArray::F32(Arc::clone(&source)));
        let layout = Layout::contiguous(Shape::from_dims(&[3]));
        shared.const_set_dyn(Scalar::F32(9.0), &layout).unwrap();
        assert_eq!(values(&shared), vec![9.0, 9.0, 9.0]);
        assert_eq!(&source[..], &[1.0, 2.0, 3.0]);
    }
}
