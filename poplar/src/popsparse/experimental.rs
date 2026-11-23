//! `popsparse::experimental` safe API: block-sparse matmul and block-sparse softmax (Poplar 3.3.0
//! experimental headers). Element types are generic; sub-block masks are a Rust enum.

use poplar_sys::bridge::popsparse::ffi;
use poplar_sys::UniquePtr;

use super::check_graph;
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::options::OptionFlags;
use crate::program::Sequence;

/// `popsparse::experimental::SubBlockMask`: mask applied inside each block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubBlockMask {
    None,
    ZeroUpperTriangle,
    ZeroLowerTriangle,
}

impl SubBlockMask {
    fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::ZeroUpperTriangle => 1,
            Self::ZeroLowerTriangle => 2,
        }
    }
}

/// `popsparse::experimental::BSMatMulParams`. Moves are Rust moves of the owned C++ object.
pub struct BSMatMulParams {
    raw: UniquePtr<ffi::BSMatMulParams>,
}

impl BSMatMulParams {
    /// Dense left operand times block-sparse right operand; `rhs_sparsity` is the RHS block mask.
    /// C++ `BSMatMulParams(dim, blockSize, rhsSparsity, rhsNeedTranspose, in, out, partial, numGroups)`.
    pub fn rhs_sparse<In: Element, Out: Element, Partial: Element>(
        dim: [i32; 3],
        block_size: [i32; 3],
        rhs_sparsity: &[u8],
        rhs_need_transpose: bool,
        num_groups: u32,
    ) -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::bs_matmul_params_rhs_sparse(
                &dim,
                &block_size,
                rhs_sparsity,
                rhs_need_transpose,
                In::CODE,
                Out::CODE,
                Partial::CODE,
                num_groups,
            )?,
        })
    }

    /// Dense times dense producing a block-sparse result; `res_sparsity` is the result block mask.
    /// C++ `BSMatMulParams(dim, blockSize, resSparsity, in, out, partial, subBlockMask, numGroups)`.
    pub fn res_sparse<In: Element, Out: Element, Partial: Element>(
        dim: [i32; 3],
        block_size: [i32; 3],
        res_sparsity: &[u8],
        sub_block_mask: SubBlockMask,
        num_groups: u32,
    ) -> Result<Self, Error> {
        Ok(Self {
            raw: ffi::bs_matmul_params_res_sparse(
                &dim,
                &block_size,
                res_sparsity,
                In::CODE,
                Out::CODE,
                Partial::CODE,
                sub_block_mask.code(),
                num_groups,
            )?,
        })
    }
}

/// `popsparse::experimental::createBSMatMulInputLHS`.
pub fn create_bs_matmul_input_lhs(
    graph: &Graph,
    params: &BSMatMulParams,
    debug_name: &str,
    options: &OptionFlags,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bs_matmul_input_lhs(raw_graph.pin_mut(), &params.raw, debug_name, options.raw())?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::experimental::createBSMatMulInputRHS`.
pub fn create_bs_matmul_input_rhs(
    graph: &Graph,
    params: &BSMatMulParams,
    debug_name: &str,
    options: &OptionFlags,
) -> Result<Tensor, Error> {
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bs_matmul_input_rhs(raw_graph.pin_mut(), &params.raw, debug_name, options.raw())?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::experimental::bsMatMul`, appended to `seq`.
pub fn bs_matmul(
    graph: &Graph,
    params: &BSMatMulParams,
    seq: &mut Sequence,
    lhs: &Tensor,
    rhs: &Tensor,
    options: &OptionFlags,
    debug_name: &str,
) -> Result<Tensor, Error> {
    check_graph(&graph.cell, &[&lhs.graph, &rhs.graph, &seq.graph])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bs_matmul(
        raw_graph.pin_mut(),
        &params.raw,
        seq.raw.pin_mut(),
        &lhs.raw,
        &rhs.raw,
        options.raw(),
        debug_name,
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::experimental::bsSoftmax`, appended to `seq`.
#[allow(clippy::too_many_arguments)]
pub fn bs_softmax(
    graph: &Graph,
    sparse: &Tensor,
    dim: [i32; 2],
    block_size: [i32; 2],
    sparsity: &[u8],
    sub_block_mask: SubBlockMask,
    num_groups: u32,
    seq: &mut Sequence,
    debug_name: &str,
) -> Result<Tensor, Error> {
    check_graph(&graph.cell, &[&sparse.graph, &seq.graph])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bs_softmax(
        raw_graph.pin_mut(),
        &sparse.raw,
        &dim,
        &block_size,
        sparsity,
        sub_block_mask.code(),
        num_groups,
        seq.raw.pin_mut(),
        debug_name,
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// `popsparse::experimental::bsSoftmaxInPlace`, appended to `seq`.
#[allow(clippy::too_many_arguments)]
pub fn bs_softmax_in_place(
    graph: &Graph,
    sparse: &Tensor,
    dim: [i32; 2],
    block_size: [i32; 2],
    sparsity: &[u8],
    sub_block_mask: SubBlockMask,
    num_groups: u32,
    seq: &mut Sequence,
    debug_name: &str,
) -> Result<(), Error> {
    check_graph(&graph.cell, &[&sparse.graph, &seq.graph])?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::bs_softmax_in_place(
        raw_graph.pin_mut(),
        &sparse.raw,
        &dim,
        &block_size,
        sparsity,
        sub_block_mask.code(),
        num_groups,
        seq.raw.pin_mut(),
        debug_name,
    )?)
}

/// `popsparse::experimental::bsSoftmaxGrad`, appended to `seq`.
pub fn bs_softmax_grad(
    graph: &Graph,
    sparse_out: &Tensor,
    sparse_out_grad: &Tensor,
    dim: [i32; 2],
    block_size: [i32; 2],
    sparsity: &[u8],
    seq: &mut Sequence,
    debug_name: &str,
) -> Result<Tensor, Error> {
    check_graph(&graph.cell, &[&sparse_out.graph, &sparse_out_grad.graph, &seq.graph])?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bs_softmax_grad(
        raw_graph.pin_mut(),
        &sparse_out.raw,
        &sparse_out_grad.raw,
        &dim,
        &block_size,
        sparsity,
        seq.raw.pin_mut(),
        debug_name,
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}
