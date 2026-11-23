//! `poputil::iterateTensorPartitions` (`poputil/VarStructure.hpp`).
//! The callback receives the partition index and a copy of the sub-tensor (a handle on the same root
//! graph). No graph argument reaches the callback.

use poplar_sys::bridge::poputil::ffi as po;

use crate::error::Error;
use crate::graph::Tensor;

/// Mirror of `PartitionCall` in `shim/poputil.cc`. Valid only during one callback.
#[repr(C)]
struct PartitionCall {
    index: *const usize,
    len: usize,
    tensor: *const poplar_sys::ffi::Tensor,
}

/// `iterateTensorPartitions(const Tensor &, const std::vector<std::size_t> &, std::function<...>)`.
pub fn iterate_tensor_partitions<F>(t: &Tensor, n_partitions: &[usize], mut f: F) -> Result<(), Error>
where
    F: FnMut(&[usize], &Tensor) -> Result<(), Error> + 'static,
{
    let cell = t.graph.clone();
    let state = poplar_sys::leak_append_state(Box::new(move |address: usize| {
        if address == 0 {
            return Err("partition callback received a null call".to_owned());
        }
        // SAFETY: C++ passes the address of a PartitionCall that lives for this call only.
        let call = unsafe { &*(address as *const PartitionCall) };
        if call.tensor.is_null() {
            return Err("partition callback received a null tensor".to_owned());
        }
        let index: &[usize] = if call.len == 0 {
            &[]
        } else if call.index.is_null() {
            return Err("partition callback received a null index".to_owned());
        } else {
            // SAFETY: `index` and `len` describe the vector C++ holds for this call.
            unsafe { std::slice::from_raw_parts(call.index, call.len) }
        };
        // SAFETY: the tensor pointer is valid for this call; the copy is a handle on the same root graph.
        let raw = po::tensor_copy_ref(unsafe { &*call.tensor }).map_err(|e| e.to_string())?;
        let view = Tensor {
            graph: cell.clone(),
            raw,
        };
        f(index, &view).map_err(|e| e.to_string())
    }));
    Ok(po::iterate_tensor_partitions(&t.raw, n_partitions, state)?)
}
