//! Norm statistics (`poplin/Norms.hpp`): `normStatistics` only. Gradient and distributed variants
//! need callbacks and are deferred (see the wrap table).

use poplar_sys::bridge::poplin::ffi;

use super::{check_owned, owned_tensor};
use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::program::Sequence;

/// Mean and inverse standard deviation per channel of `acts` with shape `[N][C][..F..]`.
/// `T` is the partials type (Poplar default: `f32`).
pub fn norm_statistics<T: Element>(
    graph: &Graph,
    acts: &Tensor,
    eps: f32,
    seq: &mut Sequence,
    unbiased_var_estimate: bool,
    stable_algo: bool,
    debug: &str,
) -> Result<(Tensor, Tensor), Error> {
    check_owned(graph, &[acts], seq)?;
    let mean = ffi::tensor_empty()?;
    let inv_std = ffi::tensor_empty()?;
    let mut mean = owned_tensor(graph, mean);
    let mut inv_std = owned_tensor(graph, inv_std);
    let mut raw_graph = graph.cell.borrow_mut();
    ffi::norm_statistics(
        raw_graph.pin_mut(),
        &acts.raw,
        eps,
        seq.raw.pin_mut(),
        unbiased_var_estimate,
        stable_algo,
        T::CODE,
        debug,
        mean.raw.pin_mut(),
        inv_std.raw.pin_mut(),
    )?;
    Ok((mean, inv_std))
}

use crate::callback::{root_address, GraphRef, SequenceRef};
use crate::graph::GraphCell;
use crate::options::OptionFlags;
use crate::TensorList;

/// Distributed all-reduce callback corresponding to `DistributedNormReduceCallback`
/// (Poplar 3.3.0 `poplin/Norms.hpp:145`; callback contract is documented at :128).
pub type DistributedNormReduceFn = Box<dyn for<'g, 's> FnMut(
    &mut GraphRef<'g>, &TensorList, &mut SequenceRef<'s>, u32, &str, &OptionFlags,
) -> Result<TensorList, Error> + 'static>;

/// Returns per-channel mean and inverse standard deviation using the supplied replica reducer.
pub fn distributed_norm_statistics<T: Element>(
    graph: &Graph, acts: &Tensor, eps: f32, seq: &mut Sequence,
    unbiased_var_estimate: bool, mut callback: DistributedNormReduceFn, norm_size: u32,
    stable_algo: bool, debug: &str,
) -> Result<(Tensor, Tensor), Error> {
    check_owned(graph, &[acts], seq)?;
    let address = root_address(&graph.cell)?;
    let root = graph.cell.clone();
    let state = poplar_sys::bridge::poplin::leak_poplin_norm_state(Box::new(move |g, inputs, sequence, group, callback_debug, options| {
        invoke_norm_callback(&root, &mut *callback, g, inputs, sequence, group, callback_debug, options)
    }));
    let raw = ffi::distributed_norm_statistics(address, &acts.raw, eps, seq.raw.pin_mut(),
        unbiased_var_estimate, state, norm_size, stable_algo, T::CODE, debug)?;
    let list = TensorList::from_raw(raw, Some(graph.cell.clone()));
    if list.len()? != 2 { return Err(Error::invalid_input("distributed norm statistics returned an invalid result count")); }
    Ok((list.get(0)?, list.get(1)?))
}

/// Computes the input gradient using the supplied replica reducer (`Norms.hpp:328`).
pub fn distributed_norm_statistics_gradients<T: Element>(
    graph: &Graph, acts_whitened: &Tensor, grads_in: &Tensor, inv_std_dev: &Tensor,
    seq: &mut Sequence, mut callback: DistributedNormReduceFn, norm_size: u32, debug: &str,
) -> Result<Tensor, Error> {
    check_owned(graph, &[acts_whitened, grads_in, inv_std_dev], seq)?;
    let address = root_address(&graph.cell)?;
    let root = graph.cell.clone();
    let state = poplar_sys::bridge::poplin::leak_poplin_norm_state(Box::new(move |g, inputs, sequence, group, callback_debug, options| {
        invoke_norm_callback(&root, &mut *callback, g, inputs, sequence, group, callback_debug, options)
    }));
    let raw = ffi::distributed_norm_statistics_gradients(address, &acts_whitened.raw, &grads_in.raw,
        &inv_std_dev.raw, seq.raw.pin_mut(), state, norm_size, T::CODE, debug)?;
    Ok(owned_tensor(graph, raw))
}

fn invoke_norm_callback(
    root: &GraphCell, callback: &mut dyn for<'g, 's> FnMut(
        &mut GraphRef<'g>, &TensorList, &mut SequenceRef<'s>, u32, &str, &OptionFlags,
    ) -> Result<TensorList, Error>,
    graph_address: usize, inputs_address: usize, sequence_address: usize, group: u32,
    debug: &str, options_address: usize,
) -> Result<usize, String> {
    // SAFETY: Poplar invokes this synchronously with the callback argument handles; constructors verify
    // root identity and nullness, while the C++ adapter guarantees all three borrows expire on return.
    let mut graph = unsafe { GraphRef::from_root_address(graph_address, root) }.map_err(|e| e.to_string())?;
    let inputs = ffi::poplin_callback_inputs(inputs_address).map_err(|e| e.what().to_owned())?;
    let inputs = TensorList::from_raw(inputs, Some(root.clone()));
    // SAFETY: C++ passes the active Sequence address for this synchronous invocation.
    let mut sequence = unsafe { SequenceRef::from_address(sequence_address, root) }.map_err(|e| e.to_string())?;
    let options = OptionFlags { raw: ffi::poplin_callback_options(options_address).map_err(|e| e.what().to_owned())? };
    let output = callback(&mut graph, &inputs, &mut sequence, group, debug, &options).map_err(|e| e.to_string())?;
    Ok(output.into_raw().into_raw() as usize)
}

pub(crate) fn tensor_list_get(list: &TensorList, graph: Option<GraphCell>, index: usize) -> Result<Tensor, Error> {
    let graph = graph.ok_or_else(|| Error::invalid_input("TensorList has no graph owner"))?;
    Ok(Tensor { graph, raw: ffi::poplin_tensor_list_get(&list.raw, index)? })
}
