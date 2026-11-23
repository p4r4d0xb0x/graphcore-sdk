//! PopRand: random number generation (`poprand/RandomGen.hpp`): uniform, log-uniform, normal,
//! truncated normal, Bernoulli, dropout and shaped dropout (seeded and unseeded variants), and seed
//! handling. Every entry point checks graph ownership before calling into C++.

use std::rc::Rc;

use poplar_sys::bridge::poprand::ffi;

use crate::element::Element;
use crate::error::Error;
use crate::graph::{Graph, Tensor};
use crate::program::Sequence;

fn check_owner(graph: &Graph, tensors: &[&Tensor], seq: &Sequence) -> Result<(), Error> {
    let tensors_ok = tensors.iter().all(|t| Rc::ptr_eq(&graph.cell, &t.graph));
    if tensors_ok && Rc::ptr_eq(&graph.cell, &seq.graph) {
        Ok(())
    } else {
        Err(Error::foreign_graph())
    }
}

/// Registers poprand vertex codelets with `graph`. Call once per graph before using poprand ops.
pub fn add_codelets(graph: &Graph) -> Result<(), Error> {
    let mut raw = graph.cell.borrow_mut();
    Ok(ffi::add_codelets(raw.pin_mut())?)
}

/// Sets the RNG state from `master_seed` (a 2-element `u32` tensor), appended to `seq`.
pub fn set_seed(
    graph: &Graph,
    master_seed: &Tensor,
    seed_modifier: u32,
    seq: &mut Sequence,
) -> Result<(), Error> {
    check_owner(graph, &[master_seed], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    Ok(ffi::set_seed(
        raw_graph.pin_mut(),
        &master_seed.raw,
        seed_modifier,
        seq.raw.pin_mut(),
    )?)
}

/// Uniform samples in `[min_val, max_val]` shaped like `reference`, seeded by `seed`.
pub fn uniform<T: Element>(
    graph: &Graph,
    seed: &Tensor,
    seed_modifier: u32,
    reference: &Tensor,
    min_val: f64,
    max_val: f64,
    seq: &mut Sequence,
) -> Result<Tensor, Error> {
    check_owner(graph, &[seed, reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::uniform_seeded(
        raw_graph.pin_mut(),
        &seed.raw,
        seed_modifier,
        &reference.raw,
        T::CODE,
        min_val,
        max_val,
        seq.raw.pin_mut(),
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Uniform samples without an explicit seed tensor (`poprand::uniform` with a null seed).
pub fn uniform_unseeded<T: Element>(
    graph: &Graph,
    seed_modifier: u32,
    reference: &Tensor,
    min_val: f64,
    max_val: f64,
    seq: &mut Sequence,
) -> Result<Tensor, Error> {
    check_owner(graph, &[reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::uniform_unseeded(
        raw_graph.pin_mut(),
        seed_modifier,
        &reference.raw,
        T::CODE,
        min_val,
        max_val,
        seq.raw.pin_mut(),
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Normal samples `N(mean, std_dev^2)` shaped like `reference`, seeded by `seed`.
pub fn normal<T: Element>(
    graph: &Graph,
    seed: &Tensor,
    seed_modifier: u32,
    reference: &Tensor,
    mean: f64,
    std_dev: f64,
    seq: &mut Sequence,
) -> Result<Tensor, Error> {
    check_owner(graph, &[seed, reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::normal_seeded(
        raw_graph.pin_mut(),
        &seed.raw,
        seed_modifier,
        &reference.raw,
        T::CODE,
        mean,
        std_dev,
        seq.raw.pin_mut(),
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

/// Normal samples without an explicit seed tensor (`poprand::normal` with a null seed).
pub fn normal_unseeded<T: Element>(
    graph: &Graph,
    seed_modifier: u32,
    reference: &Tensor,
    mean: f64,
    std_dev: f64,
    seq: &mut Sequence,
) -> Result<Tensor, Error> {
    check_owner(graph, &[reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::normal_unseeded(
        raw_graph.pin_mut(),
        seed_modifier,
        &reference.raw,
        T::CODE,
        mean,
        std_dev,
        seq.raw.pin_mut(),
    )?;
    Ok(Tensor {
        graph: graph.cell.clone(),
        raw,
    })
}

fn dropout_on(graph: &Graph, seed: Option<&Tensor>, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep: f64, scale: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[input, reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = match seed {
        Some(seed) => {
            check_owner(graph, &[seed], seq)?;
            ffi::dropout_seeded(raw_graph.pin_mut(), &seed.raw, seed_modifier, &input.raw, &reference.raw, keep, scale, seq.raw.pin_mut())?
        }
        None => ffi::dropout_unseeded(raw_graph.pin_mut(), seed_modifier, &input.raw, &reference.raw, keep, scale, seq.raw.pin_mut())?,
    };
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `poprand::dropout` with a seed tensor.
pub fn dropout(graph: &Graph, seed: &Tensor, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    dropout_on(graph, Some(seed), seed_modifier, input, reference, keep_probability, scale, seq)
}

/// `poprand::dropout` without a seed tensor (null seed).
pub fn dropout_unseeded(graph: &Graph, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    dropout_on(graph, None, seed_modifier, input, reference, keep_probability, scale, seq)
}

/// `poprand::dropout` overload with `outputClonesRef`, seed tensor.
pub fn dropout_clone(graph: &Graph, seed: &Tensor, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, output_clones_ref: bool, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[seed, input, reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::dropout_clone_seeded(raw_graph.pin_mut(), &seed.raw, seed_modifier, &input.raw, &reference.raw, keep_probability, scale, output_clones_ref, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `poprand::dropout` overload with `outputClonesRef`, null seed.
pub fn dropout_clone_unseeded(graph: &Graph, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, output_clones_ref: bool, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[input, reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::dropout_clone_unseeded(raw_graph.pin_mut(), seed_modifier, &input.raw, &reference.raw, keep_probability, scale, output_clones_ref, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `poprand::shapedDropout` with a seed tensor.
pub fn shaped_dropout(graph: &Graph, seed: &Tensor, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[seed, input, reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::shaped_dropout_seeded(raw_graph.pin_mut(), &seed.raw, seed_modifier, &input.raw, &reference.raw, keep_probability, scale, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `poprand::shapedDropout` with a null seed.
pub fn shaped_dropout_unseeded(graph: &Graph, seed_modifier: u32, input: &Tensor, reference: &Tensor, keep_probability: f64, scale: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[input, reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::shaped_dropout_unseeded(raw_graph.pin_mut(), seed_modifier, &input.raw, &reference.raw, keep_probability, scale, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `poprand::logUniform` with a seed tensor; `base` is the logarithm base.
pub fn log_uniform<T: Element>(graph: &Graph, seed: &Tensor, seed_modifier: u32, reference: &Tensor, min_val: f64, max_val: f64, base: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[seed, reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::log_uniform_seeded(raw_graph.pin_mut(), &seed.raw, seed_modifier, &reference.raw, T::CODE, min_val, max_val, base, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `poprand::logUniform` with a null seed.
pub fn log_uniform_unseeded<T: Element>(graph: &Graph, seed_modifier: u32, reference: &Tensor, min_val: f64, max_val: f64, base: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::log_uniform_unseeded(raw_graph.pin_mut(), seed_modifier, &reference.raw, T::CODE, min_val, max_val, base, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `poprand::bernoulli` with a seed tensor: 1 with probability `prob`, else 0.
pub fn bernoulli<T: Element>(graph: &Graph, seed: &Tensor, seed_modifier: u32, reference: &Tensor, prob: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[seed, reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bernoulli_seeded(raw_graph.pin_mut(), &seed.raw, seed_modifier, &reference.raw, T::CODE, prob, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `poprand::bernoulli` with a null seed.
pub fn bernoulli_unseeded<T: Element>(graph: &Graph, seed_modifier: u32, reference: &Tensor, prob: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::bernoulli_unseeded(raw_graph.pin_mut(), seed_modifier, &reference.raw, T::CODE, prob, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `poprand::truncatedNormal` with a seed tensor.
pub fn truncated_normal<T: Element>(graph: &Graph, seed: &Tensor, seed_modifier: u32, reference: &Tensor, mean: f64, std_dev: f64, alpha: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[seed, reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::truncated_normal_seeded(raw_graph.pin_mut(), &seed.raw, seed_modifier, &reference.raw, T::CODE, mean, std_dev, alpha, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}

/// `poprand::truncatedNormal` with a null seed.
pub fn truncated_normal_unseeded<T: Element>(graph: &Graph, seed_modifier: u32, reference: &Tensor, mean: f64, std_dev: f64, alpha: f64, seq: &mut Sequence) -> Result<Tensor, Error> {
    check_owner(graph, &[reference], seq)?;
    let mut raw_graph = graph.cell.borrow_mut();
    let raw = ffi::truncated_normal_unseeded(raw_graph.pin_mut(), seed_modifier, &reference.raw, T::CODE, mean, std_dev, alpha, seq.raw.pin_mut())?;
    Ok(Tensor { graph: graph.cell.clone(), raw })
}
