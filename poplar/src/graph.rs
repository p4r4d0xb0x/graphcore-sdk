//! Core graph building blocks: [`Graph`], [`Tensor`],
//! [`ComputeSet`], [`Vertex`] and [`DataStream`].
//!
//! A `Graph` is a shared, single-threaded handle (`Clone`, not `Send`). Every tensor, compute set,
//! vertex and stream remembers its root graph, and every operation that combines objects checks that
//! they belong to the same root graph before calling into C++.

use std::cell::RefCell;
use std::rc::Rc;

use poplar_sys::{ffi, UniquePtr};

use crate::device::Device;
use crate::element::Element;
use crate::error::Error;

pub(crate) type GraphCell = Rc<RefCell<UniquePtr<ffi::Graph>>>;

/// Graph handle. Clones share one root graph; `!Send` because the Poplar graph is not thread-safe.
#[derive(Clone)]
pub struct Graph {
    pub(crate) cell: GraphCell,
    pub(crate) _parent: Option<GraphCell>,
}

/// Tensor bound to the graph that created it.
pub struct Tensor {
    pub(crate) graph: GraphCell,
    pub(crate) raw: UniquePtr<ffi::Tensor>,
}

/// Compute set created by one graph.
pub struct ComputeSet {
    pub(crate) graph: GraphCell,
    pub(crate) raw: UniquePtr<ffi::ComputeSet>,
}

/// Vertex instance inside a compute set.
pub struct Vertex {
    pub(crate) graph: GraphCell,
    pub(crate) raw: UniquePtr<ffi::VertexRef>,
}

/// Host-device FIFO stream bound to one graph.
pub struct DataStream {
    pub(crate) graph: GraphCell,
    pub(crate) raw: UniquePtr<ffi::DataStream>,
}

impl Graph {
    pub fn new(device: &Device) -> Result<Self, Error> {
        let raw = ffi::graph_new(&device.inner.raw)?;
        Ok(Self {
            cell: Rc::new(RefCell::new(raw)),
            _parent: None,
        })
    }

    /// Adds an `f32` variable. The name is the handle used by host read and write.
    pub fn add_variable_f32(&self, name: &str, shape: &[usize]) -> Result<Tensor, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::graph_add_variable(graph.pin_mut(), name, shape)?;
        Ok(Tensor {
            graph: self.cell.clone(),
            raw,
        })
    }

    /// Registers a host-to-device handle for `tensor`. Must be called before `Engine::compile`.
    pub fn create_host_write(&self, handle: &str, tensor: &Tensor) -> Result<(), Error> {
        self.check_tensor(tensor)?;
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::graph_create_host_write(graph.pin_mut(), handle, &tensor.raw)?)
    }

    /// Registers a device-to-host handle for `tensor`. Must be called before `Engine::compile`.
    pub fn create_host_read(&self, handle: &str, tensor: &Tensor) -> Result<(), Error> {
        self.check_tensor(tensor)?;
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::graph_create_host_read(graph.pin_mut(), handle, &tensor.raw)?)
    }

    pub fn set_tile_mapping(&self, tensor: &Tensor, tile: u32) -> Result<(), Error> {
        self.check_tensor(tensor)?;
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::graph_set_tile_mapping(graph.pin_mut(), &tensor.raw, tile)?)
    }

    /// Loads a compiled codelet object (`.gp`, see `scripts/build_codelets.sh`).
    pub fn add_codelets(&self, path: &str) -> Result<(), Error> {
        let mut graph = self.cell.borrow_mut();
        if ffi::graph_add_codelets(graph.pin_mut(), path)? {
            Ok(())
        } else {
            Err(Error::codelet_load())
        }
    }

    pub fn add_compute_set(&self) -> Result<ComputeSet, Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(ComputeSet {
            graph: self.cell.clone(),
            raw: ffi::graph_add_compute_set(graph.pin_mut())?,
        })
    }

    pub fn add_vertex(&self, set: &ComputeSet, vertex_type: &str) -> Result<Vertex, Error> {
        if !Rc::ptr_eq(&self.cell, &set.graph) {
            return Err(Error::foreign_graph());
        }
        let mut graph = self.cell.borrow_mut();
        Ok(Vertex {
            graph: self.cell.clone(),
            raw: ffi::graph_add_vertex(graph.pin_mut(), &set.raw, vertex_type)?,
        })
    }

    /// Connects vertex field `field` to `tensor`.
    pub fn connect(&self, vertex: &mut Vertex, field: &str, tensor: &Tensor) -> Result<(), Error> {
        self.check_tensor(tensor)?;
        if !Rc::ptr_eq(&self.cell, &vertex.graph) {
            return Err(Error::foreign_graph());
        }
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::graph_connect_vertex(
            graph.pin_mut(),
            vertex.raw.pin_mut(),
            field,
            &tensor.raw,
        )?)
    }

    pub fn set_vertex_tile(&self, vertex: &Vertex, tile: u32) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) {
            return Err(Error::foreign_graph());
        }
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::graph_set_vertex_tile(graph.pin_mut(), &vertex.raw, tile)?)
    }

    /// Host-to-device FIFO of `n` `f32` elements. Connect host memory with `Engine::connect_stream_f32`.
    pub fn add_host_to_device_fifo_f32(&self, handle: &str, n: usize) -> Result<DataStream, Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(DataStream {
            graph: self.cell.clone(),
            raw: ffi::graph_add_host_to_device_fifo(graph.pin_mut(), handle, n)?,
        })
    }

    /// Device-to-host FIFO of `n` `f32` elements.
    pub fn add_device_to_host_fifo_f32(&self, handle: &str, n: usize) -> Result<DataStream, Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(DataStream {
            graph: self.cell.clone(),
            raw: ffi::graph_add_device_to_host_fifo(graph.pin_mut(), handle, n)?,
        })
    }

    fn check_tensor(&self, tensor: &Tensor) -> Result<(), Error> {
        if Rc::ptr_eq(&self.cell, &tensor.graph) {
            Ok(())
        } else {
            Err(Error::foreign_graph())
        }
    }
}

impl Graph {
    /// Adds a variable of element type `T` (see `Element`).
    pub fn add_variable<T: Element>(&self, name: &str, shape: &[usize]) -> Result<Tensor, Error> {
        let mut graph = self.cell.borrow_mut();
        let raw = ffi::graph_add_variable_typed(graph.pin_mut(), name, T::CODE, shape)?;
        Ok(Tensor {
            graph: self.cell.clone(),
            raw,
        })
    }

    pub fn add_host_to_device_fifo<T: Element>(&self, handle: &str, n: usize) -> Result<DataStream, Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(DataStream {
            graph: self.cell.clone(),
            raw: ffi::graph_add_host_to_device_fifo_typed(graph.pin_mut(), handle, T::CODE, n)?,
        })
    }

    pub fn add_device_to_host_fifo<T: Element>(&self, handle: &str, n: usize) -> Result<DataStream, Error> {
        let mut graph = self.cell.borrow_mut();
        Ok(DataStream {
            graph: self.cell.clone(),
            raw: ffi::graph_add_device_to_host_fifo_typed(graph.pin_mut(), handle, T::CODE, n)?,
        })
    }
}

impl Graph {
    /// Connects vertex field `field` to every tensor in `list` (an `ArrayRef<Tensor>` field).
    pub fn connect_list(
        &self,
        vertex: &mut Vertex,
        field: &str,
        list: &crate::tensor_list::TensorList,
    ) -> Result<(), Error> {
        if !Rc::ptr_eq(&self.cell, &vertex.graph) {
            return Err(Error::foreign_graph());
        }
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::graph_connect_list(
            graph.pin_mut(),
            vertex.raw.pin_mut(),
            field,
            &list.raw,
        )?)
    }
}

impl Tensor {
    /// Dimension sizes of this tensor.
    pub fn shape(&self) -> Result<Vec<usize>, Error> {
        Ok(poplar_sys::ffi::tensor_shape(&self.raw)?)
    }

    pub fn rank(&self) -> Result<usize, Error> {
        Ok(poplar_sys::ffi::tensor_rank(&self.raw)?)
    }

    pub fn num_elements(&self) -> Result<usize, Error> {
        Ok(poplar_sys::ffi::tensor_num_elements(&self.raw)?)
    }

    pub fn is_contiguous(&self) -> Result<bool, Error> {
        Ok(poplar_sys::ffi::tensor_is_contiguous(&self.raw)?)
    }

    /// Poplar element type name, for example `float` or `int`.
    pub fn element_type(&self) -> Result<String, Error> {
        Ok(poplar_sys::ffi::tensor_element_type(&self.raw)?)
    }

    /// One-dimensional view of all elements.
    pub fn flatten(&self) -> Result<Tensor, Error> {
        self.view(poplar_sys::ffi::tensor_flatten)
    }

    /// Reshaped view; the element count must match.
    pub fn reshape(&self, shape: &[usize]) -> Result<Tensor, Error> {
        self.view(|raw| poplar_sys::ffi::tensor_reshape(raw, shape))
    }

    /// Dimension permutation view, for example `&[1, 0]` transposes a matrix.
    pub fn dim_shuffle(&self, permutation: &[u32]) -> Result<Tensor, Error> {
        self.view(|raw| poplar_sys::ffi::tensor_dim_shuffle(raw, permutation))
    }

    /// Two-dimensional transpose view.
    pub fn transpose(&self) -> Result<Tensor, Error> {
        self.dim_shuffle(&[1, 0])
    }

    /// Sub-range `begin..end` along `dimension`.
    pub fn slice(&self, begin: usize, end: usize, dimension: u32) -> Result<Tensor, Error> {
        self.view(|raw| poplar_sys::ffi::tensor_slice(raw, begin, end, dimension))
    }

    fn view<F>(&self, make: F) -> Result<Tensor, Error>
    where
        F: FnOnce(&poplar_sys::ffi::Tensor) -> Result<UniquePtr<poplar_sys::ffi::Tensor>, poplar_sys::Exception>,
    {
        Ok(Tensor {
            graph: self.graph.clone(),
            raw: make(&self.raw)?,
        })
    }
}

impl Tensor {
    /// Expands dimensions at the given indices (Poplar `expand`).
    pub fn expand(&self, indices: &[usize]) -> Result<Tensor, Error> {
        self.view(|raw| ffi::tensor_expand(raw, indices))
    }

    /// Removes the size-1 dimensions at the given indices (Poplar `squeeze`).
    pub fn squeeze(&self, indices: &[usize]) -> Result<Tensor, Error> {
        self.view(|raw| ffi::tensor_squeeze(raw, indices))
    }

    /// Selects one element per index in `indices` (Poplar `index`).
    pub fn index(&self, indices: &[usize]) -> Result<Tensor, Error> {
        self.view(|raw| ffi::tensor_index(raw, indices))
    }

    /// Keeps every `stride`-th element along `dimension` (Poplar `subSample`).
    pub fn sub_sample(&self, stride: u32, dimension: u32) -> Result<Tensor, Error> {
        self.view(|raw| ffi::tensor_sub_sample(raw, stride, dimension))
    }

    /// Repeats the tensor `count` times along a new dimension at `dimension` (Poplar `broadcast`).
    pub fn broadcast(&self, count: u32, dimension: u32) -> Result<Tensor, Error> {
        self.view(|raw| ffi::tensor_broadcast(raw, count, dimension))
    }

    /// Reverses element order along `dimension` (Poplar `reverse`).
    pub fn reverse(&self, dimension: u32) -> Result<Tensor, Error> {
        self.view(|raw| ffi::tensor_reverse(raw, dimension))
    }

    /// Sub-tensor at index `index` of the outer dimension (Poplar `operator[]`).
    pub fn subscript(&self, index: usize) -> Result<Tensor, Error> {
        self.view(|raw| ffi::tensor_subscript(raw, index))
    }

    /// Sub-range `begin..end` over all dimensions (Poplar `slice(ArrayRef, ArrayRef)`).
    pub fn slice_nd(&self, begin: &[usize], end: &[usize]) -> Result<Tensor, Error> {
        if begin.len() != end.len() {
            return Err(Error::invalid_input("slice_nd: begin and end lengths differ"));
        }
        self.view(|raw| ffi::tensor_slice_nd(raw, begin, end))
    }
}

impl Tensor {
    /// Sub-tensor covering `region` along `dimension` (Poplar `slice(const Interval&, unsigned)`).
    pub fn slice_interval(&self, region: &crate::interval::Interval, dimension: u32) -> Result<Tensor, Error> {
        self.view(|raw| ffi::tensor_slice_interval(raw, &region.raw, dimension))
    }
}

impl Graph {
    /// Sets the nested tile mapping of `tensor` (Poplar `setTileMapping(const Tensor&, const TileToTensorMapping&)`).
    pub fn set_tile_mapping_nested(&self, tensor: &Tensor, mapping: &crate::tile_mapping::TileMapping) -> Result<(), Error> {
        self.check_tensor(tensor)?;
        let mut graph = self.cell.borrow_mut();
        Ok(ffi::graph_set_tile_mapping_nested(graph.pin_mut(), &tensor.raw, &mapping.raw)?)
    }

    /// Reads the nested tile mapping of `tensor` (Poplar `getTileMapping`).
    pub fn tile_mapping(&self, tensor: &Tensor) -> Result<crate::tile_mapping::TileMapping, Error> {
        self.check_tensor(tensor)?;
        let mut graph = self.cell.borrow_mut();
        Ok(crate::tile_mapping::TileMapping {
            raw: ffi::graph_get_tile_mapping(graph.pin_mut(), &tensor.raw)?,
        })
    }
}
