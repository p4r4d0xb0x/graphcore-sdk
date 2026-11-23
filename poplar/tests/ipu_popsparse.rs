//! popsparse IPU tests (sibling `popsparse+perf`). D6 is WRITTEN BUT NOT RUN by the sibling: run only
//! through scripts/run_ipu_tests.sh by the integration owner. Test case: static CSR sparse x dense matmul
//! against a host f64 reference.
#![cfg(feature = "ipu-tests")]

use poplar::popsparse::{self, static_, Block, CsrMatrix};
use poplar::{get_device, Engine, Graph, OptionFlags, Sequence};

const M: usize = 8;
const K: usize = 8;
const N: usize = 4;

/// Absolute tolerance between the f32 device output and the host f64 reference. Declared, not measured:
/// the sibling has not executed this test on an IPU.
const D6_ABS_TOL: f64 = 1e-4;

/// Deterministic `M x K` sparse matrix (about 50% nonzero, checkerboard pattern). Returns the dense
/// f64 values and the equivalent CSR (`row_indices` holds the M + 1 row offsets).
fn sparse_lhs() -> (Vec<f64>, CsrMatrix<f32>) {
    let mut dense = vec![0.0_f64; M * K];
    let mut nz_values = Vec::new();
    let mut column_indices = Vec::new();
    let mut row_offsets = vec![0_usize];
    for i in 0..M {
        for j in 0..K {
            if (i + j) % 2 == 0 {
                let value = (i + 1) as f64 * 0.5 + j as f64 * 0.25;
                dense[i * K + j] = value;
                nz_values.push(value as f32);
                column_indices.push(j);
            }
        }
        row_offsets.push(nz_values.len());
    }
    let csr = CsrMatrix::with_shape(M, K, nz_values, column_indices, row_offsets, Block::new([1, 1]));
    (dense, csr)
}

/// Dense `K x N` right operand, row-major, with exact f32 values.
fn dense_rhs() -> Vec<f32> {
    (0..K * N)
        .map(|idx| {
            let (k, n) = (idx / N, idx % N);
            (k as f32 - n as f32) * 0.125
        })
        .collect()
}

/// Host f64 reference `C = A x B` for row-major `A` (M x K) and `B` (K x N).
fn host_reference(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0_f64; M * N];
    for i in 0..M {
        for n in 0..N {
            c[i * N + n] = (0..K).map(|k| a[i * K + k] * b[k * N + n]).sum::<f64>();
        }
    }
    c
}

#[test]
#[ignore = "physical IPU; run through scripts/run_ipu_tests.sh"]
fn d6_static_sparse_dense_matmul_matches_host_f64() {
    let (dense_lhs, csr) = sparse_lhs();
    let rhs = dense_rhs();
    let rhs_f64: Vec<f64> = rhs.iter().map(|v| f64::from(*v)).collect();
    let expected = host_reference(&dense_lhs, &rhs_f64);

    let device = get_device(0).expect("device 0");
    assert!(device.attach().expect("attach"), "device 0 did not attach");

    let graph = Graph::new(&device).expect("graph");
    popsparse::add_codelets(&graph).expect("popsparse codelets");
    let params = static_::MatMulParams::for_sparse_dense(1, M, K, N).expect("params");
    let options = OptionFlags::new();
    let lhs = static_::create_sparse_dense_matmul_lhs::<f32>(&graph, &params, &csr, "d6_lhs", &options, None)
        .expect("sparse lhs");
    let rhs_tensor = static_::create_sparse_dense_matmul_rhs::<f32>(&graph, &params, &csr, "d6_rhs", &options, None)
        .expect("dense rhs");
    graph.create_host_write("d6_rhs", &rhs_tensor).expect("host write rhs");

    let mut program = Sequence::new(&graph).expect("sequence");
    let out = static_::sparse_dense_matmul(&graph, &lhs, &rhs_tensor, &mut program, false, false, "d6_out", &options, None)
        .expect("sparse x dense matmul");
    graph.create_host_read("d6_out_read", &out).expect("host read out");

    let mut engine = Engine::compile(&graph, &program).expect("compile");
    engine.load(&device).expect("load");
    engine.write_f32("d6_rhs", &rhs).expect("write rhs");
    engine.run(0).expect("run");
    let mut got = vec![0.0_f32; M * N];
    engine.read_f32("d6_out_read", &mut got).expect("read out");

    for (idx, (device_value, host_value)) in got.iter().zip(&expected).enumerate() {
        let diff = (f64::from(*device_value) - host_value).abs();
        assert!(diff <= D6_ABS_TOL, "element {idx}: device {device_value} vs host {host_value}");
    }

    drop(engine);
    device.detach().expect("detach");
}
