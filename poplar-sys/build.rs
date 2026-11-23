use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const REQUIRED_POPC_VERSION: &str = "POPLAR version 3.3.0";
// Link order required by the Poplar 3.3.0 libraries (DEC-261120-rust-poplar-wrapper-b751).
const POPLAR_LIBS: [&str; 7] = [
    "popsparse", "popnn", "poplin", "poprand", "popops", "poputil", "poplar",
];

fn main() {
    println!("cargo:rerun-if-env-changed=POPLAR_SDK_ENABLED");
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    // docs.rs has no Poplar SDK. rustdoc only needs the Rust side of the bridges, so the SDK check,
    // the C++ shim compile and all link directives are skipped there.
    if std::env::var_os("DOCS_RS").is_some() {
        return;
    }
    println!("cargo:rerun-if-changed=src/lib.rs");

    let root = PathBuf::from(
        std::env::var("POPLAR_SDK_ENABLED").unwrap_or_else(|_| "/opt/poplar".to_owned()),
    );
    let include = root.join("include");
    assert!(
        include.join("poplar/Graph.hpp").is_file(),
        "Poplar headers not found: {}/poplar/Graph.hpp",
        include.display()
    );
    check_popc_version(&root);

    // Bridges: the core bridge in src/lib.rs plus every src/bridge/<lib>.rs (sorted).
    // Shims: every shim/*.cc (sorted). Files are listed one by one because a directory entry
    // does not reliably trigger a rebuild.
    let mut bridges = vec![PathBuf::from("src/lib.rs")];
    bridges.extend(sorted_entries("src/bridge", "rs"));
    let shims = sorted_entries("shim", "cc");
    let headers = sorted_entries("shim", "h");
    for path in bridges.iter().chain(shims.iter()).chain(headers.iter()) {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    // Generated headers keep the `poplar-sys/...` include prefix used by shim/*.cc, independent of
    // the package name (`graphcore-poplar-sys`), which cxx-build would use by default.
    cxx_build::CFG.include_prefix = "poplar-sys";
    let mut build = cxx_build::bridges(&bridges);
    build.std("c++17").include(&include).include("shim");
    for shim in &shims {
        build.file(shim);
    }
    build.compile("poplar_shim");

    let lib_dir = root.join("lib");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    for lib in POPLAR_LIBS {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");

    emit_link_policy(&root, &lib_dir);
}

/// Link policy for every executable that links Poplar (see README.md, "Link flags").
///
/// - `-rpath <sdk>/lib`: the SDK libraries are resolved at run time without `LD_LIBRARY_PATH`.
/// - `--version-script link/exports.map` (`local: *`): the executable exports no symbols.
///   libpva/libpoplar define their own `rust::cxxbridge1` runtime and C++ template instances;
///   exported copies from the executable would interpose them and corrupt the heap.
///
/// `cargo:rustc-link-arg` only reaches this package's own tests and examples, so the same values
/// are published as `links` metadata (`DEP_POPLAR_LIB_DIR`, `DEP_POPLAR_EXPORTS_MAP`) for the
/// build scripts of direct dependents.
fn emit_link_policy(root: &Path, lib_dir: &Path) {
    let manifest_dir = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
    );
    let exports_map = manifest_dir.join("link/exports.map");
    assert!(
        exports_map.is_file(),
        "link version script not found: {}",
        exports_map.display()
    );
    println!("cargo:rerun-if-changed=link/exports.map");

    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,--version-script={}", exports_map.display());

    println!("cargo:root={}", root.display());
    println!("cargo:lib_dir={}", lib_dir.display());
    println!("cargo:exports_map={}", exports_map.display());
}

fn sorted_entries(dir: &str, extension: &str) -> Vec<PathBuf> {
    let entries = fs::read_dir(dir).unwrap_or_else(|e| panic!("cannot read {dir}: {e}"));
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_file() && path.extension().is_some_and(|ext| ext == extension))
        .collect();
    paths.sort();
    paths
}

fn check_popc_version(root: &Path) {
    let popc = root.join("bin/popc");
    let output = Command::new(&popc)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", popc.display()));
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        text.contains(REQUIRED_POPC_VERSION),
        "{} must report `{REQUIRED_POPC_VERSION}`, got: {}",
        popc.display(),
        text.trim()
    );
}
