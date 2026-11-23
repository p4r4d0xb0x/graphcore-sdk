//! Applies the Poplar link policy published by `poplar-sys` (`links = "poplar"`) to this
//! package's own executables (binaries, tests and examples). See README.md, "Link flags".

fn main() {
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    // docs.rs builds documentation only; poplar-sys publishes no link metadata there.
    if std::env::var_os("DOCS_RS").is_some() {
        return;
    }
    let lib_dir = std::env::var("DEP_POPLAR_LIB_DIR")
        .expect("DEP_POPLAR_LIB_DIR is set by the poplar-sys build script");
    let exports_map = std::env::var("DEP_POPLAR_EXPORTS_MAP")
        .expect("DEP_POPLAR_EXPORTS_MAP is set by the poplar-sys build script");
    println!("cargo:rerun-if-env-changed=DEP_POPLAR_LIB_DIR");
    println!("cargo:rerun-if-env-changed=DEP_POPLAR_EXPORTS_MAP");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
    println!("cargo:rustc-link-arg=-Wl,--version-script={exports_map}");
}
