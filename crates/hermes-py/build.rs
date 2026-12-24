//! Build script ensuring `hermes-py` links cleanly both under Maturin (`extension-module`)
//! and under `cargo test --workspace` on macOS (where Python3.framework uses `@rpath`).

fn main() {
    if std::env::var_os("CARGO_FEATURE_EXTENSION_MODULE").is_some() {
        pyo3_build_config::add_extension_module_link_args();
    } else {
        #[cfg(target_os = "macos")]
        configure_macos_rpath();
    }
}

#[cfg(target_os = "macos")]
fn configure_macos_rpath() {
    use std::path::Path;

    let config = pyo3_build_config::get();
    if let Some(lib_dir) = &config.lib_dir {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");

        // If Python is a macOS `.framework` (e.g. Xcode Python3.framework), its install name
        // is `@rpath/Python3.framework/...`, so the rpath must include the directory containing
        // the `.framework` bundle.
        let mut cursor = Some(Path::new(lib_dir.as_str()));
        while let Some(path) = cursor {
            if path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext == "framework")
            {
                if let Some(frameworks_dir) = path.parent() {
                    println!(
                        "cargo:rustc-link-arg=-Wl,-rpath,{}",
                        frameworks_dir.display()
                    );
                }
                break;
            }
            cursor = path.parent();
        }
    }
}
