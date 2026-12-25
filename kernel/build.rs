//! Lets the binaries that embed Python (`cargo test`) find libpython when they run. Both calls add nothing to an
//! extension build, which links no libpython.

fn main() {
    pyo3_build_config::add_libpython_rpath_link_args();
    // macOS with a framework Python (the system one): its install name is relative to an rpath
    pyo3_build_config::add_python_framework_link_args();
}
