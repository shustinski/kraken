use pyo3::prelude::*;

mod bands;
mod batch;
mod bright;
mod cif;
mod detectors;
mod display;
mod edgeguided;
mod geometry;
mod graphs;
mod image;
mod legacy;
mod metal;
mod outputs;
mod pipeline;
mod sem;
mod stages;
mod stitched;
mod structural;
mod topology;
mod tune;
mod vector;
mod via;
mod watershed;

#[pymodule]
fn backend(m: &Bound<'_, PyModule>) -> PyResult<()> {
    batch::register(m)?;
    legacy::register(m)?;
    stages::register(m)?;
    display::register(m)?;
    stitched::register(m)?;
    edgeguided::register(m)?;
    outputs::register(m)?;
    bright::register(m)?;
    tune::register(m)?;
    bands::register(m)?;
    sem::register(m)?;
    structural::register(m)?;
    graphs::register(m)?;
    metal::register(m)?;
    pipeline::register(m)?;
    detectors::register(m)?;
    watershed::register(m)?;
    image::register(m)?;
    topology::register(m)?;
    geometry::register(m)?;
    cif::register(m)?;
    via::register(m)?;
    vector::register(m)
}
