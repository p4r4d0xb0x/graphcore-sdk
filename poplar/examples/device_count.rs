//! P1 smoke: prints the number of devices the Poplar device manager reports.
//! Capability check only; does not attach a device or compile a graph.

fn main() -> Result<(), poplar::Error> {
    println!("{}", poplar::device_count()?);
    Ok(())
}
