//! Replaces `all_targets.cpp`: read-only metadata for device ids 0..8. Never attaches.

use std::process::ExitCode;

fn main() -> ExitCode {
    match query() {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => {
            // The C++ tool prints no exception text on this path; keep the same bytes.
            eprintln!("target metadata query failed");
            ExitCode::FAILURE
        }
    }
}

fn query() -> Result<(), poplar::Error> {
    for id in 0..8 {
        let device = poplar::get_device(id)?;
        let target = device.target()?;
        let tiles = target.tiles_per_ipu()?;
        let bytes = target.bytes_per_tile()?;
        println!(
            "id={} attached={} ipus={} tiles={} bytes_per_tile={} tile_bytes={}",
            device.id()?,
            u8::from(device.is_attached()?),
            target.num_ipus()?,
            tiles,
            bytes,
            u64::from(tiles) * u64::from(bytes)
        );
    }
    Ok(())
}
