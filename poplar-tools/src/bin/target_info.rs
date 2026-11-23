//! Replaces `target_info.cpp`: read-only metadata for device 0. Never attaches.

use std::process::ExitCode;

fn main() -> ExitCode {
    match query() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("target metadata query failed: {}", error.message());
            ExitCode::FAILURE
        }
    }
}

fn query() -> Result<(), poplar::Error> {
    let device = poplar::get_device(0)?;
    let target = device.target()?;
    let tiles = target.tiles_per_ipu()?;
    let bytes = target.bytes_per_tile()?;
    println!("device_id={}", device.id()?);
    println!("attached={}", u8::from(device.is_attached()?));
    println!("num_ipus={}", target.num_ipus()?);
    println!("tiles_per_ipu={tiles}");
    println!("bytes_per_tile={bytes}");
    println!(
        "tile_memory_per_ipu_bytes={}",
        u64::from(tiles) * u64::from(bytes)
    );
    Ok(())
}
