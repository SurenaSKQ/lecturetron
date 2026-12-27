fn main() {
    match wavo::devices() {
        Ok(devices) if devices.is_empty() => {
            println!("No wavo-compatible compute devices were found.");
        }
        Ok(devices) => {
            for (index, device) in devices.iter().enumerate() {
                println!(
                    "{index}: {} | {:?} | {:?} | {} | {:?}",
                    device.name, device.api, device.kind, device.driver, device.kernels
                );
            }
        }
        Err(error) => {
            eprintln!("Device enumeration failed: {error}");
            std::process::exit(1);
        }
    }
}
