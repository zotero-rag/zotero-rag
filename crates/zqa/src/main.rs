use dotenv::dotenv;

fn main() {
    // Load `.env` while single-threaded, before Tokio spawns worker threads.
    dotenv().ok();

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("Error: failed to initialize async runtime: {e}");
            std::process::exit(1);
        }
    };

    if let Err(e) = runtime.block_on(zqa::run()) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
