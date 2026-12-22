mod package_inputs;

/// Large embedded UTF-8 texts (licences, render and physical JSON catalogs) stored zlib-compressed
/// alongside their staged copies so they do not bloat `.rodata` or duplicate across crates.
const COMPRESSED_TEXT_INPUTS: &[&str] = &[
    "LICENSE-APACHE",
    "LICENSE-MIT",
    "NOTICE",
    "THIRD-PARTY-LICENSES.txt",
    "assets/render/catalog/capabilities.json",
    "assets/render/catalog/environments.json",
    "assets/render/catalog/lighting.json",
    "assets/render/catalog/materials.json",
    "assets/render/catalog/quality-presets.json",
    "assets/render/catalog/scene-presets.json",
    "assets/render/physical/bindings.json",
    "assets/render/physical/exports/native-cards.json",
    "assets/render/physical/profiles.json",
    "assets/render/physical/quantities.json",
    "assets/render/physical/sources.json",
    "assets/render/selene/materials/appearance-pack.json",
    "assets/render/selene/scenes/shots.json",
    "assets/render/starter/environments/manifest.json",
    "assets/render/starter/lighting/exports/rigs.json",
    "assets/render/starter/materials/manifest.json",
    "assets/render/starter/materials/source/recipes.json",
];

fn compress_text_inputs() -> Result<(), Box<dyn std::error::Error>> {
    use flate2::{Compression, write::ZlibEncoder};
    use std::io::Write;
    let base = std::path::PathBuf::from(std::env::var_os("OUT_DIR").ok_or("missing OUT_DIR")?).join("package-inputs");
    for rel in COMPRESSED_TEXT_INPUTS {
        let src = base.join(rel);
        let bytes = std::fs::read(&src)?;
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::best());
        encoder.write_all(&bytes)?;
        let packed = encoder.finish()?;
        let dst = base.join(format!("{rel}.z"));
        std::fs::write(&dst, packed)?;
    }
    Ok(())
}

fn main() {
    if let Err(error) = package_inputs::prepare() {
        println!("cargo::warning=package inputs: {error}");
        std::process::exit(1);
    }
    if let Err(error) = compress_text_inputs() {
        println!("cargo::warning=compress text inputs: {error}");
        std::process::exit(1);
    }
}
