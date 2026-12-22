//! SolidCraft's licence texts and the third-party licences, built into every program so a single
//! downloaded executable carries them (Help ▸ About ▸ Licences, `solidcraft-cli licences`).
//! THIRD-PARTY-LICENSES.txt is written by `cargo xtask licences` and checked by `cargo xtask ci`.

use std::io::Read;
use std::sync::OnceLock;

static LICENSE_MIT_Z: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/package-inputs/LICENSE-MIT.z"));
static LICENSE_APACHE_Z: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/package-inputs/LICENSE-APACHE.z"));
static NOTICE_Z: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/package-inputs/NOTICE.z"));
static THIRD_PARTY_Z: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/package-inputs/THIRD-PARTY-LICENSES.txt.z"));

/// Inflates a zlib-compressed UTF-8 static asset built by `build.rs`.
pub fn inflate_text(compressed: &[u8]) -> String {
    let mut out = String::new();
    let _ = flate2::read::ZlibDecoder::new(compressed).read_to_string(&mut out);
    out
}

/// The MIT licence text, inflated once on first access.
pub fn license_mit() -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| inflate_text(LICENSE_MIT_Z))
}

/// The Apache-2.0 licence text, inflated once on first access.
pub fn license_apache() -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| inflate_text(LICENSE_APACHE_Z))
}

/// The NOTICE text, inflated once on first access.
pub fn notice() -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| inflate_text(NOTICE_Z))
}

/// The combined third-party licence notices, inflated once on first access.
pub fn third_party() -> &'static str {
    static TEXT: OnceLock<String> = OnceLock::new();
    TEXT.get_or_init(|| inflate_text(THIRD_PARTY_Z))
}

/// Everything, as one text.
pub fn all() -> String {
    let rule = "=".repeat(80);
    let notice = notice();
    let mit = license_mit();
    let apache = license_apache();
    let third_party = third_party();
    format!(
        "SolidCraft is licensed under the MIT License or the Apache License, Version 2.0, at your option.\n\n{rule}\nNOTICE\n{rule}\n\n{notice}\n{rule}\nLICENSE-MIT\n{rule}\n\n{mit}\n{rule}\nLICENSE-APACHE\n{rule}\n\n{apache}\n{rule}\n{third_party}"
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_licences_are_built_in() {
        assert!(super::license_mit().contains("MIT License") && super::license_apache().contains("Apache License"));
        assert!(super::third_party().contains("wgpu") && super::third_party().contains("egui"));
        assert!(super::all().contains("NOTICE"));
    }
}
