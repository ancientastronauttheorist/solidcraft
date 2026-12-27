//! Consolidated integration test binary for `solidcraft-kernel-solidcore`.
//!
//! Combines 14 standalone integration test targets into a single binary to avoid linking
//! ~2.5 GB of duplicate test executables on every `solidcraft-kernel-solidcore` rebuild (#25666).
//! `boolean_props` and `step_export_bytes` remain separate binaries because `.config/nextest.toml`
//! and CI workflows filter them by `binary(...)`.

mod ball_on_a_rolls_face;
mod blend_definition_record;
mod boolean_after_measuring;
mod chamfer_curved_holder;
mod face_edits;
mod hidden_lines;
mod kept_import_reads_in_place;
mod measure_after_step_round_trip;
mod measure_moved_part;
mod mesh_closed_bench;
mod revolve_on_axis;
mod shell_barrel;
mod step_import_key_copy;
mod vertex_chamfer;
