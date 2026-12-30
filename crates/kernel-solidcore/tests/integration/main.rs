//! Consolidated integration test binary for `solidcraft-kernel-solidcore`.
//!
//! Combines 13 standalone integration test targets into a single binary to avoid linking
//! ~2.3 GB of duplicate test executables on every `solidcraft-kernel-solidcore` rebuild (#25666).
//! `boolean_props` and `step_export_bytes` remain separate binaries because `.config/nextest.toml`
//! and CI workflows filter them by `binary(...)`; `kept_import_reads_in_place` remains separate
//! because it installs `#[global_allocator] static ALLOC: dhat::Alloc`, which serializes heap
//! allocations behind a global mutex and would penalize all other integration tests.

mod ball_on_a_rolls_face;
mod blend_definition_record;
mod boolean_after_measuring;
mod chamfer_curved_holder;
mod face_edits;
mod hidden_lines;
mod measure_after_step_round_trip;
mod measure_moved_part;
mod mesh_closed_bench;
mod revolve_on_axis;
mod shell_barrel;
mod step_import_key_copy;
mod vertex_chamfer;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

pub(crate) fn run_parallel<T, R, F>(items: Vec<T>, f: F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(T) -> R + Sync,
{
    let n = items.len();
    if n <= 1 {
        return items.into_iter().map(f).collect();
    }
    let workers = std::thread::available_parallelism().map(usize::from).unwrap_or(1).min(n);
    if workers <= 1 {
        return items.into_iter().map(f).collect();
    }
    let inputs: Vec<Mutex<Option<T>>> = items.into_iter().map(|x| Mutex::new(Some(x))).collect();
    let outputs: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let f_ref = &f;
    let inputs_ref = &inputs;
    let outputs_ref = &outputs;
    let next_ref = &next;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers - 1);
        let worker = || loop {
            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
            if idx >= n {
                break;
            }
            let item = inputs_ref[idx].lock().unwrap().take().unwrap();
            let res = f_ref(item);
            *outputs_ref[idx].lock().unwrap() = Some(res);
        };
        for _ in 0..(workers - 1) {
            handles.push(std::thread::Builder::new().stack_size(WORKER_STACK_BYTES).spawn_scoped(s, worker).expect("spawn integration worker"));
        }
        worker();
        for h in handles {
            if let Err(payload) = h.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
    outputs.into_iter().map(|slot| slot.into_inner().unwrap().unwrap()).collect()
}

pub(crate) fn run_parallel_ref<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    run_parallel((0..items.len()).collect(), |i| f(&items[i]))
}
