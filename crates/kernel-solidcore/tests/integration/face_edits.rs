//! Face edits (offset, move and turn faces) on imported parts, with "Certify geometry" off, the
//! app's default for new designs: the body built must be the one the certified run builds.

// The adapter's own tests and examples, written against the router's name for it.
extern crate solidcraft_kernel_solidcore as solidcraft_kernel;

use cad_geom::vec_geom::Vec3Geom;
use solidcore_record::Vec3;
use solidcraft_kernel::rigor::{Rigor, with_rigor};
use solidcraft_kernel::{Body, MeshTolerance, measure, offset_faces, step_import, transform_face, validity};

/// NIST CTC-01 (the NIST MBE PMI Validation and Conformance Testing Project, public domain):
/// a plate of 139 faces whose tolerance is 0.0254.
fn ctc_01() -> Body {
    let text = include_str!("../fixtures/nist_ctc_01_asme1_rd.stp");
    let read = step_import(text).unwrap();
    let body = &read.bodies.first().expect("one body").body;
    Body::from_record(body.record().clone()).unwrap()
}

/// A point inside each face in `faces`: the centroid of its largest display triangle, with the
/// face's normal there, computed from a single shared display mesh.
fn on_faces(b: &Body, faces: &[usize]) -> Vec<(Vec3, Vec3)> {
    let size = b.size();
    let mesh = b.mesh(&MeshTolerance { chord: (size * 1e-3).max(1e-3), angle: Some(0.3) }).unwrap();
    let targets: Vec<u32> = faces.iter().map(|&f| u32::try_from(f).unwrap()).collect();
    let mut best: Vec<Option<(f64, Vec3, Vec3)>> = vec![None; faces.len()];
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let Some(face_id) = mesh.tri_face.get(t).copied() else {
            continue;
        };
        let Some(slot) = targets.iter().position(|&f| f == face_id) else {
            continue;
        };
        let p: Vec<Vec3> = tri.iter().map(|&i| mesh.positions[i as usize]).collect();
        let area = (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5;
        if best[slot].is_none_or(|(a, _, _)| area > a) {
            let n = tri.iter().map(|&i| mesh.normals[i as usize]).fold(Vec3::ZERO, |a, b| a + b);
            best[slot] = Some((area, (p[0] + p[1] + p[2]) * (1.0 / 3.0), n.normalized().unwrap()));
        }
    }
    best.into_iter()
        .map(|b| {
            let (_, at, normal) = b.expect("the face is drawn");
            (at, normal)
        })
        .collect()
}

/// With "Certify geometry" off, offsetting, moving or turning a face of CTC-01 by 2 raised edges
/// to 4 and more from sampled trim gaps that the proof does not enclose (trims already on the
/// moved face, their edges' curves not yet moved), and the body could not be read back.
#[test]
fn ctc_01_face_edits_build_with_certify_off_as_certified() {
    let part = ctc_01();
    let faces = [0usize, 46, 104];
    let anchors = on_faces(&part, &faces);

    #[derive(Clone, Copy)]
    enum EditKind {
        Offset { at: Vec3 },
        Move { at: Vec3, delta: Vec3 },
        Turn { at: Vec3, axis: Vec3 },
    }
    let mut edits: Vec<(String, EditKind)> = Vec::with_capacity(7);
    for (&face, &(at, normal)) in faces.iter().zip(&anchors) {
        edits.push((format!("offset face {face} by 2"), EditKind::Offset { at }));
        edits.push((format!("move face {face} by 2"), EditKind::Move { at, delta: normal * 2.0 }));
    }
    let (at0, normal0) = anchors[0];
    let axis = normal0.cross(if normal0.x.abs() < 0.9 { Vec3::X } else { Vec3::Y }).normalized().unwrap();
    edits.push(("turn face 0 by 2 degrees".into(), EditKind::Turn { at: at0, axis }));

    let mut work = Vec::with_capacity(edits.len() * 2);
    for (idx, _) in edits.iter().enumerate() {
        work.push((idx, Rigor::Certified));
        work.push((idx, Rigor::Fast));
    }
    let volumes = crate::run_parallel(work, |(idx, rigor)| {
        let (ref what, kind) = edits[idx];
        let body = with_rigor(rigor, || match kind {
            EditKind::Offset { at } => offset_faces(&part, &[at], 2.0).unwrap(),
            EditKind::Move { at, delta } => transform_face(&part, at, delta, at, Vec3::Z, 0.0).unwrap(),
            EditKind::Turn { at, axis } => transform_face(&part, at, Vec3::ZERO, at, axis, 2f64.to_radians()).unwrap(),
        });
        assert!(body.is_manifold_solid().unwrap(), "{what}: {rigor:?} not a solid");
        if matches!(rigor, Rigor::Fast) {
            assert!(validity(&body).record.is_ok(), "{what}: fast fails the record check");
            let widest = body.record().edges.iter().map(|e| e.tolerance).fold(0.0_f64, f64::max);
            assert!(widest <= 1.0, "{what}: an edge tolerance of {widest}");
        }
        measure(&body).unwrap().volume
    });
    for (idx, (what, _)) in edits.iter().enumerate() {
        let v_certified = volumes[idx * 2];
        let v_fast = volumes[idx * 2 + 1];
        assert!((v_fast - v_certified).abs() <= 1e-9 * v_certified, "{what}: volume {v_fast} where certified is {v_certified}");
    }
}
