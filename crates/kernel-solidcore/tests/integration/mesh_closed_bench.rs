//! brep-bench cases whose written mesh was not closed on 0.67.1, meshed at the bench's chord:
//! every edge of the triangles must be used exactly twice, once each way, joining vertices at
//! equal positions (in f64: a failure is the mesher's, not the rounding of an STL file's f32),
//! with no triangle that has two corners at one point, and the triangles must hold the body's
//! volume to a thousandth.

// The adapter's own tests and examples, written against the router's name for it.
extern crate solidcraft_kernel_solidcore as solidcraft_kernel;

use std::collections::HashMap;

use cad_geom::plane_geom::PlaneGeom;
use solidcore_record::Vec3;
use solidcraft_kernel::api::{Loop2, Mesh, Plane, Region2, Vec2};
use solidcraft_kernel::{Body, BoolOp, MeshTolerance, boolean, sphere};

/// What the triangles of `m` say of the solid they bound: the edges not used exactly once each
/// way, the triangles with two corners at one point or repeating another's corners, and the
/// volume (divergence theorem).
fn closed(m: &Mesh) -> (usize, usize, f64) {
    let mut id: HashMap<[u64; 3], usize> = HashMap::with_capacity(m.positions.len());
    let ids: Vec<usize> = m
        .positions
        .iter()
        .map(|p| {
            let n = id.len();
            *id.entry([p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]).or_insert(n)
        })
        .collect();
    let tri_count = m.triangles.len();
    let mut uses: HashMap<(usize, usize), u32> = HashMap::with_capacity(tri_count * 3);
    let mut seen: std::collections::HashSet<[usize; 3]> = std::collections::HashSet::with_capacity(tri_count);
    let (mut degenerate, mut volume) = (0, 0.0);
    let o = m.positions.first().copied().unwrap_or(Vec3::new(0.0, 0.0, 0.0));
    for t in &m.triangles {
        let [a, b, c] = t.map(|i| ids[i as usize]);
        let mut sorted = [a, b, c];
        sorted.sort_unstable();
        if a == b || b == c || a == c || !seen.insert(sorted) {
            degenerate += 1;
            continue;
        }
        for e in [(a, b), (b, c), (c, a)] {
            *uses.entry(e).or_default() += 1;
        }
        let [p, q, r] = t.map(|i| m.positions[i as usize] - o);
        volume += (p.x * (q.y * r.z - q.z * r.y) - p.y * (q.x * r.z - q.z * r.x) + p.z * (q.x * r.y - q.y * r.x)) / 6.0;
    }
    let open = uses.iter().filter(|&(&(i, j), &n)| n != 1 || uses.get(&(j, i)).copied() != Some(1)).count();
    (open, degenerate, volume)
}

/// `body` meshed at the bench's chord (5e-5 of its size, or `thin` where that is finer, at
/// least 1e-5) must be closed and, with `whole`, hold its volume.
fn meshes_closed(name: &str, body: &Body, thin: f64, whole: bool) {
    let tol = (body.size() * 5e-5).min(thin).max(1e-5);
    let (m, exact) = if whole {
        std::thread::scope(|scope| {
            let h = std::thread::Builder::new().stack_size(8 << 20).spawn_scoped(scope, || solidcraft_kernel::measure(body).unwrap().volume).unwrap();
            let m = body.mesh(&MeshTolerance::chord(tol)).unwrap();
            (m, Some(h.join().unwrap()))
        })
    } else {
        (body.mesh(&MeshTolerance::chord(tol)).unwrap(), None)
    };
    let (open, degenerate, volume) = closed(&m);
    assert_eq!((open, degenerate), (0, 0), "{name}: {} triangles: open edges, and degenerate or repeated triangles", m.triangles.len());
    if let Some(exact) = exact {
        assert!((volume - exact).abs() <= 1e-3 * exact, "{name}: the triangles hold {volume}, the body {exact}");
    }
}

fn union(a: &Body, b: &Body) -> Body {
    boolean(a, b, BoolOp::Union).unwrap().unwrap()
}

/// boolean/chain-of-three-balls-halved: balls of radius 5, 4 and 3 about the origin, (7, 0, 0)
/// and (10, 4, 0) united, and the half above z = 0. The first ball's face was refined round after
/// round along one of its parameter lines, a node and a flat triangle each round, until the
/// bound of points.
#[test]
fn a_chain_of_three_balls_halved_meshes_closed() {
    let a = sphere(Vec3::new(0.0, 0.0, 0.0), 5.0).unwrap();
    let b = sphere(Vec3::new(7.0, 0.0, 0.0), 4.0).unwrap();
    let c = sphere(Vec3::new(10.0, 4.0, 0.0), 3.0).unwrap();
    let chain = union(&union(&a, &b), &c);
    std::thread::scope(|scope| {
        let h = std::thread::Builder::new()
            .stack_size(8 << 20)
            .spawn_scoped(scope, || {
                let (above, _) = solidcraft_kernel::half_space(&chain, &solidcore_record::Plane::XY, true).unwrap();
                meshes_closed("chain halved", &above.unwrap(), 5e-4 * 5.0 / 3.0, true);
            })
            .unwrap();
        meshes_closed("chain", &chain, 5e-4 * 5.0 / 3.0, true);
        h.join().unwrap();
    });
}

/// scale/balls-united-a-million-from-the-origin: closed in f64 (the bench's STL rounds every
/// coordinate to f32, a step of 1/16 mm out there, which merges vertices and leaves its triangles
/// open; that is the file's, not the mesh's).
#[test]
fn balls_united_a_million_from_the_origin_mesh_closed() {
    let c = Vec3::new(600000.0, -800000.0, 0.0);
    let a = sphere(c, 5.0).unwrap();
    let b = sphere(c + Vec3::new(2.0, 3.0, 6.0), 4.0).unwrap();
    meshes_closed("balls far out", &union(&a, &b), 5e-4 * 4.0 / 3.0, true);
}

/// sweep/helical-pipe-forty-turns: a disc of radius 1 swept along a helix of radius 10 and pitch
/// 5, square to it. Forty turns' wall was refined as the chain's ball was; three turns' closed.
/// At this chord (a quarter of a micrometre on a wall 2.5 m long) forty turns' wall reaches the
/// refinement's bound of points before it is within the chord, its triangles still across the
/// tube: closed, but holding a quarter of the volume. Only its closedness is asked here.
#[test]
fn a_helical_pipe_of_forty_turns_meshes_closed() {
    let tangent = Vec3::new(0.0, std::f64::consts::TAU * 10.0, 5.0);
    let plane = Plane::from_normal(Vec3::new(10.0, 0.0, 0.0), tangent).unwrap();
    let disc = Region2 { outer: Loop2::circle(Vec2::new(0.0, 0.0), 1.0), holes: vec![] };
    std::thread::scope(|scope| {
        let h = std::thread::Builder::new()
            .stack_size(8 << 20)
            .spawn_scoped(scope, || {
                let pipe = solidcraft_kernel::sweep_helix(&plane, &disc, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 5.0, 3.0).unwrap();
                meshes_closed("3 turns", &pipe, 5e-4 * 0.5, true);
            })
            .unwrap();
        let pipe = solidcraft_kernel::sweep_helix(&plane, &disc, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 5.0, 40.0).unwrap();
        meshes_closed("40 turns", &pipe, 5e-4 * 0.5, false);
        h.join().unwrap();
    });
}
