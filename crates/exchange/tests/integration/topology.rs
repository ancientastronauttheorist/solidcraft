//! The snapshot contract: edges, corners and free-form faces.

use cad_geom::det::DetMath;

use std::collections::BTreeSet;
use std::f64::consts::PI;

use crate::common::*;
use solidcraft_exchange::{Body, Bounds, ControlPoint, Curve, Edge, Knots, MeshVertex, Mm, Options, Point, Radians, Surface, Tolerance, open};

/// How far welding may move a point of the 30 mm plate (10⁻⁶ of its size, with margin).
const WELD: f64 = 1e-4;

/// The holed plate's edges: 12 box edges, the hole's 2 rim circles and the seam of its wall (one
/// cylinder face, closed along a line). Each is named, its curve is exact, its ends are corners,
/// and its path is a chain of triangle sides running along it.
#[test]
fn edges_are_named_exact_and_traced_by_the_mesh() {
    let s = snap_with(&holed_doc(), Vec::new()).unwrap();
    let b = &s.bodies[0];
    assert_eq!(b.edges.len(), 15, "{:?}", b.edges.iter().map(|e| &e.name).collect::<Vec<_>>());
    let names: BTreeSet<&str> = b.edges.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names.len(), b.edges.len(), "edge names are unique");
    let sides: BTreeSet<(MeshVertex, MeshVertex)> = b
        .faces
        .iter()
        .flat_map(|f| f.triangles.iter())
        .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
        .map(|(a, c)| (a.min(c), a.max(c)))
        .collect();
    let (mut lines, mut circles) = (0, 0);
    for (i, e) in b.edges.iter().enumerate() {
        assert_eq!(e.index.index(), i);
        let (f0, f1) = match e.bounds {
            Bounds::Between(f0, f1) => (f0, f1),
            Bounds::Seam(f) => (f, f),
        };
        assert!(e.path.len() >= 2, "{} has no path", e.name);
        assert!(e.path.windows(2).all(|w| sides.contains(&(w[0].min(w[1]), w[0].max(w[1])))), "{} runs along triangle sides", e.name);
        // Every side of the path lies between the edge's two faces.
        let between = |f: usize, v: MeshVertex, w: MeshVertex| {
            b.faces[f].triangles.iter().any(|t| (0..3).any(|k| (t[k], t[(k + 1) % 3]) == (v, w) || (t[k], t[(k + 1) % 3]) == (w, v)))
        };
        assert!(e.path.windows(2).all(|w| [f0, f1].iter().all(|f| between(f.index(), w[0], w[1]))), "{}", e.name);
        assert!(body_faces_bounded(b, e), "{}", e.name);
        // Its ends are corners, at the path's ends.
        let [start, end] = e.ends.unwrap_or_else(|| panic!("{} has no ends", e.name));
        assert!(dist(b.vertices[start.index()].point.0, at(b, e.path[0])) < WELD, "{}", e.name);
        assert!(dist(b.vertices[end.index()].point.0, at(b, *e.path.last().unwrap())) < WELD, "{}", e.name);
        match e.curve {
            Curve::Line { start: Point(s0), end: Point(s1) } => {
                lines += 1;
                assert!(dist(s0, at(b, e.path[0])) < WELD && dist(s1, at(b, *e.path.last().unwrap())) < WELD, "{}", e.name);
            }
            Curve::Circle { center: Point(c), axis, radius: Mm(r), angle: Radians(angle) } => {
                circles += 1;
                assert!((r - 3.0).abs() < 1e-9 && (c[0] - 10.0).abs() < 1e-9 && (c[1] - 10.0).abs() < 1e-9, "{}", e.name);
                assert!((axis.get()[2].abs() - 1.0).abs() < 1e-9 && (angle - 2.0 * PI).abs() < 1e-9, "{}: a full circle", e.name);
                for v in &e.path {
                    let p = at(b, *v);
                    assert!(((p[0] - 10.0).det_hypot(p[1] - 10.0) - 3.0).abs() < 1e-6, "{}", e.name);
                }
            }
            _ => panic!("{}: {:?}", e.name, e.curve),
        }
    }
    assert_eq!((lines, circles), (13, 2));
}

/// The edge is among the edges of each face it bounds, and its points are its path's positions.
fn body_faces_bounded(b: &Body, e: &Edge) -> bool {
    e.bounds.faces().all(|f| b.edges_of(f).any(|x| x.index == e.index)) && e.points(b).count() == e.path.len()
}

/// The corners: the box's 8 and the ends of the hole's seam. A box corner is where three
/// faces meet; each corner is a mesh vertex; names are unique.
#[test]
fn corners_are_where_edges_end() {
    let s = snap_with(&holed_doc(), Vec::new()).unwrap();
    let b = &s.bodies[0];
    assert_eq!(b.vertices.len(), 10, "{:?}", b.vertices);
    let names: BTreeSet<&str> = b.vertices.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(names.len(), 10);
    for (k, v) in b.vertices.iter().enumerate() {
        assert_eq!(v.index.index(), k);
        let at_mesh = v.position.unwrap_or_else(|| panic!("{} has no mesh vertex", v.name));
        assert!(dist(at(b, at_mesh), v.point.0) < WELD, "{}", v.name);
        assert_eq!(b.edges_at(v.index).count(), v.edges.len());
        for e in b.edges_at(v.index) {
            assert!(e.ends.is_some_and(|ends| ends.contains(&v.index)), "{} {}", v.name, e.name);
        }
    }
    let corner = b.vertices.iter().find(|v| dist(v.point.0, [0.0, 0.0, 0.0]) < 1e-9).unwrap();
    assert_eq!((corner.name.as_str().split('|').count(), corner.edges.len()), (3, 3), "{}", corner.name);
}

/// A point of a NURBS patch (iterative Cox–de Boor), and ∂S/∂u × ∂S/∂v by central differences.
struct Patch<'a> {
    du: usize,
    dv: usize,
    ku: &'a [f64],
    kv: &'a [f64],
    net: &'a [Vec<ControlPoint>],
    /// Pre-weighted homogeneous control points `[x*w, y*w, z*w, w]` for O(du * dv) evaluation.
    hom: Vec<Vec<[f64; 4]>>,
    /// Cached initial coarse search grid `(point, u, v)` shared across all queries on this patch.
    grid: Vec<([f64; 3], f64, f64)>,
    initial_span: (f64, f64),
    u_range: [f64; 2],
    v_range: [f64; 2],
}

/// Active knot span `s` and the `degree + 1` non-zero B-spline basis values `N_{s - degree + k, degree}(t)`
/// (Piegl & Tiller Algorithm A2.1/A2.2), matching the recursive Cox–de Boor definition identically.
#[inline]
fn basis_span_into(knots: &[f64], degree: usize, n_ctrl: usize, t: f64, out: &mut [f64]) -> usize {
    let last = knots[n_ctrl];
    let span = if t >= last {
        // Largest span with non-zero length at the upper domain end (matches `t == last && b == last && a < b`).
        let mut s = n_ctrl - 1;
        while s > degree && knots[s] >= last {
            s -= 1;
        }
        s
    } else if t <= knots[degree] {
        degree
    } else {
        let mut lo = degree;
        let mut hi = n_ctrl;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if t < knots[mid] {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        lo
    };
    let mut left = [0.0f64; 16];
    let mut right = [0.0f64; 16];
    out[0] = 1.0;
    for j in 1..=degree {
        left[j] = t - knots[span + 1 - j];
        right[j] = knots[span + j] - t;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom > 0.0 { out[r] / denom } else { 0.0 };
            out[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        out[j] = saved;
    }
    span
}

#[inline]
fn dist_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

impl<'a> Patch<'a> {
    fn new(du: usize, dv: usize, ku: &'a [f64], kv: &'a [f64], net: &'a [Vec<ControlPoint>]) -> Self {
        assert!(du < 16 && dv < 16, "degree {du}/{dv} exceeds stack buffer");
        let (n_ctrl_u, n_ctrl_v) = (net.len(), net[0].len());
        let u_range = [ku[du], ku[n_ctrl_u]];
        let v_range = [kv[dv], kv[n_ctrl_v]];
        let hom: Vec<Vec<[f64; 4]>> = net
            .iter()
            .map(|row| row.iter().map(|c| [c.point.0[0] * c.weight, c.point.0[1] * c.weight, c.point.0[2] * c.weight, c.weight]).collect())
            .collect();
        let steps = |knots: &[f64]| 16 * knots.windows(2).filter(|w| w[1] > w[0]).count().max(1);
        let (nu, nv) = (steps(ku), steps(kv));
        let u_samples: Vec<(f64, usize, [f64; 16])> = (0..=nu)
            .map(|i| {
                let u = u_range[0] + (u_range[1] - u_range[0]) * i as f64 / nu as f64;
                let mut bu = [0.0; 16];
                let su = basis_span_into(ku, du, n_ctrl_u, u, &mut bu);
                (u, su, bu)
            })
            .collect();
        let v_samples: Vec<(f64, usize, [f64; 16])> = (0..=nv)
            .map(|j| {
                let v = v_range[0] + (v_range[1] - v_range[0]) * j as f64 / nv as f64;
                let mut bv = [0.0; 16];
                let sv = basis_span_into(kv, dv, n_ctrl_v, v, &mut bv);
                (v, sv, bv)
            })
            .collect();
        let mut grid = Vec::with_capacity((nu + 1) * (nv + 1));
        for &(u, su, ref bu) in &u_samples {
            for &(v, sv, ref bv) in &v_samples {
                let pt = Self::eval_from_basis(&hom, du, dv, su, &bu[..=du], sv, &bv[..=dv]);
                grid.push((pt, u, v));
            }
        }
        let initial_span = ((u_range[1] - u_range[0]) / nu as f64, (v_range[1] - v_range[0]) / nv as f64);
        Self { du, dv, ku, kv, net, hom, grid, initial_span, u_range, v_range }
    }

    #[inline]
    fn eval_from_basis(hom: &[Vec<[f64; 4]>], du: usize, dv: usize, su: usize, bu: &[f64], sv: usize, bv: &[f64]) -> [f64; 3] {
        let (mut sx, mut sy, mut sz, mut sw) = (0.0, 0.0, 0.0, 0.0);
        let i0 = su - du;
        let j0 = sv - dv;
        for (a, &b_u) in bu.iter().enumerate() {
            if b_u == 0.0 {
                continue;
            }
            let row = &hom[i0 + a];
            let (mut rx, mut ry, mut rz, mut rw) = (0.0, 0.0, 0.0, 0.0);
            for (b, &b_v) in bv.iter().enumerate() {
                let h = row[j0 + b];
                rx += b_v * h[0];
                ry += b_v * h[1];
                rz += b_v * h[2];
                rw += b_v * h[3];
            }
            sx += b_u * rx;
            sy += b_u * ry;
            sz += b_u * rz;
            sw += b_u * rw;
        }
        [sx / sw, sy / sw, sz / sw]
    }

    fn range(&self) -> ([f64; 2], [f64; 2]) {
        (self.u_range, self.v_range)
    }

    fn at(&self, u: f64, v: f64) -> [f64; 3] {
        let mut bu = [0.0; 16];
        let mut bv = [0.0; 16];
        let su = basis_span_into(self.ku, self.du, self.net.len(), u, &mut bu);
        let sv = basis_span_into(self.kv, self.dv, self.net[0].len(), v, &mut bv);
        Self::eval_from_basis(&self.hom, self.du, self.dv, su, &bu[..=self.du], sv, &bv[..=self.dv])
    }

    /// The parameters of the patch point nearest `p`: the nearest of a grid with 16 steps per knot
    /// span (a patch can hold a whole closed outline, many spans long), then coarse to fine
    /// around it.
    fn nearest(&self, p: [f64; 3]) -> (f64, f64) {
        let ([u0, u1], [v0, v1]) = self.range();
        let (n_ctrl_u, n_ctrl_v) = (self.net.len(), self.net[0].len());
        let mut best = (u0, v0);
        let mut nearest_sq = f64::INFINITY;
        for &(pt, u, v) in &self.grid {
            let d2 = dist_sq(pt, p);
            if d2 < nearest_sq {
                nearest_sq = d2;
                best = (u, v);
            }
        }
        let mut span = self.initial_span;
        let mut u_vals = [(0.0, 0usize, [0.0f64; 16]); 21];
        let mut v_vals = [(0.0, 0usize, [0.0f64; 16]); 21];
        for _ in 0..12 {
            for k in 0..21usize {
                let off = f64::from(k as i32 - 10) / 10.0;
                let u = (best.0 + span.0 * off).clamp(u0, u1);
                let mut bu = [0.0; 16];
                let su = basis_span_into(self.ku, self.du, n_ctrl_u, u, &mut bu);
                u_vals[k] = (u, su, bu);
                let v = (best.1 + span.1 * off).clamp(v0, v1);
                let mut bv = [0.0; 16];
                let sv = basis_span_into(self.kv, self.dv, n_ctrl_v, v, &mut bv);
                v_vals[k] = (v, sv, bv);
            }
            let mut found = (f64::INFINITY, best);
            for &(u, su, ref bu) in &u_vals {
                let bu = &bu[..=self.du];
                for &(v, sv, ref bv) in &v_vals {
                    let pt = Self::eval_from_basis(&self.hom, self.du, self.dv, su, bu, sv, &bv[..=self.dv]);
                    let d2 = dist_sq(pt, p);
                    if d2 < found.0 {
                        found = (d2, (u, v));
                    }
                }
            }
            best = found.1;
            span = (span.0 / 4.0, span.1 / 4.0);
        }
        best
    }

    fn normal(&self, u: f64, v: f64) -> [f64; 3] {
        let ([u0, u1], [v0, v1]) = self.range();
        let (hu, hv) = ((u1 - u0) * 1e-5, (v1 - v0) * 1e-5);
        let su = sub(self.at((u + hu).min(u1), v), self.at((u - hu).max(u0), v));
        let sv = sub(self.at(u, (v + hv).min(v1)), self.at(u, (v - hv).max(v0)));
        cross(su, sv)
    }
}

/// A closed spline outline extruded 15 mm: its side is one B-spline patch round the whole outline
/// (one knot span per piece of the outline), closed by a straight seam. Every mesh
/// vertex of such a face lies on its patch, and the patch's normal points the way the face's
/// triangles do (out of the material).
#[test]
fn free_form_faces_are_nurbs_patches_their_mesh_lies_on() {
    let bytes = include_bytes!("../fixtures/spline-extrude.json");
    let s = open(bytes).unwrap().snapshot(&Options::default().with_tolerance(Tolerance::Absolute(0.01))).unwrap();
    let b = &s.bodies[0];
    let mut patches = 0;
    for f in &b.faces {
        let Surface::Nurbs { u: Knots { degree: du, knots: ku, .. }, v: Knots { degree: dv, knots: kv, .. }, net } = &f.surface else { continue };
        patches += 1;
        let patch = Patch::new(*du as usize, *dv as usize, ku, kv, net);
        let verts: Vec<[f64; 3]> = f.mesh_vertices().into_iter().map(|v| at(b, v)).collect();
        let tris: Vec<([f64; 3], [f64; 3], [f64; 3])> =
            b.triangles().filter(|(on, _)| on.index == f.index).map(|(_, [Point(a), Point(c), Point(d)])| (a, c, d)).collect();
        let workers = std::thread::available_parallelism().map_or(1, usize::from).min(8).max(1);
        let next_v = std::sync::atomic::AtomicUsize::new(0);
        let next_t = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let patch = &patch;
                    let verts = &verts;
                    let tris = &tris;
                    let next_v = &next_v;
                    let next_t = &next_t;
                    let name = f.name.as_str();
                    std::thread::Builder::new()
                        .stack_size(4 * 1024 * 1024)
                        .spawn_scoped(scope, move || {
                            loop {
                                let i = next_v.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some(&p) = verts.get(i) else { break };
                                let (u, w) = patch.nearest(p);
                                assert!(dist(patch.at(u, w), p) < 1e-6, "{name}: a vertex is {} off its patch", dist(patch.at(u, w), p));
                            }
                            loop {
                                let i = next_t.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some(&(a, c, d)) = tris.get(i) else { break };
                                let centre = [(a[0] + c[0] + d[0]) / 3.0, (a[1] + c[1] + d[1]) / 3.0, (a[2] + c[2] + d[2]) / 3.0];
                                let (u, w) = patch.nearest(centre);
                                assert!(dot(patch.normal(u, w), cross(sub(c, a), sub(d, a))) > 0.0, "{name}: the patch faces into the material");
                            }
                        })
                        .expect("spawn nurbs patch check worker")
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
        });
    }
    assert_eq!(patches, 1, "{:?}", b.faces.iter().map(|f| (&f.name, &f.surface)).collect::<Vec<_>>());
    // The outlines and the seam are B-splines in the record (the seam a straight one): no line
    // or circle.
    assert_eq!(b.edges.iter().filter(|e| matches!(e.curve, Curve::Other)).count(), 3);
    assert!(b.edges.iter().all(|e| !e.path.is_empty()), "every edge is traced");
}
