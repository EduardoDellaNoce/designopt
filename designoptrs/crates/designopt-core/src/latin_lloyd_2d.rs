//! Incremental planar Delaunay construction with exact-sign fallbacks and checked finite vertices.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use super::{
    Array1, ArrayView2, LloydOptions, LloydTermination, Meter, Operation, circumcenter, coincident,
    sphere_position,
};

type Failure = (LloydTermination, String);
type GeometryResult<T> = std::result::Result<T, Failure>;
type Edge = (usize, usize);

/// Explain a topology or floating-point failure without certifying a partial tessellation.
fn numerical(detail: impl Into<String>) -> Failure {
    (LloydTermination::NumericalGeometry, detail.into())
}

/// Reserve one actual orientation or empty-circle topology predicate before executing it.
fn topology(meter: &mut Meter) -> GeometryResult<()> {
    if meter.charge(Operation::Triangulation) {
        Ok(())
    } else {
        Err((
            LloydTermination::MaximumGeometryWork,
            "The planar triangulation reached the geometry-work cap".into(),
        ))
    }
}

/// Represent an undirected edge with a deterministic increasing index pair.
fn edge(a: usize, b: usize) -> Edge {
    if a < b { (a, b) } else { (b, a) }
}

/// Store counterclockwise triangles and their one- or two-sided edge incidence.
/// `last` is the most recently created triangle, the start of the next point-location walk.
#[derive(Default)]
struct Mesh {
    triangles: Vec<Option<[usize; 3]>>,
    free: Vec<usize>,
    edges: BTreeMap<Edge, Vec<usize>>,
    last: Option<usize>,
}

/// Result of locating a new site in the current triangulation.
enum Location {
    /// A live triangle contains the site, with the one edge that passes through it, if any.
    Inside(usize, Option<Edge>),
    /// The site lies strictly outside a hull edge, so it is outside the convex triangulated region.
    Outside,
}

impl Mesh {
    /// Add one nondegenerate triangle and update exact index incidence.
    fn add(
        &mut self,
        mut triangle: [usize; 3],
        sites: ArrayView2<'_, f64>,
        meter: &mut Meter,
    ) -> GeometryResult<usize> {
        match orientation(sites, triangle, meter)? {
            0 => {
                return Err(numerical(
                    "A planar insertion would create a zero-area triangle",
                ));
            }
            -1 => triangle.swap(1, 2),
            _ => {}
        }
        let index = if let Some(index) = self.free.pop() {
            self.triangles[index] = Some(triangle);
            index
        } else {
            self.triangles.push(Some(triangle));
            self.triangles.len() - 1
        };
        for k in 0..3 {
            let adjacent = self
                .edges
                .entry(edge(triangle[k], triangle[(k + 1) % 3]))
                .or_default();
            if adjacent.len() >= 2 {
                return Err(numerical(
                    "A planar edge would have more than two adjacent triangles",
                ));
            }
            adjacent.push(index);
        }
        self.last = Some(index);
        Ok(index)
    }

    /// Remove a live triangle and its edge references, making its storage reusable.
    fn remove(&mut self, index: usize) -> GeometryResult<[usize; 3]> {
        let triangle = self.triangles[index]
            .take()
            .ok_or_else(|| numerical("A planar triangle reference was not live"))?;
        self.free.push(index);
        for k in 0..3 {
            let key = edge(triangle[k], triangle[(k + 1) % 3]);
            let adjacent = self
                .edges
                .get_mut(&key)
                .ok_or_else(|| numerical("A planar triangle lost its edge incidence"))?;
            let location = adjacent
                .iter()
                .position(|&x| x == index)
                .ok_or_else(|| numerical("A planar edge lost its triangle reference"))?;
            adjacent.remove(location);
            if adjacent.is_empty() {
                self.edges.remove(&key);
            }
        }
        Ok(triangle)
    }

    /// Return the third vertex of a triangle incident to an undirected edge.
    fn opposite(&self, index: usize, key: Edge) -> GeometryResult<usize> {
        self.triangles[index]
            .and_then(|triangle| triangle.into_iter().find(|&x| x != key.0 && x != key.1))
            .ok_or_else(|| numerical("A planar edge has invalid opposite-vertex incidence"))
    }

    /// Certify a connected triangulated disk and its convex hull before accepting finite vertices.
    /// Check every unique site, directed edge incidence, Euler's count, and hull half-planes.
    fn certify(
        &self,
        unique: &[usize],
        sites: ArrayView2<'_, f64>,
        meter: &mut Meter,
    ) -> GeometryResult<()> {
        let faces = self.triangles.iter().filter(|x| x.is_some()).count();
        if unique.len().checked_add(faces) != self.edges.len().checked_add(1) {
            return Err(numerical(
                "The planar triangulation failed its disk Euler count",
            ));
        }
        let mut used = vec![false; sites.nrows()];
        for triangle in self.triangles.iter().flatten() {
            for &site in triangle {
                used[site] = true;
            }
        }
        if unique.iter().any(|&site| !used[site]) {
            return Err(numerical(
                "A distinct planar site was absent from the completed mesh",
            ));
        }
        let mut boundary = BTreeMap::new();
        for (&key, adjacent) in &self.edges {
            let triangle = self.triangles[adjacent[0]]
                .ok_or_else(|| numerical("A final planar edge had a removed incident face"))?;
            let (a, b) = (0..3)
                .find_map(|k| {
                    (edge(triangle[k], triangle[(k + 1) % 3]) == key)
                        .then_some((triangle[k], triangle[(k + 1) % 3]))
                })
                .ok_or_else(|| {
                    numerical("A final planar edge had inconsistent directed incidence")
                })?;
            if adjacent.len() == 1 {
                if boundary.insert(a, b).is_some() {
                    return Err(numerical(
                        "The planar hull had more than one outgoing edge at a site",
                    ));
                }
                for site in 0..sites.nrows() {
                    if orientation(sites, [a, b, site], meter)? < 0 {
                        return Err(numerical(
                            "The planar hull did not contain every geometry site",
                        ));
                    }
                }
            } else if adjacent.len() == 2 {
                let third = self.opposite(adjacent[1], key)?;
                if orientation(sites, [a, b, third], meter)? >= 0 {
                    return Err(numerical(
                        "Two planar faces occupied the same side of a shared edge",
                    ));
                }
            } else {
                return Err(numerical(
                    "A final planar edge did not have one or two incident faces",
                ));
            }
        }
        let Some((&start, _)) = boundary.first_key_value() else {
            return Err(numerical("The planar mesh had no hull cycle"));
        };
        let mut current = start;
        for step in 0..boundary.len() {
            current = *boundary
                .get(&current)
                .ok_or_else(|| numerical("The planar hull cycle had an open endpoint"))?;
            if current == start && step + 1 != boundary.len() {
                return Err(numerical(
                    "The planar hull had multiple disconnected cycles",
                ));
            }
        }
        if current != start {
            return Err(numerical("The planar hull did not form one closed cycle"));
        }
        Ok(())
    }

    /// Test whether a site lies inside or on one live triangle, charging one predicate per tested edge.
    /// Return the first edge, in vertex order, with the site strictly on its outer side, or None when the
    /// triangle contains the site. A contained site also reports the one edge through it, if any.
    /// Two zero orientations mean the site coincides with a vertex, which distinct sites cannot do.
    fn edge_test(
        triangle: [usize; 3],
        point: usize,
        sites: ArrayView2<'_, f64>,
        meter: &mut Meter,
    ) -> GeometryResult<(Option<Edge>, Option<Edge>)> {
        let mut zero = None;
        for k in 0..3 {
            let key = edge(triangle[k], triangle[(k + 1) % 3]);
            let sign = orientation(sites, [triangle[k], triangle[(k + 1) % 3], point], meter)?;
            if sign < 0 {
                return Ok((Some(key), zero));
            }
            if sign == 0 {
                if zero.is_some() {
                    return Err(numerical(
                        "A distinct site was indistinguishable from a mesh vertex",
                    ));
                }
                zero = Some(key);
            }
        }
        Ok((None, zero))
    }

    /// Locate a distinct site by walking from the last created triangle toward it.
    ///
    /// Each step tests the current triangle's edges and crosses the first edge that has the site on its
    /// outer side. This visibility walk ends in a Delaunay triangulation, where it costs about the
    /// square root of the triangle count for well-spread sites. A hull edge with the site outside proves
    /// that the site is outside the convex triangulated region.
    /// A walk longer than the triangle count falls back to scanning every triangle in storage order.
    /// Both methods find a triangle that contains the site, and the split depends only on the site's
    /// containing face or edge, so the resulting mesh is the same. Only the predicate count changes.
    fn locate(
        &self,
        point: usize,
        sites: ArrayView2<'_, f64>,
        meter: &mut Meter,
    ) -> GeometryResult<Location> {
        if let Some(mut index) = self.last {
            for _ in 0..=self.triangles.len() {
                let Some(triangle) = self.triangles[index] else {
                    break;
                };
                let (crossed, zero) = Self::edge_test(triangle, point, sites, meter)?;
                let Some(key) = crossed else {
                    return Ok(Location::Inside(index, zero));
                };
                match self.edges[&key].iter().find(|&&other| other != index) {
                    Some(&next) => index = next,
                    None => return Ok(Location::Outside),
                }
            }
        }
        for (index, triangle) in self.triangles.iter().enumerate() {
            let Some(triangle) = triangle else {
                continue;
            };
            if let (None, zero) = Self::edge_test(*triangle, point, sites, meter)? {
                return Ok(Location::Inside(index, zero));
            }
        }
        Ok(Location::Outside)
    }

    /// Insert a distinct site by splitting its containing face/edge or extending the visible hull.
    fn insert(
        &mut self,
        point: usize,
        sites: ArrayView2<'_, f64>,
        meter: &mut Meter,
    ) -> GeometryResult<()> {
        let containing = match self.locate(point, sites, meter)? {
            Location::Inside(index, zero) => Some((index, zero)),
            Location::Outside => None,
        };
        let mut new_triangles = Vec::new();
        if let Some((index, zero)) = containing {
            if let Some(key) = zero {
                let adjacent = self.edges[&key].clone();
                for index in adjacent {
                    let third = self.opposite(index, key)?;
                    self.remove(index)?;
                    new_triangles.push(self.add([key.0, point, third], sites, meter)?);
                    new_triangles.push(self.add([point, key.1, third], sites, meter)?);
                }
            } else {
                let [a, b, c] = self.remove(index)?;
                new_triangles.push(self.add([a, b, point], sites, meter)?);
                new_triangles.push(self.add([b, c, point], sites, meter)?);
                new_triangles.push(self.add([c, a, point], sites, meter)?);
            }
        } else {
            let mut visible = Vec::new();
            for (&key, adjacent) in &self.edges {
                if adjacent.len() != 1 {
                    continue;
                }
                let triangle = self.triangles[adjacent[0]]
                    .ok_or_else(|| numerical("A hull edge referenced a removed face"))?;
                let (a, b) = (0..3)
                    .find_map(|k| {
                        (edge(triangle[k], triangle[(k + 1) % 3]) == key)
                            .then_some((triangle[k], triangle[(k + 1) % 3]))
                    })
                    .ok_or_else(|| numerical("A hull edge had inconsistent orientation"))?;
                if orientation(sites, [a, b, point], meter)? < 0 {
                    visible.push((a, b));
                }
            }
            if visible.is_empty() {
                return Err(numerical(
                    "A site was outside every face but had no visible hull edge",
                ));
            }
            for (a, b) in visible {
                new_triangles.push(self.add([b, a, point], sites, meter)?);
            }
        }
        let mut queue = Vec::new();
        for index in new_triangles {
            let triangle =
                self.triangles[index].ok_or_else(|| numerical("A new planar face was not live"))?;
            let other: Vec<usize> = triangle.into_iter().filter(|&x| x != point).collect();
            queue.push(edge(other[0], other[1]));
        }
        self.legalize(point, queue, sites, meter)
    }

    /// Flip strictly illegal edges opposite the inserted site until its local Delaunay cavity is legal.
    fn legalize(
        &mut self,
        point: usize,
        mut queue: Vec<Edge>,
        sites: ArrayView2<'_, f64>,
        meter: &mut Meter,
    ) -> GeometryResult<()> {
        while let Some(key) = queue.pop() {
            let Some(adjacent) = self.edges.get(&key) else {
                continue;
            };
            if adjacent.len() != 2 || key.0 == point || key.1 == point {
                continue;
            }
            let indices = [adjacent[0], adjacent[1]];
            let first = self.opposite(indices[0], key)?;
            let second = self.opposite(indices[1], key)?;
            let (point_face, other_face, other) = if first == point {
                (indices[0], indices[1], second)
            } else if second == point {
                (indices[1], indices[0], first)
            } else {
                continue;
            };
            let triangle = self.triangles[point_face]
                .ok_or_else(|| numerical("An edge legality check referenced a removed face"))?;
            if incircle(sites, triangle, other, meter)? <= 0 {
                continue;
            }
            let one = orientation(sites, [point, other, key.0], meter)?;
            let two = orientation(sites, [point, other, key.1], meter)?;
            if one == 0 || two == 0 || one == two {
                return Err(numerical(
                    "An illegal edge did not define a certifiable convex flip",
                ));
            }
            self.remove(point_face)?;
            self.remove(other_face)?;
            self.add([point, other, key.0], sites, meter)?;
            self.add([other, point, key.1], sites, meter)?;
            queue.push(edge(other, key.0));
            queue.push(edge(other, key.1));
        }
        Ok(())
    }
}

/// Construct actual planar finite vertices and all-site cell incidence under the common work cap.
pub(super) fn finite_vertices(
    sites: ArrayView2<'_, f64>,
    options: &LloydOptions,
    meter: &mut Meter,
    vertices: &mut Vec<Array1<f64>>,
    incidence: &mut Vec<Vec<usize>>,
    cells: &mut [Vec<usize>],
) -> GeometryResult<()> {
    let mut unique = Vec::new();
    let mut seen = BTreeMap::new();
    for i in 0..sites.nrows() {
        let key = [
            if sites[(i, 0)] == 0.0 {
                0
            } else {
                sites[(i, 0)].to_bits()
            },
            if sites[(i, 1)] == 0.0 {
                0
            } else {
                sites[(i, 1)].to_bits()
            },
        ];
        if seen.insert(key, i).is_none() {
            unique.push(i);
        }
    }
    if unique.len() < 3 {
        return Err((
            LloydTermination::DegenerateGeometry,
            "Fewer than three distinct planar sites exist".into(),
        ));
    }
    let mut seed = None;
    for &third in &unique[2..] {
        if orientation(sites, [unique[0], unique[1], third], meter)? != 0 {
            seed = Some(third);
            break;
        }
    }
    let Some(third) = seed else {
        return Err((
            LloydTermination::DegenerateGeometry,
            "All planar sites are collinear".into(),
        ));
    };
    let initial = [unique[0], unique[1], third];
    let mut mesh = Mesh::default();
    mesh.add(initial, sites, meter)?;
    for &point in &unique {
        if !initial.contains(&point) {
            mesh.insert(point, sites, meter)?;
        }
    }
    mesh.certify(&unique, sites, meter)?;
    let mut by_incidence: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    let mut triangle_vertex = vec![None; mesh.triangles.len()];
    for (index, triangle) in mesh.triangles.iter().enumerate() {
        let Some(triangle) = triangle else {
            continue;
        };
        if !meter.charge(Operation::Simplex) {
            return Err((
                LloydTermination::MaximumGeometryWork,
                "Planar circumcenter construction reached the geometry-work cap".into(),
            ));
        }
        let center = circumcenter(sites, triangle, options)
            .map_err(numerical)?
            .ok_or_else(|| {
                numerical("A certified planar face had a singular circumcenter system")
            })?;
        let relative = &center - &sites.row(triangle[0]);
        let mut incident = Vec::new();
        for i in 0..sites.nrows() {
            if !meter.charge(Operation::Site) {
                return Err((
                    LloydTermination::MaximumGeometryWork,
                    "Planar all-site vertex verification reached the geometry-work cap".into(),
                ));
            }
            if triangle.contains(&i) {
                incident.push(i);
                continue;
            }
            match sphere_position(
                sites.row(i),
                sites.row(triangle[0]),
                relative.view(),
                options.geometry_tolerance,
            ) {
                Some(-1) => {
                    return Err(numerical(
                        "A constructed planar vertex failed its all-site empty-sphere check",
                    ));
                }
                Some(0) => incident.push(i),
                Some(_) => {}
                None => {
                    return Err(numerical(
                        "A planar empty-sphere predicate lost representable relative coordinates",
                    ));
                }
            }
        }
        let vertex = if let Some(&existing) = by_incidence.get(&incident) {
            if !meter.charge(Operation::Vertex) {
                return Err((
                    LloydTermination::MaximumGeometryWork,
                    "Planar coincident-vertex verification reached the geometry-work cap".into(),
                ));
            }
            if !coincident(
                vertices[existing].view(),
                center.view(),
                options.geometry_tolerance,
            ) {
                return Err(numerical(
                    "Planar vertices with identical site incidence had inconsistent coordinates",
                ));
            }
            existing
        } else {
            if vertices.len() >= options.maximum_vertices {
                return Err((
                    LloydTermination::MaximumVertices,
                    "The planar finite-vertex storage cap was reached".into(),
                ));
            }
            let vertex = vertices.len();
            for &site in &incident {
                if site < cells.len() {
                    cells[site].push(vertex);
                }
            }
            by_incidence.insert(incident.clone(), vertex);
            vertices.push(center);
            incidence.push(incident);
            meter.work.vertices += 1;
            vertex
        };
        triangle_vertex[index] = Some(vertex);
    }
    for adjacent in mesh.edges.values() {
        if adjacent.len() != 2 {
            continue;
        }
        let (Some(a), Some(b)) = (triangle_vertex[adjacent[0]], triangle_vertex[adjacent[1]])
        else {
            return Err(numerical(
                "A final planar edge lost its finite-vertex mapping",
            ));
        };
        if a == b {
            continue;
        }
        if !meter.charge(Operation::Vertex) {
            return Err((
                LloydTermination::MaximumGeometryWork,
                "Planar adjacent-vertex verification reached the geometry-work cap".into(),
            ));
        }
        if coincident(
            vertices[a].view(),
            vertices[b].view(),
            options.geometry_tolerance,
        ) {
            return Err(numerical(
                "Near-coincident planar vertices had inconsistent cell incidence",
            ));
        }
    }
    Ok(())
}

/// Determine orientation with a rounding-error filter and an exact floating-expansion fallback.
/// Expansion arithmetic preserves the sign of represented binary coordinates; unsafe exponent ranges fail explicitly.
fn orientation(
    sites: ArrayView2<'_, f64>,
    indices: [usize; 3],
    meter: &mut Meter,
) -> GeometryResult<i8> {
    topology(meter)?;
    let [a, b, c] = indices;
    let (ax, ay, bx, by) = (
        sites[(b, 0)] - sites[(a, 0)],
        sites[(b, 1)] - sites[(a, 1)],
        sites[(c, 0)] - sites[(a, 0)],
        sites[(c, 1)] - sites[(a, 1)],
    );
    let one = ax * by;
    let two = ay * bx;
    let determinant = one - two;
    let permanent = one.abs() + two.abs();
    if permanent > 1e-200 && determinant.abs() > 8.0 * f64::EPSILON * permanent {
        return Ok(if determinant > 0.0 { 1 } else { -1 });
    }
    let ax = difference(sites[(b, 0)], sites[(a, 0)]);
    let ay = difference(sites[(b, 1)], sites[(a, 1)]);
    let bx = difference(sites[(c, 0)], sites[(a, 0)]);
    let by = difference(sites[(c, 1)], sites[(a, 1)]);
    Ok(sign(&subtract(&multiply(&ax, &by)?, &multiply(&ay, &bx)?)))
}

/// Test whether a site is inside the circle of a counterclockwise triangle using reliable predicate signs.
/// Exact cocircular inputs return zero. A numerical geometry tolerance never chooses an edge flip.
fn incircle(
    sites: ArrayView2<'_, f64>,
    triangle: [usize; 3],
    point: usize,
    meter: &mut Meter,
) -> GeometryResult<i8> {
    topology(meter)?;
    let [a, b, c] = triangle;
    let x = [
        sites[(a, 0)] - sites[(point, 0)],
        sites[(b, 0)] - sites[(point, 0)],
        sites[(c, 0)] - sites[(point, 0)],
    ];
    let y = [
        sites[(a, 1)] - sites[(point, 1)],
        sites[(b, 1)] - sites[(point, 1)],
        sites[(c, 1)] - sites[(point, 1)],
    ];
    let lift = [
        x[0] * x[0] + y[0] * y[0],
        x[1] * x[1] + y[1] * y[1],
        x[2] * x[2] + y[2] * y[2],
    ];
    let determinants = [
        x[1] * y[2] - y[1] * x[2],
        x[2] * y[0] - y[2] * x[0],
        x[0] * y[1] - y[0] * x[1],
    ];
    let determinant = (0..3).map(|i| lift[i] * determinants[i]).sum::<f64>();
    let permanent = lift[0] * (x[1] * y[2]).abs()
        + lift[0] * (y[1] * x[2]).abs()
        + lift[1] * (x[2] * y[0]).abs()
        + lift[1] * (y[2] * x[0]).abs()
        + lift[2] * (x[0] * y[1]).abs()
        + lift[2] * (y[0] * x[1]).abs();
    if permanent > 1e-200 && determinant.abs() > 64.0 * f64::EPSILON * permanent {
        return Ok(if determinant > 0.0 { 1 } else { -1 });
    }
    let x: Vec<Vec<f64>> = triangle
        .iter()
        .map(|&i| difference(sites[(i, 0)], sites[(point, 0)]))
        .collect();
    let y: Vec<Vec<f64>> = triangle
        .iter()
        .map(|&i| difference(sites[(i, 1)], sites[(point, 1)]))
        .collect();
    let mut exact = Vec::new();
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let lift = add(&multiply(&x[i], &x[i])?, &multiply(&y[i], &y[i])?);
        let cross = subtract(&multiply(&x[j], &y[k])?, &multiply(&y[j], &x[k])?);
        exact = add(&exact, &multiply(&lift, &cross)?);
    }
    Ok(sign(&exact))
}

/// Store the exact difference of two finite moderate binary coordinates as a nonoverlapping expansion.
fn difference(a: f64, b: f64) -> Vec<f64> {
    let high = a - b;
    let virtual_b = a - high;
    let low = (a - (high + virtual_b)) + (virtual_b - b);
    [low, high].into_iter().filter(|&x| x != 0.0).collect()
}

/// Add one scalar exactly to an ordered nonoverlapping expansion using error-free TwoSum transforms.
fn grow(expansion: &[f64], value: f64) -> Vec<f64> {
    let mut result = Vec::with_capacity(expansion.len() + 1);
    let mut sum = value;
    for &value in expansion {
        let high = sum + value;
        let virtual_value = high - sum;
        let low = (sum - (high - virtual_value)) + (value - virtual_value);
        if low != 0.0 {
            result.push(low);
        }
        sum = high;
    }
    if sum != 0.0 {
        result.push(sum);
    }
    result
}

/// Sum two exact expansions without rounding away their low components.
fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut result = a.to_vec();
    for &value in b {
        result = grow(&result, value);
    }
    result
}

/// Subtract exact expansions by reversing the signs of the second expansion.
fn subtract(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut result = a.to_vec();
    for &value in b {
        result = grow(&result, -value);
    }
    result
}

/// Multiply exact expansions with fused-multiply-add residuals; reject unsafe exponent ranges explicitly.
fn multiply(a: &[f64], b: &[f64]) -> GeometryResult<Vec<f64>> {
    let mut result = Vec::new();
    for &one in a {
        for &two in b {
            if one == 0.0 || two == 0.0 {
                continue;
            }
            let high = one * two;
            if !high.is_finite() || high.abs() < 1e-250 {
                return Err(numerical(
                    "An exact planar predicate exceeded its safe floating-point exponent range",
                ));
            }
            let low = one.mul_add(two, -high);
            if low != 0.0 {
                result = grow(&result, low);
            }
            result = grow(&result, high);
        }
    }
    Ok(result)
}

/// Read the exact sign from the largest nonzero component of a nonoverlapping expansion.
fn sign(expansion: &[f64]) -> i8 {
    expansion
        .last()
        .map_or(0, |&value| if value > 0.0 { 1 } else { -1 })
}
