//! Distances and areas between picked points.
//!
//! Picked positions are scene-relative `f32`, which keeps ~0.03 mm precision
//! within a tile (see [`crate::cloud`]). The arithmetic here runs in `f64`, so
//! summing many segments or squaring coordinates adds no error of its own.
//!
//! A distance measurement is an open path through the picked points:
//!
//! ```text
//!        p2                3D length         Σ |p(i+1) - p(i)|
//!       /  \               horizontal        Σ |(p(i+1) - p(i)).xy|
//!     p1    p3             height change     p_last.z - p_first.z
//! ```
//!
//! An area measurement closes the path into a polygon. Its vector area
//! (Newell's method) is half the sum of the cross products of consecutive
//! vertices:
//!
//! ```text
//! A = ½ Σ p(i) × p(i+1)       (indices wrap around: p(n) = p(0))
//! ```
//!
//! `|A|` is the polygon's surface area when it is flat, at any tilt: a sloped
//! roof measures its real surface, not its footprint. `|A.z|` is the area of
//! its shadow on the ground, the horizontal area that maps use; for points in
//! a plane it equals the shoelace formula. A polygon that isn't flat has no
//! single surface; `|A|` is then the area of its projection on the plane it
//! leans along most.

use glam::{DVec3, Vec3};

/// What a click in the view does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    /// Shows the attributes of the clicked point.
    Inspect,
    /// Adds the clicked point to an open path.
    Distance,
    /// Adds the clicked point to a closed polygon.
    Area,
}

/// Lengths along an open path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathStats {
    /// Sum of the straight segments between consecutive points, in metres.
    pub length: f64,
    /// The same, ignoring height: as measured on a map.
    pub horizontal: f64,
    /// Height of the last point minus the first, in metres.
    pub rise: f64,
}

/// Areas of a closed polygon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaStats {
    /// Surface area for a flat polygon at any tilt, in square metres.
    pub surface: f64,
    /// Area projected onto the horizontal plane, in square metres.
    pub horizontal: f64,
    /// Length around the polygon, closing segment included, in metres.
    pub perimeter: f64,
}

/// Lengths along `points` in order. Zero for fewer than two points.
pub fn path_stats(points: &[Vec3]) -> PathStats {
    let points: Vec<DVec3> = points.iter().map(|point| point.as_dvec3()).collect();
    let mut stats = PathStats {
        length: 0.0,
        horizontal: 0.0,
        rise: 0.0,
    };

    for pair in points.windows(2) {
        let step = pair[1] - pair[0];
        stats.length += step.length();
        stats.horizontal += step.truncate().length();
    }
    if let (Some(first), Some(last)) = (points.first(), points.last()) {
        stats.rise = last.z - first.z;
    }

    stats
}

/// The length of each segment of the path through `points`, in metres.
pub fn segment_lengths(points: &[Vec3]) -> Vec<f64> {
    points
        .windows(2)
        .map(|pair| pair[0].as_dvec3().distance(pair[1].as_dvec3()))
        .collect()
}

/// Areas of the polygon through `points`, closed back to the first. `None` for
/// fewer than three points, which enclose nothing.
pub fn polygon_stats(points: &[Vec3]) -> Option<AreaStats> {
    if points.len() < 3 {
        return None;
    }

    // Relative to the first vertex: the cross products then involve small
    // numbers, and the result doesn't depend on where the origin is.
    let first = points[0].as_dvec3();
    let local: Vec<DVec3> = points
        .iter()
        .map(|point| point.as_dvec3() - first)
        .collect();

    let mut vector_area = DVec3::ZERO;
    let mut perimeter = 0.0;
    for (index, &current) in local.iter().enumerate() {
        let next = local[(index + 1) % local.len()];
        vector_area += current.cross(next);
        perimeter += current.distance(next);
    }
    let vector_area = vector_area * 0.5;

    Some(AreaStats {
        surface: vector_area.length(),
        horizontal: vector_area.z.abs(),
        perimeter,
    })
}

/// The average of `points`, where a polygon's area label goes. `None` if empty.
pub fn centroid(points: &[Vec3]) -> Option<Vec3> {
    if points.is_empty() {
        return None;
    }
    Some(points.iter().sum::<Vec3>() / points.len() as f32)
}

/// A length for display: centimetres in metres up to a kilometre, then kilometres.
pub fn format_length(metres: f64) -> String {
    if metres.abs() < 1000.0 {
        format!("{metres:.2} m")
    } else {
        format!("{:.3} km", metres / 1000.0)
    }
}

/// An area for display: square metres up to a hectare (100 × 100 m), then hectares.
pub fn format_area(square_metres: f64) -> String {
    if square_metres < 10_000.0 {
        format!("{square_metres:.1} m²")
    } else {
        format!("{:.2} ha", square_metres / 10_000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_and_areas_switch_units_when_large() {
        assert_eq!(format_length(12.345), "12.35 m");
        assert_eq!(format_length(-3.0), "-3.00 m");
        assert_eq!(format_length(1234.5), "1.234 km");
        assert_eq!(format_area(250.0), "250.0 m²");
        assert_eq!(format_area(25_000.0), "2.50 ha");
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn a_path_sums_its_segments() {
        // A 3-4-5 triangle in the plane, then 12 m straight up.
        let points = [
            Vec3::ZERO,
            Vec3::new(3.0, 4.0, 0.0),
            Vec3::new(3.0, 4.0, 12.0),
        ];

        let stats = path_stats(&points);

        assert!(close(stats.length, 5.0 + 12.0));
        assert!(close(stats.horizontal, 5.0));
        assert!(close(stats.rise, 12.0));
        assert_eq!(segment_lengths(&points), vec![5.0, 12.0]);
    }

    #[test]
    fn a_slope_is_longer_than_its_map_distance() {
        let points = [Vec3::new(0.0, 0.0, 10.0), Vec3::new(4.0, 0.0, 7.0)];

        let stats = path_stats(&points);

        assert!(close(stats.length, 5.0));
        assert!(close(stats.horizontal, 4.0));
        assert!(close(stats.rise, -3.0));
    }

    #[test]
    fn short_paths_measure_zero() {
        let zero = PathStats {
            length: 0.0,
            horizontal: 0.0,
            rise: 0.0,
        };

        assert_eq!(path_stats(&[]), zero);
        assert_eq!(path_stats(&[Vec3::ONE]), zero);
        assert!(segment_lengths(&[Vec3::ONE]).is_empty());
    }

    #[test]
    fn a_flat_square_has_equal_surface_and_horizontal_area() {
        let square = [
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(10.0, 0.0, 5.0),
            Vec3::new(10.0, 10.0, 5.0),
            Vec3::new(0.0, 10.0, 5.0),
        ];

        let stats = polygon_stats(&square).expect("a polygon");

        assert!(close(stats.surface, 100.0));
        assert!(close(stats.horizontal, 100.0));
        assert!(close(stats.perimeter, 40.0));
    }

    #[test]
    fn winding_order_does_not_change_the_area() {
        let triangle = [
            Vec3::ZERO,
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(0.0, 3.0, 0.0),
        ];
        let mut reversed = triangle;
        reversed.reverse();

        let forward = polygon_stats(&triangle).expect("a polygon");
        let backward = polygon_stats(&reversed).expect("a polygon");

        assert!(close(forward.horizontal, 6.0));
        assert!(close(backward.horizontal, 6.0));
        assert!(close(forward.perimeter, 12.0));
    }

    #[test]
    fn a_sloped_roof_measures_its_surface_and_its_footprint() {
        // A 10 × 10 m footprint rising 10 m across x: a 45º roof.
        let roof = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 10.0),
            Vec3::new(10.0, 10.0, 10.0),
            Vec3::new(0.0, 10.0, 0.0),
        ];

        let stats = polygon_stats(&roof).expect("a polygon");

        assert!(close(stats.horizontal, 100.0));
        assert!(close(stats.surface, 100.0 * 2f64.sqrt()));
    }

    #[test]
    fn a_vertical_wall_has_no_footprint() {
        let wall = [
            Vec3::ZERO,
            Vec3::new(6.0, 0.0, 0.0),
            Vec3::new(6.0, 0.0, 3.0),
            Vec3::new(0.0, 0.0, 3.0),
        ];

        let stats = polygon_stats(&wall).expect("a polygon");

        assert!(close(stats.surface, 18.0));
        assert!(close(stats.horizontal, 0.0));
    }

    #[test]
    fn the_area_does_not_depend_on_where_the_polygon_is() {
        let square = [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 1.0, 0.0), Vec3::Y];
        let far = square.map(|point| point + Vec3::new(400.0, -300.0, 650.0));

        let near = polygon_stats(&square).expect("a polygon");
        let far = polygon_stats(&far).expect("a polygon");

        assert!(close(near.horizontal, 1.0));
        assert!((far.horizontal - 1.0).abs() < 1e-4);
    }

    #[test]
    fn fewer_than_three_points_enclose_nothing() {
        assert_eq!(polygon_stats(&[]), None);
        assert_eq!(polygon_stats(&[Vec3::ZERO, Vec3::X]), None);
    }

    #[test]
    fn the_centroid_is_the_average() {
        let points = [Vec3::ZERO, Vec3::new(2.0, 4.0, 6.0)];

        assert_eq!(centroid(&points), Some(Vec3::new(1.0, 2.0, 3.0)));
        assert_eq!(centroid(&[]), None);
    }
}
