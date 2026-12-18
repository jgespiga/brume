//! Point picking: which drawn point is under the cursor.
//!
//! Picking runs on the CPU, once per click, over the points of the current
//! level-of-detail selection: what the user sees, never the hidden detail of
//! unselected nodes. Each candidate is projected with the same view-projection
//! matrix the shader uses, and the points within [`PICK_RADIUS`] of the cursor
//! compete; the one nearest the camera wins, as it is the one drawn on top.
//!
//! ```text
//! selected nodes ──> project the node's cube ──> cursor near its screen box?
//!                                                   no │        │ yes
//!                                                 skip node     │
//!                                                               v
//!                              project each point ──> within the radius?
//!                                                               │ yes
//!                                                     keep the nearest to
//!                                                     the camera (smallest w)
//! ```
//!
//! The node test makes picking cheap: a node's points lie inside its cube, so
//! when the cube's projected bounding rectangle, grown by the radius, misses the
//! cursor, none of its points can be hit. Most nodes fail it, and the points
//! actually projected are those of the few nodes under the cursor.
//!
//! A GPU alternative renders point ids into an offscreen target and reads back
//! the pixel under the cursor. It is exact to the pixel, but needs another
//! render target and an asynchronous readback; for one click, the CPU is fast
//! enough and testable without a GPU.

use glam::{Mat4, Vec2, Vec3};

use crate::octree::Octree;

/// How far from the cursor a point may be to be picked, in egui points.
pub const PICK_RADIUS: f32 = 6.0;

/// Where the 3D view is on screen and how it projects, in egui points.
#[derive(Clone, Copy, Debug)]
pub struct ScreenView {
    /// Scene-relative coordinates to clip coordinates, as in the shader.
    pub view_proj: Mat4,
    /// Top-left corner of the view.
    pub rect_min: Vec2,
    pub rect_size: Vec2,
}

/// One tile's octree and the positions its node ranges address.
#[derive(Clone, Copy)]
pub struct TilePoints<'a> {
    pub octree: &'a Octree,
    pub positions: &'a [[f32; 3]],
}

/// The point a click picked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// Index of the point's tile in the scene.
    pub tile: usize,
    /// Index of the point in its tile's (octree-ordered) columns.
    pub index: u32,
    /// Scene-relative position.
    pub position: Vec3,
    /// Distance along the view direction, clip w: smaller is nearer the camera.
    pub view_depth: f32,
    /// Distance from the cursor to the point's projected centre, in egui points.
    pub distance: f32,
}

impl ScreenView {
    /// The screen position and view depth (clip w) of `point`, or `None` if it
    /// lies outside the near and far planes, where the GPU clips it away.
    pub fn project(&self, point: Vec3) -> Option<(Vec2, f32)> {
        let clip = self.view_proj * point.extend(1.0);
        // Same depth range as the frustum in crate::lod: 0 <= z <= w.
        if clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
            return None;
        }

        let ndc = clip.truncate().truncate() / clip.w;
        let screen =
            self.rect_min + Vec2::new(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y) * self.rect_size;
        Some((screen, clip.w))
    }

    /// The screen rectangle covering the cube from `min` with edge `size`, as
    /// `(min, max)`, or `None` if a corner is behind the camera: such a cube can
    /// cover any part of the screen, so it can't be skipped.
    fn cube_rect(&self, min: Vec3, size: f32) -> Option<(Vec2, Vec2)> {
        let mut low = Vec2::splat(f32::INFINITY);
        let mut high = Vec2::splat(f32::NEG_INFINITY);
        for corner in 0..8 {
            let offset = Vec3::new(
                (corner & 1) as f32,
                ((corner >> 1) & 1) as f32,
                ((corner >> 2) & 1) as f32,
            );
            let clip = self.view_proj * (min + offset * size).extend(1.0);
            if clip.w <= 0.0 {
                return None;
            }
            let ndc = clip.truncate().truncate() / clip.w;
            let screen =
                self.rect_min + Vec2::new(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y) * self.rect_size;
            low = low.min(screen);
            high = high.max(screen);
        }
        Some((low, high))
    }
}

/// The point drawn nearest the camera within `radius` of `cursor`, among the
/// nodes in `selected` (node indices per tile, as in
/// [`crate::lod::Selection::per_tile`]). `None` if no drawn point is that close.
pub fn pick(
    tiles: &[TilePoints<'_>],
    selected: &[Vec<u32>],
    view: &ScreenView,
    cursor: Vec2,
    radius: f32,
) -> Option<Hit> {
    let mut best: Option<Hit> = None;

    for (tile_index, (tile, nodes)) in tiles.iter().zip(selected).enumerate() {
        for &node_index in nodes {
            let Some(node) = tile.octree.nodes.get(node_index as usize) else {
                continue;
            };

            // Skip the node if its whole cube projects away from the cursor.
            if let Some((low, high)) = view.cube_rect(node.bounds_min, node.size) {
                let grown_low = low - Vec2::splat(radius);
                let grown_high = high + Vec2::splat(radius);
                if cursor.cmplt(grown_low).any() || cursor.cmpgt(grown_high).any() {
                    continue;
                }
            }

            let start = node.first_point as usize;
            let end = start + node.point_count as usize;
            let Some(positions) = tile.positions.get(start..end) else {
                continue;
            };

            for (offset, &position) in positions.iter().enumerate() {
                let position = Vec3::from(position);
                let Some((screen, view_depth)) = view.project(position) else {
                    continue;
                };
                let distance = screen.distance(cursor);
                if distance > radius {
                    continue;
                }

                // Nearest the camera first; on a tie, nearest the cursor.
                let better = best
                    .is_none_or(|best| (view_depth, distance) < (best.view_depth, best.distance));
                if better {
                    best = Some(Hit {
                        tile: tile_index,
                        index: (start + offset) as u32,
                        position,
                        view_depth,
                        distance,
                    });
                }
            }
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{FOV_Y, OrbitCamera};
    use crate::octree::OctreeParams;

    /// A view of 800 × 600 points at (100, 50), looking down at the origin from
    /// above, so screen positions follow x and y and nearer means higher z.
    fn top_view() -> ScreenView {
        let mut camera = OrbitCamera::fit(Vec3::splat(-50.0), Vec3::splat(50.0), FOV_Y);
        camera.pitch = std::f32::consts::FRAC_PI_2 - 0.05;
        ScreenView {
            view_proj: camera.view_proj(800.0 / 600.0),
            rect_min: Vec2::new(100.0, 50.0),
            rect_size: Vec2::new(800.0, 600.0),
        }
    }

    /// Builds an octree over `positions` and returns it with the reordered
    /// positions, as a loaded tile stores them.
    fn tile(positions: &[[f32; 3]]) -> (Octree, Vec<[f32; 3]>) {
        let params = OctreeParams {
            grid: 4,
            max_leaf_points: 4,
            max_depth: 6,
        };
        let (octree, order) = Octree::build(positions, &params, || false).expect("not cancelled");
        let reordered = crate::octree::permute(positions, &order);
        (octree, reordered)
    }

    /// Every node of `octree`, as a selection that draws all its points.
    fn all_nodes(octree: &Octree) -> Vec<u32> {
        (0..octree.nodes.len() as u32).collect()
    }

    /// A deterministic scatter of points in a 100 m cube around the origin.
    fn scatter(count: usize) -> Vec<[f32; 3]> {
        let mut state = 0x2545_f491_u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as f32 / u32::MAX as f32 * 100.0 - 50.0
        };
        (0..count).map(|_| [next(), next(), next()]).collect()
    }

    #[test]
    fn clicking_on_a_point_picks_it() {
        let (octree, positions) = tile(&scatter(500));
        let view = top_view();
        let tiles = [TilePoints {
            octree: &octree,
            positions: &positions,
        }];
        let target = Vec3::from(positions[123]);
        let (cursor, _) = view.project(target).expect("in view");

        let hit = pick(&tiles, &[all_nodes(&octree)], &view, cursor, 0.5);

        // Another point may lie under the same pixel, but only a nearer one.
        let hit = hit.expect("a point under the cursor");
        assert!(hit.distance <= 0.5);
        assert!(hit.view_depth <= view.project(target).unwrap().1);
        assert_eq!(Vec3::from(positions[hit.index as usize]), hit.position);
    }

    #[test]
    fn the_point_nearest_the_camera_wins() {
        // Two points on the same vertical line: from above, the higher is nearer.
        let (octree, positions) = tile(&[[1.0, 2.0, -10.0], [1.0, 2.0, 10.0]]);
        let view = top_view();
        let tiles = [TilePoints {
            octree: &octree,
            positions: &positions,
        }];
        let (cursor, _) = view.project(Vec3::new(1.0, 2.0, 0.0)).expect("in view");

        let hit = pick(&tiles, &[all_nodes(&octree)], &view, cursor, PICK_RADIUS);

        assert_eq!(hit.map(|hit| hit.position.z), Some(10.0));
    }

    #[test]
    fn clicking_on_empty_space_picks_nothing() {
        let (octree, positions) = tile(&[[0.0, 0.0, 0.0]]);
        let view = top_view();
        let tiles = [TilePoints {
            octree: &octree,
            positions: &positions,
        }];
        let (point, _) = view.project(Vec3::ZERO).expect("in view");

        let cursor = point + Vec2::new(PICK_RADIUS + 1.0, 0.0);
        assert_eq!(
            pick(&tiles, &[all_nodes(&octree)], &view, cursor, PICK_RADIUS),
            None
        );
    }

    #[test]
    fn only_selected_nodes_can_be_picked() {
        let (octree, positions) = tile(&scatter(500));
        let view = top_view();
        let tiles = [TilePoints {
            octree: &octree,
            positions: &positions,
        }];
        // The last point belongs to a deep node; select only the root.
        let last = positions.len() - 1;
        assert!(octree.nodes[0].point_count < positions.len() as u32);
        let (cursor, _) = view.project(Vec3::from(positions[last])).expect("in view");

        let hit = pick(&tiles, &[vec![0]], &view, cursor, 0.5);

        assert!(hit.is_none_or(|hit| hit.index < octree.nodes[0].point_count));
    }

    #[test]
    fn picks_report_their_tile() {
        let (first, first_positions) = tile(&[[-20.0, 0.0, 0.0]]);
        let (second, second_positions) = tile(&[[20.0, 0.0, 0.0]]);
        let view = top_view();
        let tiles = [
            TilePoints {
                octree: &first,
                positions: &first_positions,
            },
            TilePoints {
                octree: &second,
                positions: &second_positions,
            },
        ];
        let selected = [all_nodes(&first), all_nodes(&second)];
        let (cursor, _) = view.project(Vec3::new(20.0, 0.0, 0.0)).expect("in view");

        let hit = pick(&tiles, &selected, &view, cursor, PICK_RADIUS).expect("a hit");

        assert_eq!((hit.tile, hit.index), (1, 0));
    }

    #[test]
    fn points_behind_the_camera_are_ignored() {
        let camera = OrbitCamera::fit(Vec3::splat(-10.0), Vec3::splat(10.0), FOV_Y);
        let view = ScreenView {
            view_proj: camera.view_proj(1.0),
            rect_min: Vec2::ZERO,
            rect_size: Vec2::splat(100.0),
        };
        // Mirrored through the eye, a point behind the camera projects onto the
        // centre of the screen, like the target in front of it.
        let behind = camera.eye() + (camera.eye() - camera.target);

        assert_eq!(view.project(behind), None);
        let (octree, positions) = tile(&[behind.to_array()]);
        let tiles = [TilePoints {
            octree: &octree,
            positions: &positions,
        }];
        assert_eq!(
            pick(&tiles, &[vec![0]], &view, Vec2::splat(50.0), 100.0),
            None
        );
    }

    #[test]
    fn skipping_nodes_never_loses_a_hit() {
        // Brute force over every point must agree with the node-pruned search.
        let (octree, positions) = tile(&scatter(2_000));
        let view = top_view();
        let tiles = [TilePoints {
            octree: &octree,
            positions: &positions,
        }];
        let selected = [all_nodes(&octree)];

        for y in (60..640).step_by(37) {
            for x in (110..890).step_by(41) {
                let cursor = Vec2::new(x as f32, y as f32);
                let brute = positions
                    .iter()
                    .filter_map(|&p| view.project(Vec3::from(p)))
                    .filter(|(screen, _)| screen.distance(cursor) <= PICK_RADIUS)
                    .map(|(_, depth)| depth)
                    .min_by(f32::total_cmp);

                let hit = pick(&tiles, &selected, &view, cursor, PICK_RADIUS);
                assert_eq!(hit.map(|hit| hit.view_depth), brute, "at {cursor}");
            }
        }
    }
}
