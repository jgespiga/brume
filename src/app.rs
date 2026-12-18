//! Application state, background loading and per-frame view selection.
//!
//! [`Brume`] keeps the current [`Scene`] visible while [`PendingLoad`] owns a
//! receiver for the next scene. Header checks run on the UI thread; decoding,
//! octree construction and reports run on the named loader thread.
//!
//! ```text
//! UI thread                                 brume-loader thread
//! LoadPlan -> PendingLoad::start ----------> load_scene
//!                   |                            |
//!                   |<---- mpsc result ----------+
//! poll_pending -----+
//!      |
//!      +-> register all tiles, or append new tiles -> Scene
//!
//! PendingLoad::drop ---- cancel flag ------> batch / node checks
//! progress display <--- progress atomics --- loader
//! ```
//!
//! Dropping [`PendingLoad`] requests cancellation without joining the thread.
//! The old result receiver disappears, so a superseded load cannot replace the
//! scene. [`Brume::extend_scene`] checks shared tile identity before reusing GPU
//! buffers. [`Scene::view_ui`] then selects nodes, merges ranges and schedules a
//! [`PointsCallback`]. Optional wireframes use the egui painter after the points.

use std::{
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::Ordering,
        mpsc::{self, Receiver, TryRecvError},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow};
use eframe::{egui, egui_wgpu};
use glam::{Mat4, Vec2, Vec3};

use crate::{
    camera::{FOV_Y, OrbitCamera, project_to_screen},
    edl::EdlSettings,
    loader::{LoadControl, is_lidar_file},
    lod::{LodParams, Selection, draw_ranges, frustum_corners},
    measure::{
        Tool, centroid, format_area, format_length, path_stats, polygon_stats, segment_lengths,
    },
    octree::{Node, Octree, OctreeParams, OctreeStats},
    perf::FrameTimes,
    pick::{Hit, PICK_RADIUS, ScreenView, TilePoints, pick},
    render::{ColorMode, PixelRect, PointRenderer, PointSizeMode, PointSizing, PointsCallback},
    report::{class_name, depth_color},
    scene::{LoadPlan, LoadedScene, load_scene},
    vnt::{self, VisibleNode},
};

/// Number of recent frames the performance figures are computed over.
const FRAME_WINDOW: usize = 120;

/// Most octree node boxes drawn per frame; past it the finest levels are left out.
const MAX_NODE_BOXES: usize = 5_000;

/// The 12 edges of a cube, as pairs of corner indices. Corner bits: 1 = +x, 2 = +y,
/// 4 = +z, as for octants.
const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// Lines and markers of the measurement overlay.
const MEASURE_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 200, 40);

/// How often the window redraws during a load to update the progress bar and elapsed time.
const LOADING_REFRESH: Duration = Duration::from_millis(50);

/// eframe application with separate displayed and pending scenes.
/// [`Brume::poll_pending`] receives results without blocking the UI.
pub struct Brume {
    /// The cloud on screen, if any. It stays there while another file loads.
    scene: Option<Scene>,
    /// The files being read in the background, if any.
    pending: Option<PendingLoad>,
    /// The last load error, shown until dismissed or until a load succeeds.
    error: Option<String>,
    /// A short informational message, such as "skipped files that aren't LAS/LAZ".
    note: Option<String>,
    /// The device's largest buffer, in bytes: a tile's points must fit in one.
    max_buffer_size: u64,
    /// Controls retained when the user opens another scene.
    view: ViewSettings,
}

/// A loaded scene and the view state that belongs to it.
struct Scene {
    /// Shared tile data and reports prepared by the loader.
    data: LoadedScene,
    /// Current view, preserved when tiles are appended.
    camera: OrbitCamera,
    /// Whether each tile participates in selection, in [`LoadedScene::tiles`] order.
    visible: Vec<bool>,
    /// The selection kept while "Freeze LOD" is on.
    frozen: Option<FrozenLod>,
    /// The last point clicked in the view, if any.
    picked: Option<Hit>,
    /// Scene-relative positions clicked with the Distance or Area tool, in order.
    measurement: Vec<Vec3>,
}

/// A level-of-detail selection kept while the camera moves, with the camera it was
/// made for.
struct FrozenLod {
    /// Captured node indices, reused until the user unfreezes LOD.
    selection: Selection,
    /// Matrix used for the captured selection and its frustum overlay.
    view_proj: Mat4,
}

/// What the last frame's level-of-detail selection drew.
#[derive(Clone, Copy, Default)]
struct LodStats {
    /// Selected samples across all tiles.
    nodes: u32,
    /// Sum of the selected nodes' point counts.
    points: u64,
    /// Merged ranges submitted to the renderer.
    draw_calls: usize,
    /// CPU time of the selection, or `None` when it was frozen.
    select_time: Option<Duration>,
}

/// Files being read, one after another, by a "brume-loader" thread.
///
/// Replacing or clearing [`Brume::pending`] sets [`LoadControl::cancel`]. The
/// loader checks it at batch and octree node boundaries. This does not interrupt
/// work inside a batch or join the thread; the UI drops the result receiver.
struct PendingLoad {
    /// One completed scene or error, transferred by the worker thread.
    receiver: Receiver<Result<LoadedScene>>,
    /// Progress hints and a cooperative stop request shared with the worker.
    control: Arc<LoadControl>,
    /// Points declared in the headers of all the files.
    total: u64,
    /// Files to read, in order.
    paths: Vec<PathBuf>,
    /// Number of tiles in the scene this load adds to, or `None` for a new scene.
    adds_to: Option<usize>,
    /// Start time for the live progress display, including report computation.
    started: Instant,
}

/// What a file button asked for.
#[derive(Clone, Copy)]
enum FileAction {
    /// Pick files for a new scene.
    Open,
    /// Pick files to add to the current scene.
    Add,
}

/// View settings and measurements the user chose, independent of the loaded file,
/// so they survive a reload.
struct ViewSettings {
    /// Fixed or adaptive point size, passed to the shader.
    point_sizing: PointSizing,
    /// Eye-dome lighting, with the radius in egui points (scaled to physical
    /// pixels when the frame is drawn).
    edl: EdlSettings,
    /// Attribute-to-colour mapping chosen by the user.
    color_mode: ColorMode,
    /// What a click in the view does.
    tool: Tool,
    /// Recent intervals between UI calls during continuous repaint.
    frame_times: FrameTimes,
    /// Requests another frame even when no input changes the view.
    continuous_repaint: bool,
    /// The first frame after a measurement starts still spans the idle gap before
    /// it, so it is not recorded.
    skip_next_frame: bool,
    /// Deepest octree level drawn, or `None` for every level, however deep the
    /// scene is. A cap on the level-of-detail selection.
    max_depth: Option<u8>,
    /// Most points drawn per frame, across all tiles.
    point_budget: u64,
    /// Nodes are refined while their sampling cells look bigger than this (px).
    min_cell_px: f32,
    /// Keep the last selection while the camera moves.
    freeze_lod: bool,
    /// Counters for the last view selection and merged ranges.
    lod_stats: LodStats,
    /// Whether to draw the wireframe box of each selected octree node over the points,
    /// and the frozen frustum while "Freeze LOD" is on.
    show_nodes: bool,
    /// Node boxes drawn in the last frame, and whether [`MAX_NODE_BOXES`] cut them.
    nodes_drawn: (usize, bool),
    /// Adapter and driver label shown alongside the measurements.
    gpu_info: String,
    /// Size of the 3D view in physical pixels, from the last frame that drew it.
    viewport_px: Option<[f32; 2]>,
}

impl Brume {
    /// Opens the window, and starts loading `paths` in the background as one scene
    /// if there are any.
    pub fn new(cc: &eframe::CreationContext<'_>, paths: Vec<PathBuf>) -> Option<Self> {
        let render_state = cc.wgpu_render_state.as_ref()?;
        let gpu_info = gpu_info(&render_state.adapter.get_info());
        let max_buffer_size = render_state.device.limits().max_buffer_size;
        println!(
            "GPU: {gpu_info}, max buffer size {} MiB",
            max_buffer_size >> 20
        );

        let mut app = Self {
            scene: None,
            pending: None,
            error: None,
            note: None,
            max_buffer_size,
            view: ViewSettings::new(gpu_info),
        };
        if !paths.is_empty() {
            app.open(&cc.egui_ctx, paths);
        }

        Some(app)
    }

    /// Starts loading `paths` as a new scene, cancelling any load in progress. The
    /// current scene stays on screen meanwhile.
    ///
    /// If the new files can't even be opened, or aren't neighbours, the load in
    /// progress (if any) carries on.
    fn open(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        let Some(paths) = self.lidar_files(paths) else {
            return;
        };

        match LoadPlan::new_scene(paths, self.max_buffer_size)
            .and_then(|plan| PendingLoad::start(ctx, plan))
        {
            Ok(pending) => {
                // Dropping the old `PendingLoad` cancels it.
                self.pending = Some(pending);
                self.error = None;
            }
            Err(error) => self.error = Some(format!("{error:#}")),
        }
    }

    /// Starts loading `paths` as tiles added to the current scene, which keeps its
    /// origin and camera. Files already in the scene are skipped with a note.
    /// Without a scene, opens them as a new one.
    fn add(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        if self.scene.is_none() {
            self.open(ctx, paths);
            return;
        }
        let Some(paths) = self.lidar_files(paths) else {
            return;
        };
        let Some(scene) = &self.scene else {
            return;
        };

        let (loaded, fresh): (Vec<_>, Vec<_>) = paths
            .into_iter()
            .partition(|path| scene.data.contains(path));
        let plan =
            (!fresh.is_empty()).then(|| LoadPlan::add_to(&scene.data, fresh, self.max_buffer_size));

        if !loaded.is_empty() {
            self.add_note(format!("Already loaded: {}.", file_names(&loaded)));
        }
        let Some(plan) = plan else {
            return;
        };

        match plan.and_then(|plan| PendingLoad::start(ctx, plan)) {
            Ok(pending) => {
                // Dropping the old `PendingLoad` cancels it.
                self.pending = Some(pending);
                self.error = None;
            }
            Err(error) => self.error = Some(format!("{error:#}")),
        }
    }

    /// Adds `text` to the note, after what it already says.
    fn add_note(&mut self, text: String) {
        self.note = Some(match self.note.take() {
            Some(note) => format!("{note} {text}"),
            None => text,
        });
    }

    /// Keeps the LAS/LAZ files of `paths`, made canonical and without duplicates, and
    /// notes the others. Sets an error and returns `None` if none is left.
    fn lidar_files(&mut self, paths: Vec<PathBuf>) -> Option<Vec<PathBuf>> {
        let (lidar, other): (Vec<_>, Vec<_>) =
            paths.into_iter().partition(|path| is_lidar_file(path));

        if lidar.is_empty() {
            self.error = Some(format!("Not a LAS/LAZ file: {}", file_names(&other)));
            return None;
        }
        self.note =
            (!other.is_empty()).then(|| format!("Skipped, not LAS/LAZ: {}.", file_names(&other)));

        let mut unique = Vec::with_capacity(lidar.len());
        for path in lidar {
            // Canonical paths make the same file dropped twice, or through a
            // symlink, count once.
            let path = std::fs::canonicalize(&path).unwrap_or(path);
            if !unique.contains(&path) {
                unique.push(path);
            }
        }

        Some(unique)
    }

    /// Polls the result channel with [`Receiver::try_recv`]. An empty channel
    /// leaves the scene unchanged; a disconnected channel becomes a load error.
    fn poll_pending(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let Some(pending) = &self.pending else {
            return;
        };

        let result = match pending.receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => Err(anyhow!(
                "the loader thread stopped without a result (it panicked)"
            )),
        };

        let adds_to = pending.adds_to;
        self.pending = None;

        match (result, adds_to) {
            (Ok(data), Some(base)) => self.extend_scene(ctx, frame, data, base),
            (Ok(data), None) => self.show_scene(ctx, frame, data),
            // The old scene, if any, stays on screen.
            (Err(error), _) => self.error = Some(format!("{error:#}")),
        }
    }

    /// Uploads `data` to the GPU and puts it on screen with a fitted camera.
    fn show_scene(&mut self, ctx: &egui::Context, frame: &eframe::Frame, data: LoadedScene) {
        let Some(render_state) = frame.wgpu_render_state() else {
            self.error = Some("Brume needs eframe's wgpu backend".to_owned());
            return;
        };

        // Replaces the previous scene's buffers in egui's callback resources.
        if let Err(error) = PointRenderer::register(render_state, &data.tiles) {
            self.error = Some(format!("{error:#}"));
            return;
        }
        set_title(ctx, &data);

        self.scene = Some(Scene::new(data));
        self.error = None;
    }

    /// Puts `data`, the current scene plus new tiles after its first `base` ones, on
    /// screen. Only the new tiles are uploaded, and the camera stays where it is.
    fn extend_scene(
        &mut self,
        ctx: &egui::Context,
        frame: &eframe::Frame,
        data: LoadedScene,
        base: usize,
    ) {
        let Some(render_state) = frame.wgpu_render_state() else {
            self.error = Some("Brume needs eframe's wgpu backend".to_owned());
            return;
        };
        let Some(scene) = &mut self.scene else {
            self.show_scene(ctx, frame, data);
            return;
        };

        // The renderer holds the current scene's tiles. `data` starts with those same
        // tiles (shared `Arc`s) unless the scene changed meanwhile; only then, or if
        // there is no renderer, is everything uploaded again.
        let same_start = scene.data.tiles.len() == base
            && scene
                .data
                .tiles
                .iter()
                .zip(&data.tiles)
                .all(|(current, loaded)| Arc::ptr_eq(current, loaded));
        let appended = match data.tiles.get(base..) {
            Some(new_tiles) if same_start => PointRenderer::append(render_state, new_tiles),
            _ => Ok(false),
        };
        let uploaded = match appended {
            Ok(true) => Ok(()),
            Ok(false) => PointRenderer::register(render_state, &data.tiles),
            Err(error) => Err(error),
        };
        if let Err(error) = uploaded {
            // The scene on screen, and its buffers, stay as they were.
            self.error = Some(format!("{error:#}"));
            return;
        }
        set_title(ctx, &data);

        scene.data = data;
        // New tiles start visible; the others keep their setting.
        scene.visible.resize(scene.data.tiles.len(), true);
        self.error = None;
    }

    /// Opens the dropped files as a new scene, or adds them to the current one if
    /// Shift is held.
    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let (dropped, shift) =
            ctx.input(|input| (input.raw.dropped_files.clone(), input.modifiers.shift));
        if dropped.is_empty() {
            return;
        }

        let paths: Vec<PathBuf> = dropped
            .iter()
            .map(|file| file.path())
            .filter(|path| !path.as_os_str().is_empty())
            .map(Path::to_owned)
            .collect();
        if paths.is_empty() {
            self.error = Some("The dropped items are not files on disk".to_owned());
            return;
        }

        if shift {
            self.add(ctx, paths);
        } else {
            self.open(ctx, paths);
        }
    }
}

impl PendingLoad {
    /// Starts reading the files of `plan` on a "brume-loader" thread.
    ///
    /// The plan was made on the UI thread from the headers, which are small: a
    /// missing or invalid file fails before any thread starts.
    fn start(ctx: &egui::Context, plan: LoadPlan) -> Result<Self> {
        let started = Instant::now();
        let total = plan.total;
        let paths = plan.paths.clone();
        let adds_to = (!plan.existing.is_empty()).then_some(plan.existing.len());

        let (sender, receiver) = mpsc::channel();
        let control = Arc::new(LoadControl::default());

        thread::Builder::new()
            .name("brume-loader".to_owned())
            .spawn({
                let ctx = ctx.clone();
                let control = Arc::clone(&control);
                move || {
                    let result = load_scene(&plan, &control);
                    if let Ok(scene) = &result {
                        scene.log();
                    }
                    // Fails only if the load was cancelled or the window closed:
                    // nobody is waiting for the result any more.
                    let _ = sender.send(result);
                    ctx.request_repaint();
                }
            })
            .context("could not start the loader thread")?;

        Ok(Self {
            receiver,
            control,
            total,
            paths,
            adds_to,
            started,
        })
    }

    /// Points read so far, across all the files.
    fn read(&self) -> u64 {
        self.control.progress.load(Ordering::Relaxed)
    }

    /// The file being read: "name" when there is one, "tile i of N: name" otherwise.
    fn label(&self) -> String {
        let count = self.paths.len();
        let index = self
            .control
            .tile
            .load(Ordering::Relaxed)
            .min(count.saturating_sub(1));
        let name = self
            .paths
            .get(index)
            .map_or_else(String::new, |path| file_name(path));

        if count == 1 {
            name
        } else {
            format!("tile {} of {count}: {name}", index + 1)
        }
    }

    /// What the loader thread is doing now.
    fn stage(&self) -> &'static str {
        if self.control.building_octree.load(Ordering::Relaxed) {
            "Building octree"
        } else if self.read() < self.total {
            "Reading points"
        } else {
            // The colour ranges are computed after the last tile, with the bar full.
            "Computing colour ranges"
        }
    }
}

impl Drop for PendingLoad {
    /// Requests cancellation without waiting for the loader to reach a check.
    fn drop(&mut self) {
        self.control.cancel.store(true, Ordering::Relaxed);
    }
}

impl Scene {
    /// Puts a new scene on screen, with the camera fitted to the union of its tiles.
    fn new(data: LoadedScene) -> Self {
        let camera = OrbitCamera::fit(data.stats.local_min, data.stats.local_max, FOV_Y);

        let visible = vec![true; data.tiles.len()];

        Self {
            data,
            camera,
            visible,
            frozen: None,
            picked: None,
            measurement: Vec::new(),
        }
    }

    /// Picks the drawn point under `cursor` among the `selected` nodes, the ones
    /// on screen. Every tool shows the picked point; Distance and Area also add
    /// it to the measurement. A click on empty space changes nothing.
    fn click(
        &mut self,
        tool: Tool,
        selected: &[Vec<u32>],
        view: &ScreenView,
        cursor: Vec2,
    ) -> Option<Hit> {
        let tiles: Vec<TilePoints<'_>> = self
            .data
            .tiles
            .iter()
            .map(|tile| TilePoints {
                octree: &tile.octree,
                positions: &tile.points.positions,
            })
            .collect();
        let hit = pick(&tiles, selected, view, cursor, PICK_RADIUS)?;

        self.picked = Some(hit);
        if tool != Tool::Inspect {
            self.measurement.push(hit.position);
        }
        Some(hit)
    }

    /// Clears the measurement and the picked point.
    fn clear_tools(&mut self) {
        self.measurement.clear();
        self.picked = None;
    }

    /// Uses cached prefix-vector lengths to bound the "Max octree depth" slider.
    /// The renderer still draws the ranges chosen by [`crate::lod::select`].
    fn deepest(&self) -> u8 {
        let levels = self
            .data
            .tiles
            .iter()
            .map(|tile| tile.points_up_to_depth.len());
        levels.max().unwrap_or(1).saturating_sub(1) as u8
    }

    /// Chooses the octree nodes to draw for a view of `view_proj`, `viewport_height_px`
    /// physical pixels tall, with the level-of-detail settings of `view`.
    fn select_nodes(
        &self,
        view_proj: Mat4,
        viewport_height_px: f32,
        view: &ViewSettings,
    ) -> Selection {
        let tiles: Vec<(&Octree, bool)> = self
            .data
            .tiles
            .iter()
            .zip(&self.visible)
            .map(|(tile, &visible)| (&tile.octree, visible))
            .collect();
        let params = LodParams {
            point_budget: view.point_budget,
            min_cell_px: view.min_cell_px,
            max_depth: view.max_depth.unwrap_or(u8::MAX),
        };

        crate::lod::select(
            &tiles,
            view_proj,
            self.camera.eye(),
            viewport_height_px,
            FOV_Y,
            OctreeParams::default().grid,
            &params,
        )
    }

    /// This frame's selection: the frozen one while "Freeze LOD" is on (frozen
    /// now if there is none yet), a fresh one otherwise. Records it in `view`.
    fn frame_selection(
        &mut self,
        view_proj: Mat4,
        viewport_height_px: f32,
        view: &mut ViewSettings,
    ) -> Selection {
        if !view.freeze_lod {
            self.frozen = None;
        }

        let (selection, select_time) = match &self.frozen {
            Some(frozen) => (frozen.selection.clone(), None),
            None => {
                let started = Instant::now();
                let selection = self.select_nodes(view_proj, viewport_height_px, view);
                (selection, Some(started.elapsed()))
            }
        };
        if view.freeze_lod && self.frozen.is_none() {
            self.frozen = Some(FrozenLod {
                selection: selection.clone(),
                view_proj,
            });
        }

        view.lod_stats = LodStats {
            nodes: selection.nodes,
            points: selection.points,
            draw_calls: 0,
            select_time,
        };
        selection
    }

    /// The visible node tree of each tile for `selection`, in tile order.
    fn visible_nodes(&self, selection: &Selection) -> Vec<Vec<VisibleNode>> {
        self.data
            .tiles
            .iter()
            .zip(&selection.per_tile)
            .map(|(tile, nodes)| vnt::build(&tile.octree, nodes))
            .collect()
    }

    /// The merged point ranges of `selection`, per tile.
    fn draw_ranges(&self, selection: &Selection) -> Vec<Vec<Range<u32>>> {
        self.data
            .tiles
            .iter()
            .zip(&selection.per_tile)
            .map(|(tile, nodes)| draw_ranges(&tile.octree, nodes))
            .collect()
    }

    /// Shows per-tile load and tree statistics with visibility controls.
    /// Expandable level counts let the reader inspect how sampling distributes
    /// points across the tree.
    fn tiles_ui(&mut self, ui: &mut egui::Ui) {
        let octrees: Vec<OctreeStats> = self
            .data
            .tiles
            .iter()
            .map(|tile| tile.octree.stats())
            .collect();

        ui.label("Tiles");
        egui::Grid::new("tiles").striped(true).show(ui, |ui| {
            for heading in ["", "Points", "Load", "Octree", "Nodes", "Depth"] {
                ui.weak(heading);
            }
            ui.end_row();

            let rows = self.data.tiles.iter().zip(&mut self.visible).zip(&octrees);
            for ((tile, visible), octree) in rows {
                ui.checkbox(visible, file_name(&tile.path));
                ui.label(tile.stats.points.to_string());
                ui.label(format!("{:.2} s", tile.stats.elapsed.as_secs_f64()));
                ui.label(format!("{:.0} ms", tile.octree_time.as_secs_f64() * 1000.0));
                ui.label(octree.nodes.to_string());
                ui.label(octree.max_depth.to_string());
                ui.end_row();
            }
        });

        let single = self.data.tiles.len() == 1;
        for (index, (tile, octree)) in self.data.tiles.iter().zip(&octrees).enumerate() {
            let title = if single {
                "Points per level".to_owned()
            } else {
                format!("Points per level: {}", file_name(&tile.path))
            };
            egui::CollapsingHeader::new(title)
                .id_salt(("points_per_level", index))
                .show(ui, |ui| levels_ui(ui, index, octree));
        }
    }

    /// Displays scene-wide ranges and statistics, including hidden tiles.
    fn report_ui(&self, ui: &mut egui::Ui) {
        let data = &self.data;

        ui.heading(scene_name(data));
        ui.label(format!(
            "Load time: {:.2} s",
            data.stats.elapsed.as_secs_f64()
        ));
        ui.label(format!("Origin (UTM): {:.2?}", data.origin));
        ui.label(format!("Local min (f32): {:.2?}", data.stats.local_min));
        ui.label(format!("Local max (f32): {:.2?}", data.stats.local_max));
        ui.label(format!("Color depth: {:?}", data.stats.color_depth));
        ui.label(format!(
            "Intensity: {} – {}",
            data.stats.intensity_min, data.stats.intensity_max
        ));
        ui.label(format!(
            "Height p1–p99: {:.1} – {:.1} m",
            data.height_range[0], data.height_range[1]
        ));
        ui.label(format!(
            "Intensity p2–p98: {:.0} – {:.0}",
            data.intensity_range[0], data.intensity_range[1]
        ));
        if let Some([r, g, b]) = data.average_color {
            ui.label(format!("Average color: rgb({r}, {g}, {b})"));
        }
    }

    /// One row per class in the scene, most common first.
    fn classes_ui(&self, ui: &mut egui::Ui) {
        egui::Grid::new("classes").striped(true).show(ui, |ui| {
            for row in &self.data.class_rows {
                ui.label(row.code.to_string());
                ui.label(row.name);
                ui.label(row.count.to_string());
                ui.label(format!("{:.1}%", row.percent));
                ui.end_row();
            }
        });
    }

    /// Handles orbit and zoom, then schedules points and optional wireframes.
    /// Converts egui dimensions to physical pixels for LOD and point sizing.
    /// Returns the panel rectangle for the file-drop overlay.
    fn view_ui(&mut self, ui: &mut egui::Ui, view: &mut ViewSettings) -> egui::Rect {
        let panel = egui::CentralPanel::default().show(ui, |ui| {
            // Click and drag: egui tells a click (press and release without
            // moving) apart from a drag, so picking doesn't fight orbiting.
            let (rect, response) =
                ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());

            if response.dragged() {
                let delta = response.drag_delta();
                self.camera.orbit(delta.x, delta.y);
            }
            if response.hovered() {
                let scroll = ui.input(|input| input.smooth_scroll_delta.y);
                self.camera.zoom(scroll);
            }
            self.tool_keys(ui.ctx());

            if rect.width() > 0.0 && rect.height() > 0.0 {
                let view_proj = self.camera.view_proj(rect.width() / rect.height());

                // Rounded exactly as egui_wgpu rounds the callback's viewport, so
                // the offscreen targets match it pixel for pixel.
                let pixels_per_point = ui.ctx().pixels_per_point();
                let pixels = PixelRect::from_points(
                    [rect.min.x, rect.min.y],
                    [rect.max.x, rect.max.y],
                    pixels_per_point,
                );
                let viewport = pixels.size.map(|value| value as f32);
                view.viewport_px = Some(viewport);

                let selection = self.frame_selection(view_proj, viewport[1], view);
                let draw_ranges = self.draw_ranges(&selection);
                view.lod_stats.draw_calls = draw_ranges.iter().map(Vec::len).sum();
                // Built from the same selection, so point sizes follow what is drawn.
                let visible_nodes = self.visible_nodes(&selection);

                ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                    rect,
                    PointsCallback {
                        view_proj,
                        view: pixels,
                        background: ui.visuals().panel_fill.to_normalized_gamma_f32(),
                        edl: EdlSettings {
                            radius_px: view.edl.radius_px * pixels_per_point,
                            ..view.edl
                        },
                        point_sizing: view.point_sizing,
                        projection_factor: viewport[1] / (2.0 * (FOV_Y * 0.5).tan()),
                        color_mode: view.color_mode,
                        height_range: self.data.height_range,
                        intensity_range: self.data.intensity_range,
                        draw_ranges,
                        visible_nodes,
                    },
                ));

                let screen = ScreenView {
                    view_proj,
                    rect_min: Vec2::new(rect.min.x, rect.min.y),
                    rect_size: Vec2::new(rect.width(), rect.height()),
                };
                if response.clicked()
                    && let Some(cursor) = response.interact_pointer_pos()
                {
                    self.click(
                        view.tool,
                        &selection.per_tile,
                        &screen,
                        Vec2::new(cursor.x, cursor.y),
                    );
                }

                // Painted after the callback, so the boxes are on top of the points.
                if view.show_nodes {
                    let painter = ui.painter();
                    view.nodes_drawn = self.node_boxes_ui(painter, view_proj, rect, &selection);
                    if let Some(frozen) = &self.frozen {
                        let stroke = egui::Stroke::new(1.5, egui::Color32::WHITE);
                        let corners = frustum_corners(frozen.view_proj);
                        wireframe_ui(painter, view_proj, rect, corners, stroke);
                    }
                }
                self.tools_overlay_ui(ui.painter(), &screen, view.tool);
            }
        });

        panel.response.rect
    }

    /// Escape clears the measurement and picked point; Backspace removes the
    /// last measured point. Ignored while a text field has the keyboard.
    fn tool_keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (escape, backspace) = ctx.input(|input| {
            (
                input.key_pressed(egui::Key::Escape),
                input.key_pressed(egui::Key::Backspace),
            )
        });
        if escape {
            self.clear_tools();
        }
        if backspace {
            self.measurement.pop();
        }
    }

    /// Draws the measurement (Distance and Area tools) and the picked point over
    /// the view: lines, markers and length or area labels.
    fn tools_overlay_ui(&self, painter: &egui::Painter, view: &ScreenView, tool: Tool) {
        let to_screen = |point: Vec3| {
            project_to_screen(view.view_proj, point, view.rect_min, view.rect_size)
                .map(|screen| egui::pos2(screen.x, screen.y))
        };
        let line = egui::Stroke::new(2.0, MEASURE_COLOR);

        if tool != Tool::Inspect {
            let points = &self.measurement;
            let screen: Vec<Option<egui::Pos2>> = points.iter().map(|&p| to_screen(p)).collect();

            for (pair, length) in screen.windows(2).zip(segment_lengths(points)) {
                if let [Some(start), Some(end)] = *pair {
                    painter.line_segment([start, end], line);
                    if tool == Tool::Distance {
                        overlay_label(painter, start.lerp(end, 0.5), &format_length(length));
                    }
                }
            }
            if tool == Tool::Area && points.len() >= 3 {
                // The closing edge is dashed: it is implied, not clicked.
                if let (Some(Some(last)), Some(Some(first))) = (screen.last(), screen.first()) {
                    painter.extend(egui::Shape::dashed_line(&[*last, *first], line, 6.0, 4.0));
                }
                let label = polygon_stats(points).map(|stats| format_area(stats.horizontal));
                let at = centroid(points).and_then(to_screen);
                if let (Some(label), Some(at)) = (label, at) {
                    overlay_label(painter, at, &label);
                }
            }
            for position in screen.iter().flatten() {
                painter.circle(
                    *position,
                    4.0,
                    MEASURE_COLOR,
                    egui::Stroke::new(1.5, egui::Color32::BLACK),
                );
            }
        }

        if let Some(at) = self.picked.and_then(|hit| to_screen(hit.position)) {
            painter.circle_stroke(at, 6.0, egui::Stroke::new(3.0, egui::Color32::BLACK));
            painter.circle_stroke(at, 6.0, egui::Stroke::new(1.5, egui::Color32::WHITE));
        }
    }

    /// The tool choice, the picked point's attributes and the measurement's
    /// lengths or areas, with buttons to undo and clear.
    fn tools_ui(&mut self, ui: &mut egui::Ui, tool: &mut Tool) {
        ui.label("Tools");
        ui.horizontal(|ui| {
            ui.radio_value(tool, Tool::Inspect, "Inspect");
            ui.radio_value(tool, Tool::Distance, "Distance");
            ui.radio_value(tool, Tool::Area, "Area");
        });
        ui.weak(match tool {
            Tool::Inspect => "Click a point to see its attributes.",
            Tool::Distance => "Click points along a path.",
            Tool::Area => "Click the corners of an area.",
        });

        if let Some(hit) = self.picked {
            self.picked_ui(ui, hit);
        }

        let points = &self.measurement;
        match tool {
            Tool::Inspect => {}
            Tool::Distance if points.len() >= 2 => {
                let stats = path_stats(points);
                egui::Grid::new("distance").show(ui, |ui| {
                    stat_row(ui, "Length", format_length(stats.length));
                    stat_row(ui, "Horizontal", format_length(stats.horizontal));
                    stat_row(ui, "Height change", format_length(stats.rise));
                    stat_row(ui, "Points", points.len().to_string());
                });
            }
            Tool::Area => match polygon_stats(points) {
                Some(stats) => {
                    egui::Grid::new("area").show(ui, |ui| {
                        stat_row(ui, "Horizontal area", format_area(stats.horizontal));
                        stat_row(ui, "Surface area", format_area(stats.surface));
                        stat_row(ui, "Perimeter", format_length(stats.perimeter));
                        stat_row(ui, "Points", points.len().to_string());
                    });
                }
                None => {
                    ui.weak(format!("{} of 3 points", points.len()));
                }
            },
            Tool::Distance => {
                ui.weak(format!("{} of 2 points", points.len()));
            }
        }

        ui.horizontal(|ui| {
            let measuring = *tool != Tool::Inspect;
            if ui
                .add_enabled(
                    measuring && !self.measurement.is_empty(),
                    egui::Button::new("Undo point"),
                )
                .clicked()
            {
                self.measurement.pop();
            }
            if ui.button("Clear").clicked() {
                self.clear_tools();
            }
        });
        ui.weak("Esc clears · Backspace removes the last point");
    }

    /// The picked point: tile, UTM coordinates, class, intensity and colour.
    fn picked_ui(&self, ui: &mut egui::Ui, hit: Hit) {
        let Some(tile) = self.data.tiles.get(hit.tile) else {
            return;
        };
        let index = hit.index as usize;
        let global = self.data.origin + hit.position.as_dvec3();

        egui::Grid::new("picked").show(ui, |ui| {
            if self.data.tiles.len() > 1 {
                stat_row(ui, "Tile", file_name(&tile.path));
            }
            stat_row(ui, "Easting", format!("{:.2} m", global.x));
            stat_row(ui, "Northing", format!("{:.2} m", global.y));
            stat_row(ui, "Height", format!("{:.2} m", global.z));
            if let Some(&class) = tile.points.classes.get(index) {
                stat_row(ui, "Class", format!("{class} {}", class_name(class)));
            }
            if let Some(intensity) = tile.points.intensity.get(index) {
                stat_row(ui, "Intensity", intensity.to_string());
            }
            if let Some([r, g, b, _]) = tile.points.colors.get(index) {
                stat_row(ui, "Colour", format!("rgb({r}, {g}, {b})"));
            }
        });
    }

    /// Draws the wireframe cube of every node in `selection`, coloured by depth,
    /// over the 3D view in `rect`. Coarse levels go first, so when
    /// [`MAX_NODE_BOXES`] is reached the finest ones are left out. Returns the boxes
    /// drawn and whether the cap was reached.
    fn node_boxes_ui(
        &self,
        painter: &egui::Painter,
        view_proj: Mat4,
        rect: egui::Rect,
        selection: &Selection,
    ) -> (usize, bool) {
        let mut nodes: Vec<&Node> = self
            .data
            .tiles
            .iter()
            .zip(&selection.per_tile)
            .flat_map(|(tile, nodes)| {
                nodes
                    .iter()
                    .filter_map(|&index| tile.octree.nodes.get(index as usize))
            })
            .collect();
        // Stable, so each tile's nodes keep their breadth-first order within a level.
        nodes.sort_by_key(|node| node.depth);

        let capped = nodes.len() > MAX_NODE_BOXES;
        for node in nodes.iter().take(MAX_NODE_BOXES) {
            cube_ui(painter, view_proj, rect, node);
        }

        (nodes.len().min(MAX_NODE_BOXES), capped)
    }
}

/// One "name: value" row of a two-column grid.
fn stat_row(ui: &mut egui::Ui, name: &str, value: String) {
    ui.weak(name);
    ui.label(value);
    ui.end_row();
}

/// Text on a dark rounded box centred at `at`, readable over any points.
fn overlay_label(painter: &egui::Painter, at: egui::Pos2, text: &str) {
    let galley = painter.layout_no_wrap(
        text.to_owned(),
        egui::FontId::proportional(13.0),
        egui::Color32::WHITE,
    );
    let rect = egui::Rect::from_center_size(at, galley.size()).expand(3.0);
    painter.rect_filled(rect, 3.0, egui::Color32::from_black_alpha(180));
    painter.galley(
        rect.min + egui::vec2(3.0, 3.0),
        galley,
        egui::Color32::WHITE,
    );
}

/// One row per octree depth from 0 to `deepest`: a square in the depth's colour
/// and "`label` N". Octree depths and LOD levels share the palette.
fn depth_legend_ui(ui: &mut egui::Ui, deepest: u8, label: &str) {
    for depth in 0..=deepest {
        ui.horizontal(|ui| {
            let [r, g, b] = depth_color(depth);
            let (square, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
            ui.painter()
                .rect_filled(square, 2.0, egui::Color32::from_rgb(r, g, b));
            ui.label(format!("{label} {depth}"));
        });
    }
}

/// Draws the edges of `node`'s cube, projected with `view_proj` into `rect`, in the
/// colour of its depth.
fn cube_ui(painter: &egui::Painter, view_proj: Mat4, rect: egui::Rect, node: &Node) {
    let [r, g, b] = depth_color(node.depth);
    let stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(r, g, b));
    let corners = std::array::from_fn(|corner| {
        let offset = Vec3::new(
            (corner & 1) as f32,
            ((corner >> 1) & 1) as f32,
            ((corner >> 2) & 1) as f32,
        );
        node.bounds_min + offset * node.size
    });

    wireframe_ui(painter, view_proj, rect, corners, stroke);
}

/// Draws the 12 edges of a box-like shape given by its 8 `corners` (bits: 1 = +x,
/// 2 = +y, 4 = +z, as for octants), projected with `view_proj` into `rect`. Edges
/// with an end behind the camera are left out.
fn wireframe_ui(
    painter: &egui::Painter,
    view_proj: Mat4,
    rect: egui::Rect,
    corners: [Vec3; 8],
    stroke: egui::Stroke,
) {
    let (rect_min, rect_size) = (
        Vec2::new(rect.min.x, rect.min.y),
        Vec2::new(rect.width(), rect.height()),
    );
    let corners = corners.map(|corner| {
        project_to_screen(view_proj, corner, rect_min, rect_size)
            .map(|screen| egui::pos2(screen.x, screen.y))
    });

    for (start, end) in CUBE_EDGES {
        if let (Some(start), Some(end)) = (corners[start], corners[end]) {
            painter.line_segment([start, end], stroke);
        }
    }
}

impl ViewSettings {
    /// Sets the initial display and LOD controls, with timing disabled until the
    /// user enables continuous repaint.
    fn new(gpu_info: String) -> Self {
        Self {
            point_sizing: PointSizing {
                mode: PointSizeMode::Adaptive,
                fixed_px: 2.0,
                scale: 1.2,
                min_px: 1.0,
                max_px: 16.0,
                round: true,
            },
            edl: EdlSettings {
                enabled: true,
                strength: 1.0,
                radius_px: 1.5,
            },
            color_mode: ColorMode::Rgb,
            tool: Tool::Inspect,
            frame_times: FrameTimes::new(FRAME_WINDOW),
            continuous_repaint: false,
            skip_next_frame: false,
            max_depth: None,
            point_budget: 1_500_000,
            min_cell_px: 1.0,
            freeze_lod: false,
            lod_stats: LodStats::default(),
            show_nodes: false,
            nodes_drawn: (0, false),
            gpu_info,
            viewport_px: None,
        }
    }

    /// Records the time since the previous frame, measured on the CPU. Only
    /// meaningful while repainting continuously: when idle it would include the
    /// time spent waiting for input.
    fn record_frame_time(&mut self, ui: &egui::Ui) {
        if !self.continuous_repaint {
            return;
        }

        if self.skip_next_frame {
            self.skip_next_frame = false;
        } else {
            let dt = ui.input(|input| input.unstable_dt);
            self.frame_times.push(dt * 1000.0);
        }
        ui.ctx().request_repaint();
    }

    /// Point size (fixed, or adaptive with its scale and clamp), eye-dome lighting
    /// and colour mode. With "Octree depth" or "LOD level", also a legend for
    /// depths 0 to `deepest`.
    fn controls_ui(&mut self, ui: &mut egui::Ui, deepest: u8) {
        ui.horizontal(|ui| {
            ui.label("Point size");
            let mode = &mut self.point_sizing.mode;
            ui.radio_value(mode, PointSizeMode::Fixed, "Fixed");
            ui.radio_value(mode, PointSizeMode::Adaptive, "Adaptive");
        });
        let sizing = &mut self.point_sizing;
        match sizing.mode {
            PointSizeMode::Fixed => {
                ui.add(egui::Slider::new(&mut sizing.fixed_px, 1.0..=10.0).text("Point size (px)"));
            }
            PointSizeMode::Adaptive => {
                ui.add(egui::Slider::new(&mut sizing.scale, 0.5..=3.0).text("Size scale"));
                ui.add(egui::Slider::new(&mut sizing.min_px, 1.0..=4.0).text("Min size (px)"));
                ui.add(egui::Slider::new(&mut sizing.max_px, 2.0..=32.0).text("Max size (px)"));
                // Keep the clamp range valid whichever slider moved last.
                sizing.max_px = sizing.max_px.max(sizing.min_px);
            }
        }
        ui.checkbox(&mut sizing.round, "Round points");

        let edl = &mut self.edl;
        ui.checkbox(&mut edl.enabled, "Eye-dome lighting");
        if edl.enabled {
            ui.add(egui::Slider::new(&mut edl.strength, 0.1..=3.0).text("Strength"));
            ui.add(egui::Slider::new(&mut edl.radius_px, 1.0..=4.0).text("Radius (px)"));
        }

        ui.separator();

        ui.label("Colour");
        ui.radio_value(&mut self.color_mode, ColorMode::Rgb, "RGB");
        ui.radio_value(&mut self.color_mode, ColorMode::Height, "Height");
        ui.radio_value(
            &mut self.color_mode,
            ColorMode::Classification,
            "Classification",
        );
        ui.radio_value(&mut self.color_mode, ColorMode::Intensity, "Intensity");
        ui.radio_value(&mut self.color_mode, ColorMode::OctreeDepth, "Octree depth");
        ui.radio_value(&mut self.color_mode, ColorMode::LodLevel, "LOD level");

        match self.color_mode {
            ColorMode::OctreeDepth => depth_legend_ui(ui, deepest, "Depth"),
            ColorMode::LodLevel => depth_legend_ui(ui, deepest, "Level"),
            _ => {}
        }
    }

    /// Edits the selection limits and diagnostic overlays. Enabling continuous
    /// repaint clears old intervals and skips the interval spanning idle time.
    fn perf_controls_ui(&mut self, ui: &mut egui::Ui, deepest: u8) {
        let toggled = ui
            .checkbox(&mut self.continuous_repaint, "Continuous repaint")
            .changed();
        if toggled && self.continuous_repaint {
            self.frame_times.clear();
            self.skip_next_frame = true;
        }

        // At the highest setting, remove the depth cap so a deeper scene can
        // refine further without another slider change. Other LOD limits remain.
        let mut depth = self.max_depth.map_or(deepest, |depth| depth.min(deepest));
        let slider = egui::Slider::new(&mut depth, 0..=deepest).text("Max octree depth");
        if ui.add(slider).changed() {
            self.max_depth = (depth < deepest).then_some(depth);
        }

        let mut budget = self.point_budget as f64;
        let slider = egui::Slider::new(&mut budget, 1e5..=3e7)
            .logarithmic(true)
            .integer()
            .text("Point budget");
        if ui.add(slider).changed() {
            self.point_budget = budget as u64;
        }
        ui.add(egui::Slider::new(&mut self.min_cell_px, 0.25..=4.0).text("Min cell size (px)"));
        ui.checkbox(&mut self.freeze_lod, "Freeze LOD");
        ui.checkbox(&mut self.show_nodes, "Show octree nodes");
    }

    /// Displays CPU intervals, selection cost and submitted draw counts alongside
    /// adapter and viewport details needed to interpret measurements.
    fn perf_ui(&self, ui: &mut egui::Ui, scene: &Scene) {
        let average = self.frame_times.average();
        let fps = average.filter(|&ms| ms > 0.0).map(|ms| 1000.0 / ms);

        ui.label(format!(
            "Frame time (avg): {}",
            format_or_dash(average, 2, " ms")
        ));
        ui.label(format!(
            "Frame time (worst of {FRAME_WINDOW}): {}",
            format_or_dash(self.frame_times.max(), 2, " ms")
        ));
        ui.label(format!("FPS: {}", format_or_dash(fps, 0, "")));
        ui.label(format!("Points: {}", scene.data.stats.points));
        let lod = self.lod_stats;
        ui.label(format!("Nodes selected: {}", lod.nodes));
        ui.label(format!("Points drawn: {}", lod.points));
        ui.label(format!("Draw calls: {}", lod.draw_calls));
        ui.label(format!(
            "Selection time: {}",
            lod.select_time.map_or_else(
                || "frozen".to_owned(),
                |time| format!("{} µs", time.as_micros())
            )
        ));
        if self.show_nodes {
            let (boxes, capped) = self.nodes_drawn;
            let capped = if capped { " (capped)" } else { "" };
            ui.label(format!("Octree nodes drawn: {boxes}{capped}"));
        }
        match self.viewport_px {
            Some([width, height]) => ui.label(format!("Viewport: {width:.0} × {height:.0} px")),
            None => ui.label("Viewport: –"),
        };
        ui.label(format!("GPU: {}", self.gpu_info));
    }
}

/// Compact load progress, messages and the file buttons, for the section pinned
/// to the bottom of the side panel. Returns the file button clicked, if any.
fn status_ui(
    ui: &mut egui::Ui,
    pending: &mut Option<PendingLoad>,
    error: &mut Option<String>,
    note: &mut Option<String>,
) -> Option<FileAction> {
    let cancelled = pending.as_ref().is_some_and(|load| {
        ui.label(format!("Loading {} · {}", load.label(), load.stage()));
        ui.horizontal(|ui| {
            let cancel = ui.button("Cancel").clicked();
            ui.add(egui::ProgressBar::new(fraction(load.read(), load.total)).show_percentage());
            cancel
        })
        .inner
    });
    if cancelled {
        // Dropping the `PendingLoad` cancels it.
        *pending = None;
    }

    messages_ui(ui, error, note);

    ui.horizontal(|ui| {
        if ui.button("Open…").clicked() {
            Some(FileAction::Open)
        } else if ui.button("Add tiles…").clicked() {
            Some(FileAction::Add)
        } else {
            None
        }
    })
    .inner
}

/// Centred screen shown while there is no scene: load progress or a hint, then
/// messages and the file buttons. Returns the file button clicked, if any, and the
/// panel's rect.
fn empty_ui(
    ui: &mut egui::Ui,
    pending: &mut Option<PendingLoad>,
    error: &mut Option<String>,
    note: &mut Option<String>,
) -> (Option<FileAction>, egui::Rect) {
    let panel = egui::CentralPanel::default().show(ui, |ui| {
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.35);

            let cancelled = match pending.as_ref() {
                Some(load) => loading_ui(ui, load),
                None => {
                    ui.heading("Drop LAS/LAZ files here or use Open…");
                    false
                }
            };
            if cancelled {
                *pending = None;
            }

            ui.add_space(8.0);
            messages_ui(ui, error, note);

            let open = ui.button("Open…").clicked();
            // Nothing to add to yet.
            ui.add_enabled(false, egui::Button::new("Add tiles…"));

            open.then_some(FileAction::Open)
        })
        .inner
    });

    (panel.inner, panel.response.rect)
}

/// One row per octree level of a tile: depth and points kept at that depth.
fn levels_ui(ui: &mut egui::Ui, index: usize, octree: &OctreeStats) {
    egui::Grid::new(("levels", index))
        .striped(true)
        .show(ui, |ui| {
            for (depth, points) in octree.points_per_level.iter().enumerate() {
                ui.label(depth.to_string());
                ui.label(points.to_string());
                ui.end_row();
            }
        });
}

/// Full progress block for the empty screen. Returns whether "Cancel" was clicked.
fn loading_ui(ui: &mut egui::Ui, load: &PendingLoad) -> bool {
    let read = load.read();
    let fraction = fraction(read, load.total);

    ui.heading(format!("Loading {}", load.label()));
    ui.add(
        egui::ProgressBar::new(fraction)
            .desired_width(400.0)
            .text(format!(
                "{read} / {} points ({:.0}%)",
                load.total,
                fraction * 100.0
            )),
    );
    ui.label(format!(
        "{} · {:.1} s",
        load.stage(),
        load.started.elapsed().as_secs_f32()
    ));

    ui.button("Cancel").clicked()
}

/// Shows the error in red and the note in weak text, each with a "Dismiss" button.
fn messages_ui(ui: &mut egui::Ui, error: &mut Option<String>, note: &mut Option<String>) {
    let error_color = ui.visuals().error_fg_color;
    let note_color = ui.visuals().weak_text_color();

    message_ui(ui, error, error_color);
    message_ui(ui, note, note_color);
}

/// Shows `message` in `color` with a "Dismiss" button that clears it.
fn message_ui(ui: &mut egui::Ui, message: &mut Option<String>, color: egui::Color32) {
    let Some(text) = message else {
        return;
    };

    ui.colored_label(color, text.as_str());
    if ui.small_button("Dismiss").clicked() {
        *message = None;
    }
}

/// Darkens `rect` with a hint while files are dragged over the window. With a
/// scene on screen, the hint mentions adding with Shift.
fn drop_overlay(ctx: &egui::Context, rect: egui::Rect, can_add: bool) {
    if ctx.input(|input| input.raw.hovered_files.is_empty()) {
        return;
    }

    let layer = egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("drop_overlay"));
    let painter = ctx.layer_painter(layer);
    painter.rect_filled(rect, 0.0, egui::Color32::from_black_alpha(180));
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        if can_add {
            "Drop LAS/LAZ files to open them · hold Shift to add them to the scene"
        } else {
            "Drop LAS/LAZ files to open them"
        },
        egui::FontId::proportional(24.0),
        egui::Color32::WHITE,
    );
}

/// Asks for one or more files with the system dialog. Blocks the UI until the
/// dialog closes.
fn pick_files() -> Option<Vec<PathBuf>> {
    // Both cases: some dialogs match the filter case-sensitively, and PNOA tiles end in `.LAZ`.
    rfd::FileDialog::new()
        .add_filter("LiDAR", &["las", "laz", "LAS", "LAZ"])
        .pick_files()
}

/// Fraction of the points read, for a progress bar.
fn fraction(read: u64, total: u64) -> f32 {
    if total > 0 {
        read as f32 / total as f32
    } else {
        0.0
    }
}

/// The file name for a scene of one tile, "N tiles" otherwise.
fn scene_name(scene: &LoadedScene) -> String {
    match scene.tiles.as_slice() {
        [tile] => file_name(&tile.path),
        tiles => format!("{} tiles", tiles.len()),
    }
}

/// Shows the scene's name in the window title.
fn set_title(ctx: &egui::Context, scene: &LoadedScene) {
    ctx.send_viewport_cmd(egui::ViewportCommand::Title(format!(
        "Brume — {}",
        scene_name(scene)
    )));
}

/// The file names of `paths`, separated by commas.
fn file_names(paths: &[PathBuf]) -> String {
    paths
        .iter()
        .map(|path| file_name(path))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Returns the last component of `path`, or the whole path if it has none.
fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Describes the GPU as "name (backend, driver driver_info)", leaving out empty driver fields.
fn gpu_info(info: &egui_wgpu::wgpu::AdapterInfo) -> String {
    let driver = [info.driver.as_str(), info.driver_info.as_str()]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ");

    if driver.is_empty() {
        format!("{} ({:?})", info.name, info.backend)
    } else {
        format!("{} ({:?}, {driver})", info.name, info.backend)
    }
}

/// Formats `value` with `decimals` decimals and a unit, or "–" when there is no data yet.
fn format_or_dash(value: Option<f32>, decimals: usize, unit: &str) -> String {
    match value {
        Some(value) => format!("{value:.decimals$}{unit}"),
        None => "–".to_owned(),
    }
}

impl eframe::App for Brume {
    /// Receives load results before laying out the side panel and view. The
    /// bottom status panel claims space first so file actions remain visible
    /// while the report scrolls above it.
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        self.view.record_frame_time(ui);
        self.poll_pending(&ctx, frame);
        self.handle_dropped_files(&ctx);
        if self.pending.is_some() {
            ctx.request_repaint_after(LOADING_REFRESH);
        }

        let (file_action, view_rect) = match &mut self.scene {
            Some(scene) => {
                // Side panel: the report, the controls and performance, scrolling
                // above a status section pinned to the bottom (load progress,
                // messages and "Open…"), so that section is always visible.
                let action = egui::Panel::left("stats_panel")
                    .show(ui, |ui| {
                        // Laid out first so it claims its space at the bottom; the
                        // scroll area then fills what is left.
                        let action = egui::Panel::bottom("load_status")
                            .resizable(false)
                            .show(ui, |ui| {
                                ui.add_space(4.0);
                                status_ui(ui, &mut self.pending, &mut self.error, &mut self.note)
                            })
                            .inner;

                        egui::ScrollArea::vertical().show(ui, |ui| {
                            scene.report_ui(ui);

                            ui.separator();

                            scene.tiles_ui(ui);

                            ui.separator();

                            scene.classes_ui(ui);

                            ui.separator();

                            scene.tools_ui(ui, &mut self.view.tool);

                            ui.separator();

                            self.view.controls_ui(ui, scene.deepest());

                            ui.separator();

                            ui.label("Performance");
                            self.view.perf_controls_ui(ui, scene.deepest());
                            self.view.perf_ui(ui, scene);
                        });

                        action
                    })
                    .inner;

                (action, scene.view_ui(ui, &mut self.view))
            }
            None => empty_ui(ui, &mut self.pending, &mut self.error, &mut self.note),
        };

        drop_overlay(&ctx, view_rect, self.scene.is_some());

        match file_action {
            Some(FileAction::Open) => {
                if let Some(paths) = pick_files() {
                    self.open(&ctx, paths);
                }
            }
            Some(FileAction::Add) => {
                if let Some(paths) = pick_files() {
                    self.add(&ctx, paths);
                }
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use glam::DVec3;

    use super::*;
    use crate::cloud::{Bounds, PointChunk, Stats, Tile};
    use crate::octree::permute;

    /// A tile at `path` with points on a 10 m grid in a 100 × 100 m square at
    /// height 0, plus one point 20 m up at (5, 5), and its octree, as the loader
    /// stores them: columns reordered into octree order.
    fn tile(path: &str) -> Arc<Tile> {
        let mut positions: Vec<[f32; 3]> = (0..100)
            .map(|i| {
                [
                    (i % 10) as f32 * 10.0 - 45.0,
                    (i / 10) as f32 * 10.0 - 45.0,
                    0.0,
                ]
            })
            .collect();
        positions.push([5.0, 5.0, 20.0]);
        let count = positions.len();

        let params = OctreeParams {
            grid: 4,
            max_leaf_points: 8,
            max_depth: 8,
        };
        let (octree, order) = Octree::build(&positions, &params, || false).expect("not cancelled");
        let points = PointChunk {
            positions: permute(&positions, &order),
            classes: permute(
                &(0..count).map(|i| (i % 7) as u8).collect::<Vec<_>>(),
                &order,
            ),
            colors: vec![[10, 20, 30, 255]; count],
            intensity: permute(&(0..count as u16).collect::<Vec<_>>(), &order),
        };
        let mut stats = Stats::empty();
        stats.points = count as u64;
        stats.local_min = Vec3::new(-45.0, -45.0, 0.0);
        stats.local_max = Vec3::new(45.0, 45.0, 20.0);

        Arc::new(Tile {
            path: PathBuf::from(path),
            points,
            stats,
            points_up_to_depth: octree.points_up_to_depth(),
            octree,
            octree_time: Duration::ZERO,
        })
    }

    fn scene(tiles: Vec<Arc<Tile>>) -> Scene {
        let mut stats = Stats::empty();
        for tile in &tiles {
            stats.merge(&tile.stats);
        }
        let origin = DVec3::new(419_000.0, 4_463_000.0, 600.0);
        Scene::new(LoadedScene {
            origin,
            bounds: Bounds {
                min: origin,
                max: origin,
            },
            tiles,
            stats,
            class_rows: Vec::new(),
            average_color: None,
            height_range: [0.0, 20.0],
            intensity_range: [0.0, 100.0],
        })
    }

    /// The scene's view in an 800 × 600 rectangle, with every node selected.
    fn view(scene: &Scene) -> (ScreenView, Vec<Vec<u32>>) {
        let view = ScreenView {
            view_proj: scene.camera.view_proj(800.0 / 600.0),
            rect_min: Vec2::ZERO,
            rect_size: Vec2::new(800.0, 600.0),
        };
        let selected = scene
            .data
            .tiles
            .iter()
            .map(|tile| (0..tile.octree.nodes.len() as u32).collect())
            .collect();
        (view, selected)
    }

    /// The screen position of the scene point at `position`.
    fn screen_of(view: &ScreenView, position: Vec3) -> Vec2 {
        view.project(position).expect("in view").0
    }

    #[test]
    fn inspecting_picks_without_measuring() {
        let mut scene = scene(vec![tile("a.laz")]);
        let (view, selected) = view(&scene);
        let top = Vec3::new(5.0, 5.0, 20.0);

        let hit = scene.click(Tool::Inspect, &selected, &view, screen_of(&view, top));

        assert_eq!(hit.map(|hit| hit.position), Some(top));
        assert_eq!(scene.picked, hit);
        assert!(scene.measurement.is_empty());
    }

    #[test]
    fn measuring_tools_collect_the_clicked_points() {
        let mut scene = scene(vec![tile("a.laz")]);
        let (view, selected) = view(&scene);
        let corners = [Vec3::new(-45.0, -45.0, 0.0), Vec3::new(45.0, -45.0, 0.0)];

        for corner in corners {
            scene.click(Tool::Distance, &selected, &view, screen_of(&view, corner));
        }

        assert_eq!(scene.measurement, corners);
        assert_eq!(path_stats(&scene.measurement).length, 90.0);
    }

    #[test]
    fn clicking_on_empty_space_changes_nothing() {
        let mut scene = scene(vec![tile("a.laz")]);
        let (view, selected) = view(&scene);
        let point = Vec3::new(-45.0, -45.0, 0.0);
        scene.click(Tool::Area, &selected, &view, screen_of(&view, point));

        // Halfway between grid points, more than the pick radius from any.
        let gap = screen_of(&view, Vec3::new(-40.0, -40.0, 0.0));
        let hit = scene.click(Tool::Area, &selected, &view, gap);

        assert_eq!(hit, None);
        assert_eq!(scene.measurement, [point]);
        assert_eq!(scene.picked.map(|hit| hit.position), Some(point));
    }

    #[test]
    fn hidden_tiles_cannot_be_picked() {
        let mut scene = scene(vec![tile("a.laz")]);
        let (view, _) = view(&scene);
        // A hidden tile has no selected nodes.
        let selected = vec![Vec::new()];
        let top = Vec3::new(5.0, 5.0, 20.0);

        assert_eq!(
            scene.click(Tool::Inspect, &selected, &view, screen_of(&view, top)),
            None
        );
    }

    /// Runs one egui frame in which `key` is pressed, calling
    /// [`Scene::tool_keys`].
    fn press(scene: &mut Scene, key: egui::Key) {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            events: vec![egui::Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        ctx.run_ui(input, |ui| scene.tool_keys(ui.ctx()))
            .drop_without_applying_deltas();
    }

    #[test]
    fn backspace_removes_the_last_point_and_escape_clears() {
        let mut scene = scene(vec![tile("a.laz")]);
        let (view, selected) = view(&scene);
        for x in [-45.0, -35.0, -25.0] {
            let point = Vec3::new(x, -45.0, 0.0);
            scene.click(Tool::Distance, &selected, &view, screen_of(&view, point));
        }

        press(&mut scene, egui::Key::Backspace);
        assert_eq!(scene.measurement.len(), 2);
        assert!(scene.picked.is_some());

        press(&mut scene, egui::Key::Escape);
        assert!(scene.measurement.is_empty());
        assert_eq!(scene.picked, None);
    }

    #[test]
    fn frozen_lod_keeps_its_selection_while_the_camera_moves() {
        let mut scene = scene(vec![tile("a.laz")]);
        let mut view = ViewSettings::new(String::new());
        view.freeze_lod = true;
        let near = scene.camera.view_proj(1.0);

        let frozen = scene.frame_selection(near, 600.0, &mut view);
        assert!(view.lod_stats.select_time.is_some());

        // Looking away from the scene would select nothing, but the selection
        // made before stays, and costs no selection time.
        scene.camera.yaw += std::f32::consts::PI;
        scene.camera.target += Vec3::new(0.0, 0.0, 5_000.0);
        let away = scene.camera.view_proj(1.0);
        let kept = scene.frame_selection(away, 600.0, &mut view);
        assert_eq!(kept.per_tile, frozen.per_tile);
        assert!(view.lod_stats.select_time.is_none());

        view.freeze_lod = false;
        let fresh = scene.frame_selection(away, 600.0, &mut view);
        assert!(scene.frozen.is_none());
        assert_eq!(fresh.points, 0);
    }

    #[test]
    fn deepest_is_the_deepest_level_of_any_tile() {
        let scene = scene(vec![tile("a.laz"), tile("b.laz")]);
        let expected = scene.data.tiles[0].octree.stats().max_depth;

        assert_eq!(scene.deepest(), expected);
        assert!(scene.deepest() > 0);
    }

    #[test]
    fn a_new_scene_starts_without_measurements_and_all_tiles_visible() {
        let scene = scene(vec![tile("a.laz"), tile("b.laz")]);

        assert_eq!(scene.visible, [true, true]);
        assert!(scene.picked.is_none() && scene.measurement.is_empty());
        assert!(scene.frozen.is_none());
    }

    #[test]
    fn scenes_are_named_by_their_file_or_tile_count() {
        let one = scene(vec![tile("data/PNOA_tile.laz")]);
        let two = scene(vec![tile("a.laz"), tile("b.laz")]);

        assert_eq!(scene_name(&one.data), "PNOA_tile.laz");
        assert_eq!(scene_name(&two.data), "2 tiles");
    }

    #[test]
    fn file_names_drop_directories() {
        let paths = [PathBuf::from("/data/a.laz"), PathBuf::from("b.LAS")];

        assert_eq!(file_names(&paths), "a.laz, b.LAS");
        assert_eq!(file_name(Path::new("/")), "/");
    }

    #[test]
    fn progress_fraction_handles_an_empty_load() {
        assert_eq!(fraction(0, 0), 0.0);
        assert_eq!(fraction(25, 100), 0.25);
        assert_eq!(fraction(100, 100), 1.0);
    }

    #[test]
    fn missing_values_show_a_dash() {
        assert_eq!(format_or_dash(None, 2, " ms"), "–");
        assert_eq!(format_or_dash(Some(16.666), 2, " ms"), "16.67 ms");
        assert_eq!(format_or_dash(Some(59.6), 0, ""), "60");
    }
}
