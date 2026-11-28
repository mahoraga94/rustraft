mod generator;
mod mesh;
pub mod bmap;
pub mod osmtoworld;
pub mod save;

pub use mesh::Vertex;

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::mpsc::{self, Receiver, SyncSender, TrySendError},
    thread::{self, JoinHandle},
};

use crate::math::{Aabb, Vec3};

// ============================================================
// WORLD DIMENSIONS
// 1024 vertical blocks: deep underground to a high sky ceiling.
// Eight 128-block mesh sections limit per-chunk draw overhead.
// index 0 == Y -384, sea level == Y 0, top == Y +640
// ============================================================
pub const CHUNK_SIZE: usize = 16;
pub const SECTION_HEIGHT: usize = 128;
pub const SECTIONS_PER_CHUNK: usize = 8;
pub const CHUNK_HEIGHT: usize = SECTION_HEIGHT * SECTIONS_PER_CHUNK; // 1024

pub const WORLD_MIN_Y: i32 = -384;
pub const WORLD_MAX_Y: i32 = WORLD_MIN_Y + CHUNK_HEIGHT as i32; // +640
pub const SEA_LEVEL: i32 = 0;

#[inline(always)]
pub fn index_to_y(index: usize) -> i32 {
    index as i32 + WORLD_MIN_Y
}

#[inline(always)]
pub fn y_to_index(y: i32) -> usize {
    (y - WORLD_MIN_Y) as usize
}

pub const CHUNK_AREA: usize = CHUNK_SIZE * CHUNK_SIZE;
pub const CHUNK_VOLUME: usize = CHUNK_AREA * CHUNK_HEIGHT;

pub const LOAD_RADIUS: i32 = 4;
pub const UNLOAD_RADIUS: i32 = 5;

const JOB_QUEUE_CAPACITY: usize = 2;
const MAX_RESULTS_PER_FRAME: usize = 2;

pub const AIR: u8 = 0;
pub const GRASS: u8 = 1;
pub const DIRT: u8 = 2;
pub const STONE: u8 = 3;
pub const WOOD: u8 = 4;
pub const LEAVES: u8 = 5;
pub const MUD: u8 = 6;
pub const SAND: u8 = 7;
pub const GRAVEL: u8 = 8;
pub const GRANITE: u8 = 9;
pub const BASALT: u8 = 10;
pub const MOSSY_STONE: u8 = 11;
pub const CRYSTAL: u8 = 12;
pub const WATER: u8 = 13;
pub const SNOW: u8 = 14;
pub const CLAY: u8 = 15;
pub const SANDSTONE: u8 = 16;
pub const RED_SAND: u8 = 17;
pub const RED_SANDSTONE: u8 = 18;
pub const TERRACOTTA: u8 = 19;
pub const ORANGE_TERRACOTTA: u8 = 20;
pub const DEEPSLATE: u8 = 21;
pub const TUFF: u8 = 22;
pub const ANDESITE: u8 = 23;
pub const DIORITE: u8 = 24;
pub const OBSIDIAN: u8 = 25;
pub const MAGMA: u8 = 26;
pub const ICE: u8 = 27;
pub const PACKED_ICE: u8 = 28;
pub const PODZOL: u8 = 29;
pub const MYCELIUM: u8 = 30;
pub const CALCITE: u8 = 31;
pub const SLATE: u8 = 32;
pub const UMBER: u8 = 33;
pub const PRISMARINE: u8 = 34;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChunkCoord {
    pub x: i32,
    pub z: i32,
}

impl ChunkCoord {
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }

    #[inline]
    pub fn distance_chebyshev(self, other: Self) -> i32 {
        let dx = (self.x as i64 - other.x as i64).abs();
        let dz = (self.z as i64 - other.z as i64).abs();
        dx.max(dz).min(i32::MAX as i64) as i32
    }
}

#[derive(Clone, Copy, Default)]
pub struct DrawRange {
    pub first: i32,
    pub count: i32,
}

/// One vertical slice, with its OWN bounds so the frustum can
/// reject caves you cannot see.
pub struct MeshSection {
    pub bounds: Aabb,
    pub opaque: DrawRange,
    pub grass: DrawRange,
    pub water: DrawRange,
}

pub struct ChunkMesh {
    pub coord: ChunkCoord,
    pub vertices: Vec<Vertex>,
    pub sections: Vec<MeshSection>,
}

pub(super) struct GeneratedChunk {
    pub coord: ChunkCoord,
    pub voxels: Vec<u8>,
    pub mesh: ChunkMesh,
}

struct LoadedChunk {
    voxels: Vec<u8>,
}

// ============================================================
// VOXEL RAYCAST (Amanatides & Woo DDA)
// Walks exact cell boundaries, so the face normal is always right.
// ============================================================
#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    /// Solid cell that was hit, in LOCAL coordinates.
    pub block: [i32; 3],
    /// Outward face normal — where a new block would go.
    pub normal: [i32; 3],
    pub distance: f32,
}

impl RayHit {
    #[inline]
    pub fn place_cell(&self) -> [i32; 3] {
        [
            self.block[0] + self.normal[0],
            self.block[1] + self.normal[1],
            self.block[2] + self.normal[2],
        ]
    }
}

#[inline]
fn selectable(id: u8) -> bool {
    id != AIR && id != WATER
}

pub struct World {
    pub seed: u64,
    pub origin_chunk: ChunkCoord,
    pub spawn_position: Vec3,
    loaded: HashMap<ChunkCoord, LoadedChunk>,
    offsets: Vec<ChunkCoord>,
    request_queue: VecDeque<ChunkCoord>,
    pending: HashSet<ChunkCoord>,
    ready: VecDeque<ChunkMesh>,
    evicted: VecDeque<ChunkCoord>,
    remove_scratch: Vec<ChunkCoord>,
    job_tx: Option<SyncSender<ChunkCoord>>,
    result_rx: Receiver<GeneratedChunk>,
    worker: Option<JoinHandle<()>>,
    queue_center: Option<ChunkCoord>,

    /// Chunks whose voxels changed and need a fresh mesh.
    remesh: VecDeque<ChunkCoord>,
    /// Player AABB, refreshed each frame so placement can never
    /// seal you inside a block.
    player_box: Option<(Vec3, f32, f32)>,
    /// Immutable OSM source retained for deterministic neighbor regeneration
    /// during edits/remeshing, not only for the initial streaming worker.
    osm: Option<std::sync::Arc<osmtoworld::OsmWorld>>,
    /// Immutable country-scale BMAP raster shared by every chunk worker.
    bmap: Option<std::sync::Arc<bmap::BmapWorld>>,
}

impl World {
    /// Start the ordinary deterministic procedural world.
    pub fn new(seed: u64, origin_chunk: ChunkCoord) -> Self {
        Self::new_with_sources(seed, origin_chunk, None, None)
    }

    /// Start a world imported from one immutable OSM PBF data set.
    pub fn new_osm(
        seed: u64,
        origin_chunk: ChunkCoord,
        osm: std::sync::Arc<osmtoworld::OsmWorld>,
    ) -> Self {
        Self::new_with_sources(seed, origin_chunk, Some(osm), None)
    }

    /// Start a finite country world from one immutable BMAP v2 raster.
    pub fn new_bmap(
        seed: u64,
        origin_chunk: ChunkCoord,
        map: std::sync::Arc<bmap::BmapWorld>,
    ) -> Self {
        Self::new_with_sources(seed, origin_chunk, None, Some(map))
    }

    fn new_with_sources(
        seed: u64,
        origin_chunk: ChunkCoord,
        osm: Option<std::sync::Arc<osmtoworld::OsmWorld>>,
        bmap: Option<std::sync::Arc<bmap::BmapWorld>>,
    ) -> Self {
        println!("[WORLD] Starting streaming engine...");

        let (job_tx, job_rx) =
            mpsc::sync_channel::<ChunkCoord>(JOB_QUEUE_CAPACITY);
        let (result_tx, result_rx) = mpsc::channel::<GeneratedChunk>();
        let worker_osm = osm.clone();
        let worker_bmap = bmap.clone();

        let worker = thread::Builder::new()
            .name("rustraft-world".to_owned())
            .spawn(move || {
                while let Ok(coord) = job_rx.recv() {
                    let generated = if let Some(ref imported) = worker_osm {
                        osmtoworld::generate_chunk(seed, coord, imported)
                    } else if let Some(ref map) = worker_bmap {
                        generator::generate_chunk_bmap(seed, coord, map)
                    } else {
                        generator::generate_chunk(seed, coord)
                    };
                    if result_tx.send(generated).is_err() {
                        break;
                    }
                }
            })
            .expect("Could not start terrain worker");

        let mut offsets = Vec::with_capacity(
            ((LOAD_RADIUS * 2 + 1) * (LOAD_RADIUS * 2 + 1)) as usize,
        );
        for z in -LOAD_RADIUS..=LOAD_RADIUS {
            for x in -LOAD_RADIUS..=LOAD_RADIUS {
                offsets.push(ChunkCoord::new(x, z));
            }
        }
        offsets.sort_unstable_by_key(|c| c.x * c.x + c.z * c.z);

        let chunk_base_x = origin_chunk.x as i64 * CHUNK_SIZE as i64;
        let chunk_base_z = origin_chunk.z as i64 * CHUNK_SIZE as i64;
        let center_x = chunk_base_x + 8;
        let center_z = chunk_base_z + 8;
        let spawn_position = if let Some(ref imported) = osm {
            let (spawn_x, spawn_z, surface) = imported.spawn();
            Vec3::new(
                spawn_x - chunk_base_x as f32 + 0.5,
                surface as f32 + 1.05,
                spawn_z - chunk_base_z as f32 + 0.5,
            )
        } else if let Some(ref map) = bmap {
            let (spawn_x, spawn_z, surface) = map.spawn();
            Vec3::new(
                (spawn_x - chunk_base_x) as f32 + 0.5,
                surface as f32 + 1.05,
                (spawn_z - chunk_base_z) as f32 + 0.5,
            )
        } else {
            let (spawn_x, spawn_z, surface) = generator::highest_spawn(seed, center_x, center_z);
            Vec3::new(
                (spawn_x - chunk_base_x) as f32 + 0.5,
                surface as f32 + 1.05,
                (spawn_z - chunk_base_z) as f32 + 0.5,
            )
        };

        if let Some(ref imported) = osm {
            println!("[WORLD] OSM PBF mode active: {}", imported.source);
        }
        if let Some(ref map) = bmap {
            let (nx, ny) = map.dimensions();
            let (sx, sz) = map.metric_cell_size();
            println!("[WORLD] BMAP country mode active: {}", map.country());
            println!("[WORLD] Raster: {nx} x {ny}, cells {:.0} x {:.0} m, {:.0} m/voxel", sx, sz, bmap::METERS_PER_BLOCK);
            println!("[WORLD] Spawn selected from a high-suitability, low-slope raster cell.");
            if map.approximate_profile() {
                println!("[WORLD] This BMAP profile is procedural/approximate, not surveyed terrain.");
            }
            println!("[WORLD] Outside the national polygon: ocean floor + sea water to Y={SEA_LEVEL}.");
        }
        println!("[WORLD] Background worker online.");
        println!(
            "[WORLD] Vertical span: Y {} .. {} (sea level {})",
            WORLD_MIN_Y, WORLD_MAX_Y, SEA_LEVEL
        );
        println!(
            "[WORLD] {} sections of {} blocks per chunk",
            SECTIONS_PER_CHUNK, SECTION_HEIGHT
        );
        println!("[WORLD] Load radius: {}", LOAD_RADIUS);
        println!("[WORLD] Unload radius: {}", UNLOAD_RADIUS);

        Self {
            seed,
            origin_chunk,
            spawn_position,
            loaded: HashMap::with_capacity(128),
            offsets,
            request_queue: VecDeque::with_capacity(128),
            pending: HashSet::with_capacity(16),
            ready: VecDeque::with_capacity(8),
            evicted: VecDeque::with_capacity(32),
            remove_scratch: Vec::with_capacity(32),
            job_tx: Some(job_tx),
            result_rx,
            worker: Some(worker),
            queue_center: None,
            remesh: VecDeque::with_capacity(8),
            player_box: None,
            osm,
            bmap,
        }
    }

    // --------------------------------------------------------
    // STREAMING
    // --------------------------------------------------------
    pub fn rebase_player(&mut self, position: &mut Vec3) {
        let shift_x = (position.x.floor() as i64)
            .div_euclid(CHUNK_SIZE as i64);
        let shift_z = (position.z.floor() as i64)
            .div_euclid(CHUNK_SIZE as i64);

        if shift_x == 0 && shift_z == 0 {
            return;
        }

        position.x -= (shift_x * CHUNK_SIZE as i64) as f32;
        position.z -= (shift_z * CHUNK_SIZE as i64) as f32;

        self.origin_chunk.x =
            self.origin_chunk.x.wrapping_add(shift_x as i32);
        self.origin_chunk.z =
            self.origin_chunk.z.wrapping_add(shift_z as i32);
    }

    #[inline]
    fn center_for_player(&self, x: f32, z: f32) -> ChunkCoord {
        let cx = (x.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        let cz = (z.floor() as i64).div_euclid(CHUNK_SIZE as i64) as i32;
        ChunkCoord::new(
            self.origin_chunk.x.wrapping_add(cx),
            self.origin_chunk.z.wrapping_add(cz),
        )
    }

    fn refresh_requests(&mut self, center: ChunkCoord) {
        if self.queue_center == Some(center) {
            return;
        }
        self.queue_center = Some(center);
        self.request_queue.clear();

        for offset in &self.offsets {
            let coord = ChunkCoord::new(
                center.x.wrapping_add(offset.x),
                center.z.wrapping_add(offset.z),
            );
            if !self.loaded.contains_key(&coord)
                && !self.pending.contains(&coord)
            {
                self.request_queue.push_back(coord);
            }
        }
    }

    fn schedule_jobs(&mut self) {
        let Some(sender) = self.job_tx.as_ref() else { return };
        loop {
            let Some(coord) = self.request_queue.front().copied() else {
                break;
            };
            if self.loaded.contains_key(&coord)
                || self.pending.contains(&coord)
            {
                self.request_queue.pop_front();
                continue;
            }
            match sender.try_send(coord) {
                Ok(()) => {
                    self.request_queue.pop_front();
                    self.pending.insert(coord);
                }
                Err(TrySendError::Full(_)) => break,
                Err(TrySendError::Disconnected(_)) => break,
            }
        }
    }

    fn receive_results(&mut self, center: ChunkCoord) {
        for _ in 0..MAX_RESULTS_PER_FRAME {
            let generated = match self.result_rx.try_recv() {
                Ok(chunk) => chunk,
                Err(_) => break,
            };
            self.pending.remove(&generated.coord);
            if generated.coord.distance_chebyshev(center) > UNLOAD_RADIUS {
                continue;
            }
            let GeneratedChunk { coord, voxels, mesh } = generated;
            self.loaded.insert(coord, LoadedChunk { voxels });
            self.ready.push_back(mesh);
        }
    }

    fn evict_distant(&mut self, center: ChunkCoord) {
        self.remove_scratch.clear();
        for coord in self.loaded.keys().copied() {
            if coord.distance_chebyshev(center) > UNLOAD_RADIUS {
                self.remove_scratch.push(coord);
            }
        }
        while let Some(coord) = self.remove_scratch.pop() {
            self.loaded.remove(&coord);
            self.evicted.push_back(coord);
        }
        let loaded = &self.loaded;
        self.ready.retain(|mesh| loaded.contains_key(&mesh.coord));
        self.remesh.retain(|c| loaded.contains_key(c));
    }

    pub fn update_streaming(&mut self, player_x: f32, player_z: f32) {
        let center = self.center_for_player(player_x, player_z);
        self.refresh_requests(center);
        self.receive_results(center);
        self.evict_distant(center);
        self.schedule_jobs();
    }

    #[inline]
    pub fn take_ready_chunk(&mut self) -> Option<ChunkMesh> {
        self.ready.pop_front()
    }

    #[inline]
    pub fn take_evicted_chunk(&mut self) -> Option<ChunkCoord> {
        self.evicted.pop_front()
    }

    #[inline]
    pub fn loaded_count(&self) -> usize {
        self.loaded.len()
    }

    #[inline]
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    // --------------------------------------------------------
    // BLOCK ACCESS (world Y is signed)
    // --------------------------------------------------------
    #[inline]
    fn resolve(&self, x: f32, y: f32, z: f32) -> Option<(ChunkCoord, usize)> {
        let by = y.floor() as i64;
        if by < WORLD_MIN_Y as i64 || by >= WORLD_MAX_Y as i64 {
            return None;
        }
        let iy = (by - WORLD_MIN_Y as i64) as usize;

        let gx = self.origin_chunk.x as i64 * CHUNK_SIZE as i64
            + x.floor() as i64;
        let gz = self.origin_chunk.z as i64 * CHUNK_SIZE as i64
            + z.floor() as i64;

        let coord = ChunkCoord::new(
            gx.div_euclid(CHUNK_SIZE as i64) as i32,
            gz.div_euclid(CHUNK_SIZE as i64) as i32,
        );
        let lx = gx.rem_euclid(CHUNK_SIZE as i64) as usize;
        let lz = gz.rem_euclid(CHUNK_SIZE as i64) as usize;
        Some((coord, iy * CHUNK_AREA + lz * CHUNK_SIZE + lx))
    }

    fn block_at_world_checked(&self, x: f32, y: f32, z: f32) -> Option<u8> {
        let by = y.floor() as i64;
        if by < WORLD_MIN_Y as i64 {
            return Some(STONE); // world floor
        }
        if by >= WORLD_MAX_Y as i64 {
            return Some(AIR);
        }
        let (coord, index) = self.resolve(x, y, z)?;
        self.loaded.get(&coord)?.voxels.get(index).copied()
    }

    #[inline]
    pub fn block_at_world(&self, x: f32, y: f32, z: f32) -> u8 {
        self.block_at_world_checked(x, y, z).unwrap_or(AIR)
    }

    /// True when a saved player position is buried below the current terrain.
    /// This catches stale saves from earlier terrain/cave generators without
    /// resetting ordinary surface or sky-island positions.
    pub fn position_is_below_surface(&self, position: Vec3) -> bool {
        let gx = self.origin_chunk.x as i64 * CHUNK_SIZE as i64
            + position.x.floor() as i64;
        let gz = self.origin_chunk.z as i64 * CHUNK_SIZE as i64
            + position.z.floor() as i64;
        let surface = if let Some(ref map) = self.bmap {
            generator::surface_height_bmap(self.seed, gx, gz, map)
        } else {
            generator::surface_height(self.seed, gx, gz)
        };
        position.y < surface as f32 - 3.0
    }

    #[inline]
    pub fn is_water_at_world(&self, x: f32, y: f32, z: f32) -> bool {
        self.block_at_world_checked(x, y, z) == Some(WATER)
    }

    pub fn collides_player(
        &self,
        feet: Vec3,
        radius: f32,
        height: f32,
    ) -> bool {
        let x0 = (feet.x - radius + 0.001).floor() as i32;
        let x1 = (feet.x + radius - 0.001).floor() as i32;
        let z0 = (feet.z - radius + 0.001).floor() as i32;
        let z1 = (feet.z + radius - 0.001).floor() as i32;
        let y0 = (feet.y + 0.001).floor() as i32;
        let y1 = (feet.y + height - 0.001).floor() as i32;

        for y in y0..=y1 {
            for z in z0..=z1 {
                for x in x0..=x1 {
                    match self.block_at_world_checked(
                        x as f32 + 0.5,
                        y as f32 + 0.5,
                        z as f32 + 0.5,
                    ) {
                        None => return true,
                        Some(AIR | WATER) => {}
                        Some(_) => return true,
                    }
                }
            }
        }
        false
    }

    // --------------------------------------------------------
    // PLAYER FOOTPRINT (for safe placement)
    // --------------------------------------------------------
    #[inline]
    pub fn set_player_box(&mut self, feet: Vec3, radius: f32, height: f32) {
        self.player_box = Some((feet, radius, height));
    }

    fn intersects_player(&self, cell: [i32; 3]) -> bool {
        let Some((feet, radius, height)) = self.player_box else {
            return false;
        };
        let c = [cell[0] as f32, cell[1] as f32, cell[2] as f32];
        let eps = 0.002;
        c[0] + 1.0 > feet.x - radius + eps
            && c[0] < feet.x + radius - eps
            && c[2] + 1.0 > feet.z - radius + eps
            && c[2] < feet.z + radius - eps
            && c[1] + 1.0 > feet.y + eps
            && c[1] < feet.y + height - eps
    }

    // --------------------------------------------------------
    // RAYCAST
    // --------------------------------------------------------
    pub fn raycast(
        &self,
        origin: Vec3,
        direction: Vec3,
        max_distance: f32,
    ) -> Option<RayHit> {
        let d = direction.normalized();
        if d.dot(d) < 0.5 {
            return None;
        }

        let o = [origin.x, origin.y, origin.z];
        let dv = [d.x, d.y, d.z];

        let mut cell = [
            o[0].floor() as i32,
            o[1].floor() as i32,
            o[2].floor() as i32,
        ];

        // Starting inside a solid block: immediate hit, no placeable face.
        if selectable(self.block_at_world(
            cell[0] as f32 + 0.5,
            cell[1] as f32 + 0.5,
            cell[2] as f32 + 0.5,
        )) {
            return Some(RayHit {
                block: cell,
                normal: [0, 0, 0],
                distance: 0.0,
            });
        }

        let mut step = [0_i32; 3];
        let mut t_delta = [f32::INFINITY; 3];
        let mut t_max = [f32::INFINITY; 3];

        for i in 0..3 {
            if dv[i].abs() > 1.0e-8 {
                step[i] = if dv[i] > 0.0 { 1 } else { -1 };
                t_delta[i] = (1.0 / dv[i]).abs();
                let boundary = if step[i] > 0 {
                    cell[i] as f32 + 1.0
                } else {
                    cell[i] as f32
                };
                t_max[i] = (boundary - o[i]) / dv[i];
            }
        }

        let mut normal = [0_i32; 3];

        for _ in 0..512 {
            let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
                0
            } else if t_max[1] <= t_max[2] {
                1
            } else {
                2
            };

            let travelled = t_max[axis];
            if travelled > max_distance {
                return None;
            }

            cell[axis] += step[axis];
            t_max[axis] += t_delta[axis];
            normal = [0, 0, 0];
            normal[axis] = -step[axis];

            if cell[1] < WORLD_MIN_Y {
                return None;
            }
            if cell[1] >= WORLD_MAX_Y {
                continue;
            }

            let id = self.block_at_world(
                cell[0] as f32 + 0.5,
                cell[1] as f32 + 0.5,
                cell[2] as f32 + 0.5,
            );
            if selectable(id) {
                return Some(RayHit {
                    block: cell,
                    normal,
                    distance: travelled,
                });
            }
        }

        None
    }

    // --------------------------------------------------------
    // EDITING
    // --------------------------------------------------------
    fn write_block(&mut self, cell: [i32; 3], id: u8) -> bool {
        if cell[1] < WORLD_MIN_Y || cell[1] >= WORLD_MAX_Y {
            return false;
        }
        let Some((coord, index)) = self.resolve(
            cell[0] as f32 + 0.5,
            cell[1] as f32 + 0.5,
            cell[2] as f32 + 0.5,
        ) else {
            return false;
        };

        let Some(chunk) = self.loaded.get_mut(&coord) else {
            return false;
        };
        if chunk.voxels[index] == id {
            return false;
        }
        chunk.voxels[index] = id;

        if !self.remesh.contains(&coord) {
            self.remesh.push_back(coord);
        }

        // Border edits change the neighbour's face culling too.
        let lx = index % CHUNK_SIZE;
        let lz = (index / CHUNK_SIZE) % CHUNK_SIZE;
        let neighbours = [
            (lx == 0, ChunkCoord::new(coord.x - 1, coord.z)),
            (lx == CHUNK_SIZE - 1, ChunkCoord::new(coord.x + 1, coord.z)),
            (lz == 0, ChunkCoord::new(coord.x, coord.z - 1)),
            (lz == CHUNK_SIZE - 1, ChunkCoord::new(coord.x, coord.z + 1)),
        ];
        for (needed, n) in neighbours {
            if needed
                && self.loaded.contains_key(&n)
                && !self.remesh.contains(&n)
            {
                self.remesh.push_back(n);
            }
        }
        true
    }

    /// Remove the targeted block. Returns the removed id.
    pub fn break_block(&mut self, cell: [i32; 3]) -> Option<u8> {
        let id = self.block_at_world(
            cell[0] as f32 + 0.5,
            cell[1] as f32 + 0.5,
            cell[2] as f32 + 0.5,
        );
        if !selectable(id) {
            return None;
        }
        if self.write_block(cell, AIR) {
            Some(id)
        } else {
            None
        }
    }

    /// Is this placement legal right now?
    pub fn can_place(&self, cell: [i32; 3], id: u8) -> bool {
        if id == AIR || id == WATER {
            return false;
        }
        if cell[1] < WORLD_MIN_Y || cell[1] >= WORLD_MAX_Y {
            return false;
        }
        let existing = self.block_at_world(
            cell[0] as f32 + 0.5,
            cell[1] as f32 + 0.5,
            cell[2] as f32 + 0.5,
        );
        if existing != AIR && existing != WATER {
            return false;
        }
        !self.intersects_player(cell)
    }

    /// Place `id` into `cell`. The caller passes the id of the block
    /// that was hit, so you always build with what you point at.
    pub fn place_block(&mut self, cell: [i32; 3], id: u8) -> bool {
        if !self.can_place(cell, id) {
            return false;
        }
        self.write_block(cell, id)
    }

    // --------------------------------------------------------
    // REMESHING
    // Rebuilds from STORED voxels (never regenerates), so edits
    // survive. Border columns come from loaded neighbours when
    // available, otherwise from fresh generation.
    // --------------------------------------------------------
    fn rebuild_padded(&self, coord: ChunkCoord) -> Vec<u8> {
        use generator::{PAD, PADDED_SIDE};

        let side = PADDED_SIDE;
        let mut padded = vec![AIR; side * side * CHUNK_HEIGHT];

        // Interior: straight copy of the live voxels.
        if let Some(chunk) = self.loaded.get(&coord) {
            for y in 0..CHUNK_HEIGHT {
                for z in 0..CHUNK_SIZE {
                    let src = y * CHUNK_AREA + z * CHUNK_SIZE;
                    let dst = y * side * side + (z + PAD) * side + PAD;
                    padded[dst..dst + CHUNK_SIZE]
                        .copy_from_slice(&chunk.voxels[src..src + CHUNK_SIZE]);
                }
            }
        }

        // Border ring.
        let base_x = coord.x as i64 * CHUNK_SIZE as i64;
        let base_z = coord.z as i64 * CHUNK_SIZE as i64;
        let mut cache: HashMap<ChunkCoord, Vec<u8>> = HashMap::new();

        for pz in 0..side {
            for px in 0..side {
                let inside = px >= PAD
                    && px < PAD + CHUNK_SIZE
                    && pz >= PAD
                    && pz < PAD + CHUNK_SIZE;
                if inside {
                    continue;
                }

                let gx = base_x + px as i64 - PAD as i64;
                let gz = base_z + pz as i64 - PAD as i64;
                let nc = ChunkCoord::new(
                    gx.div_euclid(CHUNK_SIZE as i64) as i32,
                    gz.div_euclid(CHUNK_SIZE as i64) as i32,
                );
                let lx = gx.rem_euclid(CHUNK_SIZE as i64) as usize;
                let lz = gz.rem_euclid(CHUNK_SIZE as i64) as usize;

                let column: &[u8] = if let Some(c) = self.loaded.get(&nc) {
                    &c.voxels
                } else {
                    if !cache.contains_key(&nc) {
                        let generated = if let Some(ref imported) = self.osm {
                            osmtoworld::generate_chunk(self.seed, nc, imported).voxels
                        } else if let Some(ref map) = self.bmap {
                            generator::generate_chunk_bmap(self.seed, nc, map).voxels
                        } else {
                            generator::generate_chunk(self.seed, nc).voxels
                        };
                        cache.insert(nc, generated);
                    }
                    cache.get(&nc).expect("neighbor chunk cache entry was inserted")
                };

                for y in 0..CHUNK_HEIGHT {
                    padded[y * side * side + pz * side + px] =
                        column[y * CHUNK_AREA + lz * CHUNK_SIZE + lx];
                }
            }
        }

        padded
    }

    /// One remesh per call, so a burst of edits cannot stall a frame.
    pub fn take_remeshed_chunk(&mut self) -> Option<ChunkMesh> {
        let coord = self.remesh.pop_front()?;
        if !self.loaded.contains_key(&coord) {
            return None;
        }
        let padded = self.rebuild_padded(coord);
        Some(mesh::build_chunk(self.seed, coord, &padded))
    }

    #[inline]
    pub fn remesh_pending(&self) -> usize {
        self.remesh.len()
    }
}

impl Drop for World {
    fn drop(&mut self) {
        self.job_tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

