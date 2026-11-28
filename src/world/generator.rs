use super::{
    bmap::{self, BmapWorld, BmapSample, METERS_PER_BLOCK},
    index_to_y, y_to_index, ChunkCoord, ChunkMesh, GeneratedChunk,
    CHUNK_HEIGHT, CHUNK_SIZE, SEA_LEVEL, WORLD_MAX_Y, WORLD_MIN_Y,
    AIR, ANDESITE, BASALT, CALCITE, CLAY, CRYSTAL, DEEPSLATE, DIORITE,
    DIRT, GRANITE, GRASS, GRAVEL, ICE, LEAVES, MAGMA, MOSSY_STONE, MUD,
    MYCELIUM, OBSIDIAN, ORANGE_TERRACOTTA, PACKED_ICE, PODZOL,
    PRISMARINE, RED_SAND, RED_SANDSTONE, SAND, SANDSTONE, SLATE, SNOW,
    STONE, TERRACOTTA, TUFF, UMBER, WATER, WOOD,
};

// ============================================================
// PADDING & CONSTANTS
// ============================================================
pub(super) const PAD: usize = 6;
pub(super) const PADDED_SIDE: usize = CHUNK_SIZE + PAD * 2;
const PADDED_AREA: usize = PADDED_SIDE * PADDED_SIDE;
const PADDED_VOLUME: usize = PADDED_AREA * CHUNK_HEIGHT;

const FLOOR_Y: i32 = WORLD_MIN_Y + 4;
const CEIL_Y: i32 = WORLD_MAX_Y - 6;
const SPAWN_RADIUS: f64 = 24.0;
const SPAWN_CAVE_EXCLUSION: f64 = 46.0;
const KARST_CELL: i64 = 320;
const KARST_REACH: i64 = 84;

#[inline]
fn tag(label: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for &b in label {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

// ============================================================
// NOISE PRIMITIVES (2D utility fields + true isotropic 3D volumes)
// ============================================================
#[inline(always)]
fn hash2(seed: u64, x: i64, z: i64) -> u64 {
    let mut h = (seed as u64) ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (z as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    h ^ (h >> 32)
}

#[inline(always)]
fn rand2(seed: u64, x: i64, z: i64) -> f64 {
    ((hash2(seed, x, z) >> 11) as f64 / 4_503_599_627_370_496.0) - 1.0
}

#[inline(always)]
fn fade(t: f64) -> f64 { t * t * (3.0 - 2.0 * t) }
#[inline(always)]
fn lerp(a: f64, b: f64, t: f64) -> f64 { a + (b - a) * t }
#[inline(always)]
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn noise2(x: f64, z: f64, freq: f64, seed: u64) -> f64 {
    let px = x * freq;
    let pz = z * freq;
    let ix = px.floor() as i64;
    let iz = pz.floor() as i64;
    let tx = fade(px - ix as f64);
    let tz = fade(pz - iz as f64);
    lerp(
        lerp(rand2(seed, ix, iz), rand2(seed, ix + 1, iz), tx),
        lerp(rand2(seed, ix, iz + 1), rand2(seed, ix + 1, iz + 1), tx),
        tz,
    )
}

fn fbm2(x: f64, z: f64, freq: f64, octaves: u32, seed: u64) -> f64 {
    let (mut f, mut a, mut total, mut norm) = (freq, 1.0, 0.0, 0.0);
    for i in 0..octaves {
        total += noise2(x, z, f, seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))) * a;
        norm += a;
        f *= 2.03;
        a *= 0.5;
    }
    total / norm
}

fn ridged2(x: f64, z: f64, freq: f64, octaves: u32, seed: u64) -> f64 {
    let (mut f, mut a, mut total, mut norm) = (freq, 1.0, 0.0, 0.0);
    for i in 0..octaves {
        let v = 1.0 - noise2(x, z, f, seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))).abs();
        total += v * v * a;
        norm += a;
        f *= 2.03;
        a *= 0.5;
    }
    total / norm
}

// A jittered cellular island field. Every cell owns one deterministic island;
// overlapping edge fields naturally form archipelagos and irregular coastlines.
fn island_field(
    seed: u64,
    x: f64,
    z: f64,
    spacing: f64,
    min_radius: f64,
    max_radius: f64,
) -> f64 {
    let warp_x = noise2(x, z, 1.0 / (spacing * 5.5), seed ^ tag(b"island-warp-x"))
        * spacing * 0.11;
    let warp_z = noise2(x, z, 1.0 / (spacing * 5.5), seed ^ tag(b"island-warp-z"))
        * spacing * 0.11;
    let px = x + warp_x;
    let pz = z + warp_z;
    let cell_x = (px / spacing).floor() as i64;
    let cell_z = (pz / spacing).floor() as i64;
    let coast_warp = noise2(x, z, 0.0017, seed ^ tag(b"island-coast")) * 72.0;
    let mut best: f64 = 0.0;

    for dz in -1_i64..=1 {
        for dx in -1_i64..=1 {
            let cx = cell_x + dx;
            let cz = cell_z + dz;
            let h = hash2(seed, cx, cz);
            let jx = rand2(seed ^ tag(b"island-jitter-x"), cx, cz) * spacing * 0.32;
            let jz = rand2(seed ^ tag(b"island-jitter-z"), cx, cz) * spacing * 0.32;
            let center_x = (cx as f64 + 0.5) * spacing + jx;
            let center_z = (cz as f64 + 0.5) * spacing + jz;
            let size = ((h >> 8) & 0xFFFF) as f64 / 65_535.0;
            let radius = min_radius + (max_radius - min_radius) * size;
            let distance = (px - center_x).hypot(pz - center_z) + coast_warp;
            let island = 1.0 - smoothstep(radius * 0.78, radius * 1.20, distance);
            best = best.max(island);
        }
    }
    best
}

#[inline]
fn continentalness(seed: u64, x: f64, z: f64) -> f64 {
    // Hierarchical continent field.
    // A jittered elliptical plate lattice gives continents a predictable large
    // spatial scale and a controlled land/ocean ratio. Domain warp and two
    // coast-fracture bands remove the obvious cellular outline.
    const CELL: f64 = 42_000.0;
    let warp_x = fbm2(x, z, 0.000036, 4, seed ^ tag(b"continent-domain-x")) * 2_250.0;
    let warp_z = fbm2(x - 3_711.0, z + 1_913.0, 0.000036, 4,
        seed ^ tag(b"continent-domain-z")) * 2_250.0;
    let px = x + warp_x;
    let pz = z + warp_z;
    let cx = (px / CELL).floor() as i64;
    let cz = (pz / CELL).floor() as i64;
    let mut best = -2.0_f64;

    for dz in -2_i64..=2 {
        for dx in -2_i64..=2 {
            let gx = cx + dx;
            let gz = cz + dz;
            let h = hash2(seed ^ tag(b"continental-cratons"), gx, gz);
            let center_x = (gx as f64 + 0.5) * CELL
                + rand2(seed ^ tag(b"craton-jitter-x"), gx, gz) * CELL * 0.28;
            let center_z = (gz as f64 + 0.5) * CELL
                + rand2(seed ^ tag(b"craton-jitter-z"), gx, gz) * CELL * 0.28;
            let rx = 15_200.0 + ((h >> 8) & 0xFFFF) as f64 / 65_535.0 * 8_100.0;
            let rz = 14_400.0 + ((h >> 24) & 0xFFFF) as f64 / 65_535.0 * 8_000.0;
            let angle = ((h >> 40) as u16) as f64 / 65_535.0 * std::f64::consts::TAU;
            let dx = (px - center_x) / rx;
            let dz = (pz - center_z) / rz;
            let ca = angle.cos();
            let sa = angle.sin();
            let along = dx * ca - dz * sa;
            let across = dx * sa + dz * ca;
            let q = (along * along + across * across).sqrt();
            let plate_edge = 1.0 - q;
            best = best.max(plate_edge);
        }
    }

    // Fractured coasts: broad bays and peninsulas plus small, soft inlets.
    let coast_broad = noise2(px, pz, 0.00031, seed ^ tag(b"coast-fracture-broad")) * 0.095;
    let coast_local = noise2(px + 419.0, pz - 733.0, 0.00125,
        seed ^ tag(b"coast-fracture-local")) * 0.035;
    let drowned_margin = fbm3(px - 1_217.0, -215.0, pz + 2_031.0, 0.00012, 3,
        seed ^ tag(b"drowned-continental-margin")) * 0.055;

    // Keep the shoreline around zero. Negative values map to continental shelf
    // and deep ocean; positive values map to continuous continental interior.
    (best + coast_broad + coast_local + drowned_margin - 0.015).clamp(-1.0, 1.0)
}

// True, isotropic 3D value noise. Unlike the previous three-projection
// approximation, all axes participate symmetrically, so tunnels do not have
// an obvious diagonal/slice bias. Eight lattice hashes are cheaper than the
// twelve hashes used by the old three-2D-projection implementation.
#[inline(always)]
fn fade5(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn hash3(seed: u64, x: i64, y: i64, z: i64) -> u64 {
    let mut h = (seed as u64)
        ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (z as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    h ^ (h >> 32)
}

#[inline(always)]
fn rand3(seed: u64, x: i64, y: i64, z: i64) -> f64 {
    ((hash3(seed, x, y, z) >> 11) as f64 / 4_503_599_627_370_496.0) - 1.0
}

#[inline]
fn noise3(x: f64, y: f64, z: f64, freq: f64, seed: u64) -> f64 {
    let px = x * freq;
    let py = y * freq;
    let pz = z * freq;
    let ix = px.floor() as i64;
    let iy = py.floor() as i64;
    let iz = pz.floor() as i64;
    let tx = fade5(px - ix as f64);
    let ty = fade5(py - iy as f64);
    let tz = fade5(pz - iz as f64);

    let x00 = lerp(
        rand3(seed, ix, iy, iz),
        rand3(seed, ix + 1, iy, iz),
        tx,
    );
    let x10 = lerp(
        rand3(seed, ix, iy + 1, iz),
        rand3(seed, ix + 1, iy + 1, iz),
        tx,
    );
    let x01 = lerp(
        rand3(seed, ix, iy, iz + 1),
        rand3(seed, ix + 1, iy, iz + 1),
        tx,
    );
    let x11 = lerp(
        rand3(seed, ix, iy + 1, iz + 1),
        rand3(seed, ix + 1, iy + 1, iz + 1),
        tx,
    );
    let y0 = lerp(x00, x10, ty);
    let y1 = lerp(x01, x11, ty);
    lerp(y0, y1, tz)
}


// Isotropic 3D fractal fields are used for the terrain body, erosion, veins,
// caverns and floating geology. Every octave is independently domain-separated.
fn fbm3(x: f64, y: f64, z: f64, freq: f64, octaves: u32, seed: u64) -> f64 {
    let (mut f, mut a, mut total, mut norm) = (freq, 1.0, 0.0, 0.0);
    for octave in 0..octaves {
        total += noise3(
            x, y, z, f,
            seed.wrapping_add((octave as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        ) * a;
        norm += a;
        f *= 2.01;
        a *= 0.5;
    }
    total / norm.max(1.0e-12)
}

fn ridged3(x: f64, y: f64, z: f64, freq: f64, octaves: u32, seed: u64) -> f64 {
    let (mut f, mut a, mut total, mut norm) = (freq, 1.0, 0.0, 0.0);
    for octave in 0..octaves {
        let ridge = 1.0 - noise3(
            x, y, z, f,
            seed.wrapping_add((octave as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)),
        ).abs();
        total += ridge * ridge * a;
        norm += a;
        f *= 2.07;
        a *= 0.48;
    }
    total / norm.max(1.0e-12)
}


// ============================================================
// SPLINES
// ============================================================
struct Spline(&'static [(f64, f64)]);
impl Spline {
    #[inline]
    fn at(&self, x: f64) -> f64 {
        let p = self.0;
        if x <= p[0].0 { return p[0].1; }
        let last = p.len() - 1;
        if x >= p[last].0 { return p[last].1; }
        for i in 0..last {
            if x >= p[i].0 && x <= p[i + 1].0 {
                let t = (x - p[i].0) / (p[i + 1].0 - p[i].0);
                return lerp(p[i].1, p[i + 1].1, t * t * (3.0 - 2.0 * t));
            }
        }
        p[last].1
    }
}

// Broad continental profile: ocean basins remain deep, but land rises over
// thousands of blocks instead of making abrupt shelves and immense walls.
static CONT_HEIGHT: Spline = Spline(&[
    (-1.00, -224.0), (-0.78, -166.0), (-0.54, -104.0), (-0.30, -48.0),
    (-0.12, -16.0), (0.00, 0.0), (0.12, 8.0), (0.30, 20.0),
    (0.52, 36.0), (0.76, 52.0), (1.00, 68.0),
]);

// ============================================================
// CLIMATE & COLUMN DATA
// ============================================================
#[derive(Clone, Copy, PartialEq, Eq)]
enum Biome {
    DeepOcean, Ocean, Beach, Swamp, Desert, Badlands, Plains,
    Forest, Taiga, Jungle, Mycelial, SnowPlains, Alpine, Glacier, Volcanic,
}

#[derive(Clone, Copy)]
struct ColumnData {
    base_height: f64,
    surface: i32,
    water_level: i32,
    lava_level: i32,
    biome: Biome,
    temp: f64,
    moisture: f64,
    erosion: f64,
    cont: f64,
    weird: f64,
    warp: f64,
    slope: f64,
    is_river: bool,
    is_canyon: bool,
    is_lake: bool,
    is_road: bool,
    road_class: u8,
}

impl Default for ColumnData {
    fn default() -> Self {
        Self {
            base_height: 0.0, surface: 0, water_level: i32::MIN, lava_level: i32::MIN,
            biome: Biome::Plains, temp: 0.0, moisture: 0.0, erosion: 0.0, cont: 0.0,
            weird: 0.0, warp: 0.0, slope: 0.0,
            is_river: false, is_canyon: false, is_lake: false,
            is_road: false, road_class: 0,
        }
    }
}


// A local 3D signed-density surface. Unlike a height-only perturbation, the
// same (x,y,z) field is queried above and below the reference surface. That
// allows ledges, shallow overhangs, scalloped rock faces and undercut shelves
// while keeping the macro continental shape walkable.
#[inline]
fn terrain_surface_density(seed: u64, x: i64, y: i32, z: i64, base_surface: i32) -> f64 {
    let depth = (base_surface - y) as f64;
    if depth.abs() >= 15.0 {
        return depth;
    }

    let xf = x as f64;
    let yf = y as f64;
    let zf = z as f64;
    // Three-dimensional domain warping affects X, Y and Z together. Broad
    // weathering produces rolling rock shoulders; finer 3D detail is restrained
    // so it cannot turn the landscape into jagged noise or vertical spikes.
    let wx = noise3(xf, yf, zf, 0.0019, seed ^ tag(b"surface-warp-x"));
    let wy = noise3(xf + 391.0, yf - 227.0, zf + 811.0, 0.0019, seed ^ tag(b"surface-warp-y"));
    let wz = noise3(xf - 617.0, yf + 503.0, zf - 293.0, 0.0019, seed ^ tag(b"surface-warp-z"));
    let px = xf + wx * 7.0;
    let py = yf + wy * 5.0;
    let pz = zf + wz * 7.0;
    let broad = fbm3(px, py, pz, 0.0042, 3, seed ^ tag(b"surface-weathering-volume"));
    let folds = noise3(px, py, pz, 0.0105, seed ^ tag(b"surface-rock-folds"));
    let grain = noise3(px + 173.0, py - 91.0, pz + 419.0, 0.027, seed ^ tag(b"surface-rock-grain"));
    let envelope = 1.0 - smoothstep(9.0, 15.0, depth.abs());
    depth + (broad * 5.4 + folds * 1.65 + grain * 0.42) * envelope
}

// Scan from above so the returned surface is the highest solid sample in the
// 3D density field. This is shared by spawn, structures, rivers and voxel fill.
#[inline]
fn sculpted_surface_height(seed: u64, x: i64, z: i64, base_surface: i32) -> i32 {
    for offset in (-15_i32..=15).rev() {
        let y = base_surface + offset;
        if terrain_surface_density(seed, x, y, z, base_surface) > 0.0 {
            return y;
        }
    }
    base_surface
}

// Signed-density 3D terrain body. Positive density is solid rock; negative is
// air. The near-surface SDF is truly volumetric; deeper fields create 3D
// erosion pockets, mineral ribs and context-sensitive karst dissolution.
#[inline]
fn terrain_volume_density(seed: u64, x: i64, y: i32, z: i64, c: &ColumnData) -> f64 {
    let base_surface = c.base_height.round() as i32;
    let depth = (base_surface - y) as f64;
    let surface_density = terrain_surface_density(seed, x, y, z, base_surface);
    if depth <= 15.0 || depth >= 92.0 {
        return surface_density;
    }

    let xf = x as f64;
    let yf = y as f64;
    let zf = z as f64;
    // One correlated 3D warp displaces all axes together. Separate, tagged
    // fields then contribute broad folding, weathering, dissolution and ribs.
    let warp = noise3(
        xf, yf, zf, 0.0027,
        seed ^ tag(b"volume-domain-warp"),
    ) * 19.0;
    let px = xf + warp * 1.31;
    let py = yf + warp * 0.64;
    let pz = zf - warp * 1.31;
    let macro_form = noise3(
        px, py, pz, 0.0054,
        seed ^ tag(b"volume-macro-folds"),
    );
    let weathering = noise3(
        px + 151.0, py * 0.91, pz - 277.0, 0.019,
        seed ^ tag(b"volume-weathering"),
    );
    let solution = noise3(
        px - 809.0, py + 113.0, pz + 577.0, 0.0105,
        seed ^ tag(b"volume-karst"),
    );
    let ridge = 1.0 - noise3(
        px + 2_119.0, py - 733.0, pz - 1_427.0, 0.0082,
        seed ^ tag(b"volume-ribs"),
    ).abs();

    let biome_roughness = match c.biome {
        Biome::Alpine | Biome::Glacier | Biome::Volcanic => 1.42,
        Biome::Badlands | Biome::Desert => 0.62,
        Biome::Swamp | Biome::Plains => 0.78,
        Biome::Forest | Biome::Taiga | Biome::Jungle => 1.0,
        _ => 0.88,
    };
    let erosion_context = (0.75 + c.erosion.abs() * 0.45 + c.slope * 0.35).clamp(0.65, 1.55);
    let moisture_context = (0.82 + c.moisture.max(0.0) * 0.38).clamp(0.82, 1.22);
    let depth_envelope = smoothstep(15.0, 27.0, depth)
        * (1.0 - smoothstep(70.0, 92.0, depth));

    let body_displacement = macro_form * (7.2 * biome_roughness)
        + weathering * (2.1 * erosion_context)
        + (ridge - 0.48) * 2.7 * biome_roughness;
    let dissolution = smoothstep(0.48, 0.86, solution) * 8.0 * moisture_context;

    surface_density + (body_displacement - dissolution) * depth_envelope
}

// A 3D geological material field overlays host-rock strata with coherent
// mineral seams. It is sampled only in the shallow shell to keep chunk cost low.
#[inline]
fn geological_shell_block(seed: u64, x: i64, y: i32, z: i64, c: &ColumnData, depth: i32) -> u8 {
    let host = subsurface_block(c, y, depth, c.warp);
    if depth < 7 { return host; }
    let xf = x as f64;
    let yf = y as f64;
    let zf = z as f64;
    let vein = ridged3(xf + 193.0, yf - 71.0, zf + 311.0, 0.031, 2, seed ^ tag(b"volume-mineral-veins"));
    if vein > 0.972 {
        if y < -155 && c.temp < 0.2 { CRYSTAL }
        else if c.moisture > 0.12 { CALCITE }
        else if y < -45 { ANDESITE }
        else { GRANITE }
    } else {
        host
    }
}

// ============================================================
// TERRAIN SHAPING
// ============================================================
fn calculate_height(seed: u64, x: i64, z: i64, cont: f64, erode: f64, weird: f64) -> f64 {
    let xf = x as f64;
    let zf = z as f64;
    let spawn_distance = xf.hypot(zf);

    // A broad, guaranteed starting craton. It is a continent-scale boundary
    // condition, not a tiny spawn island; the edge fades over several km.
    let starter_core = 1.0 - smoothstep(7_200.0, 12_800.0, spawn_distance);
    let ocean_weight = 1.0 - smoothstep(-0.12, 0.24, cont);
    let continental_shelf = CONT_HEIGHT.at(cont);

    // Several independent offshore island families. The largest islands are
    // less frequent; the smaller archipelago family creates navigable chains.
    let wx = fbm3(xf, -95.0, zf, 0.000085, 3, seed ^ tag(b"landform-domain-x")) * 420.0;
    let wz = fbm3(xf - 917.0, 230.0, zf + 1_441.0, 0.000085, 3,
        seed ^ tag(b"landform-domain-z")) * 420.0;
    let px = xf + wx;
    let pz = zf + wz;
    let great_islands = island_field(
        seed ^ tag(b"great-islands"), px, pz, 9_200.0, 2_100.0, 4_000.0,
    );
    let archipelagos = island_field(
        seed ^ tag(b"archipelago-islands"), px, pz, 3_050.0, 670.0, 1_420.0,
    );
    let volcanic_isles = island_field(
        seed ^ tag(b"volcanic-isles"), px, pz, 1_180.0, 250.0, 540.0,
    );
    let offshore_island = great_islands.max(archipelagos * 0.82).max(volcanic_isles * 0.58);
    let island_lift = ocean_weight * (great_islands * 82.0)
        .max(archipelagos * 51.0)
        .max(volcanic_isles * 31.0);

    // A land mask is used only to gate relief. The craton near spawn is forced
    // to be land, preventing random seed selection from beginning at sea.
    let land = smoothstep(-0.12, 0.20, cont)
        .max(offshore_island * 0.86)
        .max(starter_core);
    let interior_land = smoothstep(0.10, 0.58, cont).max(starter_core);

    // Climate/geology fields are slices through distinct 3D volumes. Different
    // Y slices are deliberately used for different geological processes so
    // they are correlated by geology, but not identical copies of one texture.
    let crust_weathering = fbm3(px, SEA_LEVEL as f64 - 185.0, pz, 0.00019, 4,
        seed ^ tag(b"crust-weathering-volume"));
    let basin_volume = fbm3(px + 1_317.0, SEA_LEVEL as f64 - 390.0, pz - 719.0,
        0.000105, 4, seed ^ tag(b"sedimentary-basin-volume"));
    let upland_volume = fbm3(px - 1_713.0, SEA_LEVEL as f64 + 110.0, pz + 2_017.0,
        0.00016, 4, seed ^ tag(b"uplift-provinces-volume"));
    let tectonic_volume = fbm3(px + 2_117.0, SEA_LEVEL as f64 + 355.0, pz - 1_403.0,
        0.000105, 4, seed ^ tag(b"tectonic-stress-volume"));
    let weathering_volume = fbm3(px - 2_671.0, SEA_LEVEL as f64 - 28.0, pz + 1_829.0,
        0.00033, 3, seed ^ tag(b"surface-weathering-volume"));
    let relief_volume = fbm3(px + 3_011.0, SEA_LEVEL as f64 + 28.0, pz - 2_411.0,
        0.00064, 3, seed ^ tag(b"relief-province-volume"));

    // Landform probabilities are intentionally asymmetric: lowlands and rolling
    // terrain dominate, uplands occupy a minority, and high mountain belts are
    // rare tectonic events. This prevents the old mountain-everywhere outcome.
    let tectonic_signal = (tectonic_volume * 0.68 + upland_volume * 0.32 + 1.0) * 0.5;
    let uplift_signal = (upland_volume * 0.66 + crust_weathering * 0.34 + 1.0) * 0.5;
    let mountain_region = smoothstep(0.775, 0.925, tectonic_signal) * interior_land;
    let highland_region = smoothstep(0.585, 0.755, uplift_signal)
        * (1.0 - mountain_region * 0.92) * land;
    let foothill_region = smoothstep(0.49, 0.64, tectonic_signal)
        * (1.0 - smoothstep(0.73, 0.88, tectonic_signal))
        * (1.0 - mountain_region * 0.65) * land;
    let lowland_region = smoothstep(0.56, 0.82, (basin_volume + 1.0) * 0.5)
        * (1.0 - mountain_region * 0.94) * land;

    let erosion_resistance = (0.91 - erode * 0.12 - weathering_volume * 0.13)
        .clamp(0.62, 1.08);

    // Mountain spines are long-range tectonic ridges. Their amplitude is
    // concentrated inside rare mountain provinces; fine 3D summit detail only
    // changes the skyline by a few blocks.
    let orogenic_spines = ridged3(
        px, SEA_LEVEL as f64 + 365.0, pz, 0.00029, 4,
        seed ^ tag(b"orogenic-spines-volume"),
    );
    let branch_ridges = ridged3(
        px + 1_113.0, SEA_LEVEL as f64 + 518.0, pz - 2_017.0, 0.00061, 3,
        seed ^ tag(b"branching-ridges-volume"),
    );
    let summit_noise = noise3(
        px - 311.0, SEA_LEVEL as f64 + 680.0, pz + 877.0, 0.0025,
        seed ^ tag(b"summit-rock-detail"),
    );
    let range_form = (orogenic_spines * 0.70 + branch_ridges * 0.30).clamp(0.0, 1.0);
    let summit_peaks = smoothstep(0.57, 0.88, range_form);
    let massif_uplift = mountain_region * (22.0 + tectonic_signal * 18.0);
    let sharp_summits = mountain_region * summit_peaks
        * (52.0 + summit_noise.max(0.0) * 28.0);
    let mountains = (massif_uplift + sharp_summits) * erosion_resistance;

    // High but non-alpine uplands: long plateaus, ridged moorland and broad
    // forested escarpments, with gentler vertical range than true mountains.
    let upland_shape = fbm3(px, SEA_LEVEL as f64 + 80.0, pz, 0.00047, 3,
        seed ^ tag(b"upland-landform-volume"));
    let highlands = highland_region * (8.0 + (upland_shape + 1.0) * 7.0);

    // Foothills are a broad transition, not a ring-shaped wall. Their elevation
    // follows the low-frequency terrain field and remains walkable.
    let foothill_shape = fbm3(px + 413.0, SEA_LEVEL as f64 + 24.0, pz - 1_019.0,
        0.00037, 3, seed ^ tag(b"foothill-landform-volume"));
    let foothills = foothill_region * (4.0 + (foothill_shape + 1.0) * 6.5);

    // Plains use several low-amplitude, differently oriented fields. The
    // combination creates broad swells, shallow swales and natural meadows.
    let broad_roll = fbm3(px, SEA_LEVEL as f64 + 17.0, pz, 0.00047, 4,
        seed ^ tag(b"broad-meadow-volume")) * 4.8;
    let rolling_hills = fbm3(px + 503.0, SEA_LEVEL as f64 + 43.0, pz - 1_019.0,
        0.00118, 3, seed ^ tag(b"rolling-hill-volume")) * 2.9;
    let hummocks = fbm3(px - 1_711.0, SEA_LEVEL as f64 + 9.0, pz + 2_023.0,
        0.0038, 2, seed ^ tag(b"meadow-hummock-volume")) * 1.1;
    let plains_relief = (broad_roll + rolling_hills + hummocks) * land;

    // Basin fields produce broad lowlands and marshy depressions; they never
    // compete with a mountain core and cannot cut a vertical trench.
    let sediment_shape = fbm3(px - 1_443.0, SEA_LEVEL as f64 - 245.0, pz + 1_037.0,
        0.00042, 3, seed ^ tag(b"sediment-basin-shape"));
    let basin_depth = lowland_region * (3.0 + (sediment_shape + 1.0) * 4.5);

    // Rare high tablelands and badland shelves, with a broad edge blend.
    let mesa_volume = fbm3(px + 2_371.0, SEA_LEVEL as f64 + 205.0, pz - 1_827.0,
        0.00027, 3, seed ^ tag(b"mesa-province-volume"));
    let mesa_region = smoothstep(0.70, 0.88, (mesa_volume + relief_volume * 0.28 + 1.0) * 0.5)
        * land * (1.0 - mountain_region);
    let mesa_uplift = mesa_region * (9.0 + (mesa_volume + 1.0) * 4.0);

    // Volcanic arcs are a distinct, uncommon geological province. Their broad
    // uplift is handled here; the crater/cone itself is applied by apply_volcano.
    let volcanic_region = smoothstep(0.82, 0.96, tectonic_signal)
        * smoothstep(0.48, 0.78, weathering_volume * 0.5 + 0.5)
        * land * (1.0 - mountain_region * 0.5);
    let volcanic_uplift = volcanic_region * 12.0;

    // Natural karst relief is gentle at the surface. Large underground voids
    // are generated by the separate 3D cave pass, not by collapsing columns.
    let karst_field = fbm3(px - 3_119.0, SEA_LEVEL as f64 - 65.0, pz + 2_331.0,
        0.00078, 3, seed ^ tag(b"karst-surface-volume"));
    let karst_relief = smoothstep(0.68, 0.91, karst_field * 0.5 + 0.5)
        * land * (1.0 - mountain_region) * (1.5 + weird.abs() * 2.2);

    let mut h = SEA_LEVEL as f64 + continental_shelf
        + island_lift
        + mountains
        + highlands
        + foothills
        + plains_relief
        + mesa_uplift
        + volcanic_uplift
        - basin_depth
        - karst_relief
        + weird * 1.7;

    // A large starter continent is guaranteed across many thousands of blocks.
    // It remains naturally rolling instead of becoming a flat circular platform.
    let starter_relief = fbm3(xf + 4_117.0, SEA_LEVEL as f64 + 18.0,
        zf - 2_713.0, 0.00082, 3, seed ^ tag(b"starter-continent-relief")) * 7.0;
    let starter_floor = SEA_LEVEL as f64 + 23.0 + starter_relief;
    let starter_blend = 1.0 - smoothstep(7_200.0, 12_800.0, spawn_distance);
    let coastal_floor = lerp(SEA_LEVEL as f64 - 14.0, starter_floor, starter_blend);
    h = h.max(coastal_floor);

    // Only the summit envelope is softened. Ordinary continents retain all
    // their height contrast, and peaks have room beneath the world's ceiling.
    let soft_ceiling = (WORLD_MAX_Y - 190) as f64;
    if h > soft_ceiling {
        let excess = h - soft_ceiling;
        h = soft_ceiling + excess / (1.0 + excess / 210.0);
    }
    h = h.clamp((WORLD_MIN_Y + 24) as f64, (WORLD_MAX_Y - 170) as f64);

    // Fine relief is deliberately small: it supplies block-scale texture but
    // cannot turn the landscape into an obstacle course.
    h += noise2(xf, zf, 0.026, seed ^ tag(b"micro-relief")) * 0.95;
    h += noise3(xf, SEA_LEVEL as f64 + 4.0, zf, 0.014,
        seed ^ tag(b"3d-rock-surface-detail")) * 0.55;

    // A tiny protected spawn clearing; unlike the guaranteed craton, this does
    // not flatten the surrounding country or create a visible circular rim.
    if spawn_distance < SPAWN_RADIUS * 2.8 {
        let blend = 1.0 - smoothstep(SPAWN_RADIUS * 0.45, SPAWN_RADIUS * 2.8, spawn_distance);
        h = lerp(h, SEA_LEVEL as f64 + 24.0, blend * 0.82);
    }
    h
}

fn apply_lake_basins(
    h: f64,
    xf: f64,
    zf: f64,
    seed: u64,
    cont: f64,
) -> (f64, Option<i32>, bool) {
    if cont < -0.04 || h < SEA_LEVEL as f64 + 5.0 {
        return (h, None, false);
    }

    let basin = fbm2(xf, zf, 0.00115, 3, seed ^ tag(b"lake-basins"));
    if basin <= 0.43 {
        return (h, None, false);
    }

    let bowl = smoothstep(0.43, 0.73, basin);
    let lake_level = (SEA_LEVEL as f64 + 8.0 + cont.clamp(0.0, 0.8) * 18.0
        + noise2(xf, zf, 0.0009, seed ^ tag(b"lake-level")) * 3.0)
        .round() as i32;
    let lake_floor = lake_level as f64 - 2.0;
    let shaped = lerp(h, lake_floor, bowl * 0.94);
    let has_water = basin > 0.57 && shaped < lake_level as f64;
    (shaped, if has_water { Some(lake_level) } else { None }, has_water)
}

fn river_edge_distance(x: f64, z: f64, seed: u64, cell_size: f64) -> f64 {
    let cx = (x / cell_size).floor() as i64;
    let cz = (z / cell_size).floor() as i64;
    let mut nearest = f64::INFINITY;
    let mut second = f64::INFINITY;

    for dz in -1_i64..=1 {
        for dx in -1_i64..=1 {
            let gx = cx + dx;
            let gz = cz + dz;
            let px = (gx as f64 + 0.5) * cell_size
                + rand2(seed ^ tag(b"drainage-x"), gx, gz) * cell_size * 0.34;
            let pz = (gz as f64 + 0.5) * cell_size
                + rand2(seed ^ tag(b"drainage-z"), gx, gz) * cell_size * 0.34;
            let distance = (x - px).hypot(z - pz);
            if distance < nearest {
                second = nearest;
                nearest = distance;
            } else if distance < second {
                second = distance;
            }
        }
    }
    second - nearest
}

// Gradient of the signed Voronoi edge-distance field. The perpendicular
// points along the river channel, avoiding four repeated noise evaluations.
fn river_edge_gradient(x: f64, z: f64, seed: u64, cell_size: f64) -> (f64, f64) {
    let cx = (x / cell_size).floor() as i64;
    let cz = (z / cell_size).floor() as i64;
    let (mut near_d, mut second_d) = (f64::INFINITY, f64::INFINITY);
    let (mut near_x, mut near_z) = (0.0, 0.0);
    let (mut second_x, mut second_z) = (0.0, 0.0);

    for dz in -1_i64..=1 {
        for dx in -1_i64..=1 {
            let gx = cx + dx;
            let gz = cz + dz;
            let sx = (gx as f64 + 0.5) * cell_size
                + rand2(seed ^ tag(b"drainage-x"), gx, gz) * cell_size * 0.34;
            let sz = (gz as f64 + 0.5) * cell_size
                + rand2(seed ^ tag(b"drainage-z"), gx, gz) * cell_size * 0.34;
            let distance = (x - sx).hypot(z - sz);
            if distance < near_d {
                second_d = near_d;
                second_x = near_x;
                second_z = near_z;
                near_d = distance;
                near_x = sx;
                near_z = sz;
            } else if distance < second_d {
                second_d = distance;
                second_x = sx;
                second_z = sz;
            }
        }
    }

    if near_d < 1.0e-8 || second_d < 1.0e-8 || !near_d.is_finite() || !second_d.is_finite() {
        return (0.0, 0.0);
    }

    // d(second site) - d(nearest site), the same scalar used by
    // river_edge_distance().
    (
        (x - second_x) / second_d - (x - near_x) / near_d,
        (z - second_z) / second_d - (z - near_z) / near_d,
    )
}

// Tangent to the exact warped trunk/tributary networks used by terrain
// carving. The surface-height gradient selects the downstream orientation.
pub(super) fn river_flow_direction(seed: u64, x: i64, z: i64) -> Option<[f32; 3]> {
    let xf = x as f64;
    let zf = z as f64;

    // Keep these warps and offsets in lockstep with apply_rivers_and_canyons.
    let warp_x = noise2(xf, zf, 0.00086, seed ^ tag(b"river-warp-x")) * 136.0
        + noise2(xf + 711.0, zf - 319.0, 0.0031, seed ^ tag(b"river-warp-fine-x")) * 19.0;
    let warp_z = noise2(xf, zf, 0.00086, seed ^ tag(b"river-warp-z")) * 136.0
        + noise2(xf - 427.0, zf + 853.0, 0.0031, seed ^ tag(b"river-warp-fine-z")) * 19.0;

    let trunk_seed = seed ^ tag(b"river-trunk-network");
    let tributary_seed = seed ^ tag(b"river-tributary-network");
    let trunk_x = xf + warp_x;
    let trunk_z = zf + warp_z;
    let tributary_x = xf + warp_x * 0.72 + 43.0;
    let tributary_z = zf + warp_z * 0.72 - 67.0;

    let trunk_gap = river_edge_distance(trunk_x, trunk_z, trunk_seed, 1_180.0);
    let tributary_gap = river_edge_distance(tributary_x, tributary_z, tributary_seed, 510.0);
    let trunk_strength = 1.0 - smoothstep(14.0, 50.0, trunk_gap);
    let tributary_strength = (1.0 - smoothstep(7.0, 25.0, tributary_gap)) * 0.54;
    if trunk_strength.max(tributary_strength) < 0.19 {
        return None;
    }

    // Use the stronger local channel at confluences. Both distance fields are
    // Voronoi ridges; their gradients point across the channel, so rotate 90°.
    let (gx, gz) = if trunk_strength >= tributary_strength {
        river_edge_gradient(trunk_x, trunk_z, trunk_seed, 1_180.0)
    } else {
        river_edge_gradient(tributary_x, tributary_z, tributary_seed, 510.0)
    };
    let mut tx = -gz;
    let mut tz = gx;
    let length = (tx * tx + tz * tz).sqrt();
    if length < 1.0e-5 {
        return None;
    }
    tx /= length;
    tz /= length;

    // Choose downstream direction from nearby terrain elevations. A stable
    // hash resolves perfectly flat reaches without frame-to-frame jitter.
    let step_x = (tx * 24.0).round() as i64;
    let step_z = (tz * 24.0).round() as i64;
    let plus_height = surface_height(seed, x + step_x, z + step_z);
    let minus_height = surface_height(seed, x - step_x, z - step_z);
    let grade = (minus_height - plus_height).abs() as f32 / 24.0;
    if plus_height > minus_height
        || (plus_height == minus_height
            && hash2(seed, x.div_euclid(64), z.div_euclid(64)) & 1 != 0)
    {
        tx = -tx;
        tz = -tz;
    }
    Some([tx as f32, tz as f32, (0.46 + grade * 0.65).clamp(0.46, 1.0)])
}

fn apply_rivers_and_canyons(
    h: f64,
    xf: f64,
    zf: f64,
    seed: u64,
    cont: f64,
) -> (f64, bool, bool, i32) {
    let mut height = h;
    let mut is_river = false;
    let mut is_canyon = false;

    // Two connected Voronoi drainage scales form trunk rivers and tributaries.
    // Several warp wavelengths break the polygonal look without disconnecting
    // the channel graph at tributary junctions.
    let warp_x = noise2(xf, zf, 0.00086, seed ^ tag(b"river-warp-x")) * 136.0
        + noise2(xf + 711.0, zf - 319.0, 0.0031, seed ^ tag(b"river-warp-fine-x")) * 19.0;
    let warp_z = noise2(xf, zf, 0.00086, seed ^ tag(b"river-warp-z")) * 136.0
        + noise2(xf - 427.0, zf + 853.0, 0.0031, seed ^ tag(b"river-warp-fine-z")) * 19.0;

    let trunk_gap = river_edge_distance(
        xf + warp_x,
        zf + warp_z,
        seed ^ tag(b"river-trunk-network"),
        1_180.0,
    );
    let tributary_gap = river_edge_distance(
        xf + warp_x * 0.72 + 43.0,
        zf + warp_z * 0.72 - 67.0,
        seed ^ tag(b"river-tributary-network"),
        510.0,
    );
    let trunk = 1.0 - smoothstep(14.0, 50.0, trunk_gap);
    let tributary = 1.0 - smoothstep(7.0, 25.0, tributary_gap);
    let river_mask = trunk.max(tributary * 0.54);

    // A smooth, low-frequency drainage potential gives rivers a coherent
    // downhill elevation profile. High-frequency random level jitter is
    // deliberately excluded: it caused disconnected pools and uphill steps.
    let drainage = fbm2(
        xf + 1_730.0,
        zf - 2_410.0,
        0.00022,
        4,
        seed ^ tag(b"river-drainage-potential"),
    );
    let basin_slope = fbm2(
        xf - 3_100.0,
        zf + 1_270.0,
        0.000105,
        3,
        seed ^ tag(b"river-basin-elevation"),
    );
    let river_level = (SEA_LEVEL as f64
        + cont.clamp(-0.12, 0.78) * 25.0
        + drainage * 13.0
        + basin_slope * 5.0)
        .round() as i32;

    if river_mask > 0.0 && height > river_level as f64 - 1.0 {
        // Deepen the channel progressively toward its centre. Tributaries are
        // narrower and shallower; trunk rivers carry a broader, deeper bed.
        let channel_depth = 2.2 + river_mask * (2.6 + trunk * 2.0);
        let bed = river_level as f64 - channel_depth;
        let cut = smoothstep(0.035, 0.92, river_mask).powf(0.78);
        height = lerp(height, bed, cut);
        is_river = river_mask > 0.19;
    }

    // Broad, shallow valleys replace the old narrow 80-block trenches.
    // Their soft shoulders blend into the surrounding foothills, so a river
    // valley is a route through the landscape rather than a vertical ravine.
    if height > SEA_LEVEL as f64 + 32.0 {
        let cw = noise2(xf, zf, 0.00048, seed ^ tag(b"canyon-domain-warp")) * 165.0;
        let cz = noise2(xf, zf, 0.00048, seed ^ tag(b"canyon-domain-warp-z")) * 165.0;
        let cd = noise2(xf + cw, zf + cz, 0.00068, seed ^ tag(b"canyon-trunks")).abs();
        if cd < 0.105 {
            let t = 1.0 - smoothstep(0.0, 0.105, cd);
            let depth = 4.0 + 5.0 * noise2(xf, zf, 0.0012, seed ^ tag(b"canyon-depth")).abs();
            height -= depth * t.powf(1.75);
            is_canyon = t > 0.24;
        }
    }

    (height, is_river, is_canyon, river_level)
}

fn apply_volcano(seed: u64, x: i64, z: i64, h: f64) -> (f64, Option<i32>, bool) {
    const CELL: i64 = 1_120;
    let cell_x = x.div_euclid(CELL);
    let cell_z = z.div_euclid(CELL);
    let hash = hash2(seed ^ tag(b"volcanic-arcs"), cell_x, cell_z);
    if hash % 37 != 0 { return (h, None, false); }

    let vx = cell_x * CELL + 220 + ((hash >> 5) & 0x1FF) as i64;
    let vz = cell_z * CELL + 220 + ((hash >> 17) & 0x1FF) as i64;
    let distance = ((x - vx) as f64).hypot((z - vz) as f64);
    let radius = 176.0 + ((hash >> 24) & 63) as f64;
    if distance >= radius { return (h, None, false); }

    // Volcanoes are broad stratovolcanic mountains with a smooth lower apron,
    // not thin cones whose sides behave like walls.
    let local = 1.0 - smoothstep(radius * 0.16, radius, distance);
    let peak = (h.round() as i32 + 34 + ((hash >> 9) & 15) as i32)
        .min(CEIL_Y - 150);
    let cone = h + (peak as f64 - h) * local.powf(0.82);
    let crater_floor = peak as f64 - 34.0;
    let crater = 1.0 - smoothstep(13.0, 38.0, distance);
    let cratered = lerp(cone, crater_floor, crater);
    let ash_apron = h + local * 12.0;
    let shaped = lerp(ash_apron, cratered, smoothstep(0.12, 0.66, local));
    let lava_level = if distance < 22.0 { Some(peak - 30) } else { None };
    (shaped, lava_level, true)
}

// ------------------------------------------------------------
// SURFACE KARST CAVES AND ANIMAL DENS
// ------------------------------------------------------------
const SURFACE_CAVE_CELL: i64 = 144;
const SURFACE_CAVE_REACH: i64 = 46;

#[inline]
fn surface_cave_site(seed: u64, cell_x: i64, cell_z: i64) -> Option<(i64, i64, u64)> {
    let h = hash2(seed ^ tag(b"surface-cave-regions"), cell_x, cell_z);
    if h % 100 >= 27 {
        return None;
    }
    let x = cell_x * SURFACE_CAVE_CELL
        + ((h >> 8) % SURFACE_CAVE_CELL as u64) as i64;
    let z = cell_z * SURFACE_CAVE_CELL
        + ((h >> 19) % SURFACE_CAVE_CELL as u64) as i64;
    Some((x, z, h))
}

fn near_surface_cave_entrance(seed: u64, x: i64, z: i64) -> bool {
    let cell_x = x.div_euclid(SURFACE_CAVE_CELL);
    let cell_z = z.div_euclid(SURFACE_CAVE_CELL);
    let limit = (SURFACE_CAVE_REACH - 9).pow(2);
    for dz in -1_i64..=1 {
        for dx in -1_i64..=1 {
            if let Some((sx, sz, _)) = surface_cave_site(seed, cell_x + dx, cell_z + dz) {
                let ox = x - sx;
                let oz = z - sz;
                if ox * ox + oz * oz <= limit {
                    return true;
                }
            }
        }
    }
    false
}

fn furnish_bear_den(
    v: &mut [u8],
    wx: i64,
    wz: i64,
    floor_y: i32,
    base_x: i64,
    base_z: i64,
    seed: u64,
) {
    // Bears favour a broad, dry sleeping hollow with a soft leaf-litter bed.
    // The floor is only placed where the cave still has real rock beneath it.
    for dz in -4_i64..=4 {
        for dx in -5_i64..=5 {
            if dx * dx + dz * dz > 26 {
                continue;
            }
            let px = wx + dx;
            let pz = wz + dz;
            let (ix, iz) = to_pad(px, pz, base_x, base_z);
            if !in_xz(ix, iz) {
                continue;
            }
            if get_wy(v, ix, floor_y, iz) == AIR
                && solid(get_wy(v, ix, floor_y - 1, iz))
            {
                let h = hash2(seed ^ tag(b"bear-den-floor"), px, pz);
                let material = if h % 5 == 0 { MOSSY_STONE } else { PODZOL };
                put(v, ix, floor_y, iz, material);
            }
        }
    }

    // A low nest of leaf litter, fully supported by the floor blocks above.
    for dz in -2_i64..=2 {
        for dx in -3_i64..=3 {
            if dx * dx + dz * dz > 10 || hash2(seed, wx + dx, wz + dz) % 4 == 0 {
                continue;
            }
            let (ix, iz) = to_pad(wx + dx, wz + dz, base_x, base_z);
            if in_xz(ix, iz)
                && get_wy(v, ix, floor_y + 1, iz) == AIR
                && solid(get_wy(v, ix, floor_y, iz))
            {
                put(v, ix, floor_y + 1, iz, LEAVES);
            }
        }
    }

    // Sparse claw-scraped looking rock patches on the inner wall, not beams
    // or artificial door frames.
    for side in [-1_i64, 1_i64] {
        for dy in 0_i32..=2 {
            let x = wx + side * 4;
            let z = wz + 1;
            let (ix, iz) = to_pad(x, z, base_x, base_z);
            if in_xz(ix, iz) && get_wy(v, ix, floor_y + dy, iz) == AIR
                && solid(get_wy(v, ix + side as i32, floor_y + dy, iz))
            {
                put(v, ix, floor_y + dy, iz, MOSSY_STONE);
            }
        }
    }
}

fn furnish_lion_den(
    v: &mut [u8],
    wx: i64,
    wz: i64,
    floor_y: i32,
    base_x: i64,
    base_z: i64,
    seed: u64,
) {
    // A broad, shallow, sun-facing shelter with a dry sand and ochre floor.
    for dz in -4_i64..=4 {
        for dx in -6_i64..=6 {
            if dx * dx * 2 + dz * dz > 58 {
                continue;
            }
            let px = wx + dx;
            let pz = wz + dz;
            let (ix, iz) = to_pad(px, pz, base_x, base_z);
            if !in_xz(ix, iz) {
                continue;
            }
            if get_wy(v, ix, floor_y, iz) == AIR
                && solid(get_wy(v, ix, floor_y - 1, iz))
            {
                let material = if hash2(seed ^ tag(b"lion-den-floor"), px, pz) & 7 == 0 {
                    RED_SAND
                } else if hash2(seed, px, pz) & 3 == 0 {
                    ORANGE_TERRACOTTA
                } else {
                    SAND
                };
                put(v, ix, floor_y, iz, material);
            }
        }
    }

    // Broken stone shoulders frame the natural overhang; no constructed lintel.
    for side in [-1_i64, 1_i64] {
        for dy in 0_i32..=2 {
            let x = wx + side * 5;
            let z = wz;
            let (ix, iz) = to_pad(x, z, base_x, base_z);
            if in_xz(ix, iz)
                && get_wy(v, ix, floor_y + dy, iz) == AIR
                && solid(get_wy(v, ix + side as i32, floor_y + dy, iz))
            {
                put(v, ix, floor_y + dy, iz, if dy == 0 { SANDSTONE } else { MOSSY_STONE });
            }
        }
    }
}

fn carve_surface_den(
    v: &mut [u8],
    wx: i64,
    wz: i64,
    inward_x: f64,
    inward_z: f64,
    base_x: i64,
    base_z: i64,
    world_seed: u64,
    site_seed: u64,
    lion: bool,
) {
    let side_x = -inward_z;
    let side_z = inward_x;
    let length = if lion { 13 + (site_seed % 7) as i32 } else { 16 + (site_seed % 8) as i32 };
    let half_width = if lion { 4_i32 } else { 3_i32 };
    let half_height = if lion { 2_i32 } else { 3_i32 };

    // The entry starts outside the slope and bends upward into the hill. Its
    // ceiling rises more slowly than the terrain, leaving a natural rock roof.
    for step in -5_i32..=length {
        let t = step as f64;
        let bend = noise2(
            wx as f64 + t * 13.0,
            wz as f64 - t * 11.0,
            0.018,
            site_seed ^ tag(b"surface-cave-tunnel-bend"),
        ) * if lion { 1.8 } else { 1.35 };
        let center_x = wx as f64 + inward_x * t + side_x * bend;
        let center_z = wz as f64 + inward_z * t + side_z * bend;
        let sample_x = center_x.round() as i64;
        let sample_z = center_z.round() as i64;
        let local_surface = surface_height(world_seed, sample_x, sample_z) as f64;
        // At the outer mouth the roof is cut open to the hillside. Over the
        // next few metres the roof gains real rock cover, then tracks the
        // rising slope so the den is a buried chamber rather than a trench.
        let roof_cover = lerp(
            -0.45,
            if lion { 2.0 } else { 3.1 },
            smoothstep(-5.0, 7.0, t),
        );
        let center_y = local_surface - roof_cover - half_height as f64
            + noise2(
                sample_x as f64 + t,
                sample_z as f64 - t,
                0.04,
                site_seed ^ tag(b"surface-cave-ceiling"),
            ) * 0.55;

        for across in -half_width..=half_width {
            for dy in -half_height..=half_height {
                let q = (across as f64 / half_width as f64).powi(2)
                    + (dy as f64 / half_height as f64).powi(2);
                let rough = noise2(
                    center_x + across as f64 * 1.7,
                    center_z - dy as f64,
                    0.07,
                    site_seed ^ tag(b"surface-cave-wall"),
                ) * 0.12;
                if q > 1.0 + rough {
                    continue;
                }
                let x = (center_x + side_x * across as f64).round() as i64;
                let z = (center_z + side_z * across as f64).round() as i64;
                let (px, pz) = to_pad(x, z, base_x, base_z);
                if in_xz(px, pz) {
                    carve(v, px, center_y.round() as i32 + dy, pz);
                }
            }
        }
    }

    // Main chamber: bears get a deeper round den; lions get a wider chamber
    // close to the opening. Irregular 3D noise breaks the ellipsoid silhouette.
    let chamber_x = wx as f64 + inward_x * length as f64;
    let chamber_z = wz as f64 + inward_z * length as f64;
    let chamber_ground = surface_height(
        world_seed,
        chamber_x.round() as i64,
        chamber_z.round() as i64,
    ) as f64;
    let chamber_y = chamber_ground - if lion { 6.2 } else { 8.0 }
        + noise2(chamber_x, chamber_z, 0.035, site_seed ^ tag(b"den-chamber-height")) * 0.45;
    let long_radius = if lion { 9.0 } else { 8.0 };
    let wide_radius = if lion { 8.0 } else { 6.5 };
    let high_radius = if lion { 4.5 } else { 4.0 };

    for along in -10_i32..=10 {
        for across in -9_i32..=9 {
            for dy in -5_i32..=5 {
                let wx2 = chamber_x + inward_x * along as f64 + side_x * across as f64;
                let wz2 = chamber_z + inward_z * along as f64 + side_z * across as f64;
                let q = (along as f64 / long_radius).powi(2)
                    + (across as f64 / wide_radius).powi(2)
                    + (dy as f64 / high_radius).powi(2);
                let rough = noise3(wx2, chamber_y + dy as f64, wz2, 0.075, site_seed ^ tag(b"den-chamber-roughness")) * 0.14;
                if q > 1.0 + rough {
                    continue;
                }
                let (px, pz) = to_pad(wx2.round() as i64, wz2.round() as i64, base_x, base_z);
                if in_xz(px, pz) {
                    carve(v, px, chamber_y.round() as i32 + dy, pz);
                }
            }
        }
    }

    // A secondary sleeping pocket gives the den a believable branched plan.
    let pocket_x = chamber_x - side_x * if lion { 4.0 } else { 3.5 };
    let pocket_z = chamber_z - side_z * if lion { 4.0 } else { 3.5 };
    for along in -4_i32..=4 {
        for across in -4_i32..=4 {
            for dy in -3_i32..=3 {
                let q = (along as f64 / 4.0).powi(2)
                    + (across as f64 / 3.6).powi(2)
                    + (dy as f64 / 2.8).powi(2);
                if q > 1.0 {
                    continue;
                }
                let x = pocket_x + inward_x * along as f64 + side_x * across as f64;
                let z = pocket_z + inward_z * along as f64 + side_z * across as f64;
                let (px, pz) = to_pad(x.round() as i64, z.round() as i64, base_x, base_z);
                if in_xz(px, pz) {
                    carve(v, px, chamber_y.round() as i32 + dy, pz);
                }
            }
        }
    }

    let floor_y = chamber_y.round() as i32 - if lion { 4 } else { 3 };
    if lion {
        furnish_lion_den(v, chamber_x.round() as i64, chamber_z.round() as i64, floor_y, base_x, base_z, site_seed);
    } else {
        furnish_bear_den(v, chamber_x.round() as i64, chamber_z.round() as i64, floor_y, base_x, base_z, site_seed);
    }
}

fn place_surface_caves(v: &mut [u8], cols: &[ColumnData], base_x: i64, base_z: i64, seed: u64) {
    let min_x = (base_x - SURFACE_CAVE_REACH - PAD as i64).div_euclid(SURFACE_CAVE_CELL);
    let max_x = (base_x + CHUNK_SIZE as i64 + SURFACE_CAVE_REACH + PAD as i64).div_euclid(SURFACE_CAVE_CELL);
    let min_z = (base_z - SURFACE_CAVE_REACH - PAD as i64).div_euclid(SURFACE_CAVE_CELL);
    let max_z = (base_z + CHUNK_SIZE as i64 + SURFACE_CAVE_REACH + PAD as i64).div_euclid(SURFACE_CAVE_CELL);
    const DIRECTIONS: [(i64, i64); 8] = [
        (1, 0), (1, 1), (0, 1), (-1, 1),
        (-1, 0), (-1, -1), (0, -1), (1, -1),
    ];

    for cell_z in min_z..=max_z {
        for cell_x in min_x..=max_x {
            let Some((wx, wz, h)) = surface_cave_site(seed, cell_x, cell_z) else {
                continue;
            };
            if (wx as f64).hypot(wz as f64) < 190.0
                || near_karst_entrance(seed, wx, wz)
            {
                continue;
            }
            if wx + SURFACE_CAVE_REACH < base_x - PAD as i64
                || wx - SURFACE_CAVE_REACH > base_x + CHUNK_SIZE as i64 + PAD as i64
                || wz + SURFACE_CAVE_REACH < base_z - PAD as i64
                || wz - SURFACE_CAVE_REACH > base_z + CHUNK_SIZE as i64 + PAD as i64
            {
                continue;
            }

            let (px, pz) = to_pad(wx, wz, base_x, base_z);
            if !in_xz(px, pz) {
                continue;
            }
            let column = cols[pz as usize * PADDED_SIDE + px as usize];
            let ground = column.surface;
            // Animal dens are dry hillside shelters, not flooded riverbank holes.
            if ground <= SEA_LEVEL + 12
                || column.is_river
                || column.is_lake
                || (column.water_level != i32::MIN && column.water_level > ground)
            {
                continue;
            }

            // Choose the steepest uphill heading; the opening faces downhill
            // and the sleeping chamber sits safely under the rising hillside.
            let probe = 18_i64;
            let mut best_dir = (0_i64, 0_i64);
            let mut best_rise = i32::MIN;
            for (dx, dz) in DIRECTIONS {
                let test_y = surface_height(seed, wx + dx * probe, wz + dz * probe);
                let rise = test_y - ground;
                if rise > best_rise {
                    best_rise = rise;
                    best_dir = (dx, dz);
                }
            }
            if best_rise < 5 {
                continue;
            }

            let norm = ((best_dir.0 * best_dir.0 + best_dir.1 * best_dir.1) as f64).sqrt();
            let inward_x = best_dir.0 as f64 / norm;
            let inward_z = best_dir.1 as f64 / norm;
            let lion_country = matches!(column.biome, Biome::Desert | Biome::Badlands)
                || (column.temp > 0.30 && column.moisture < -0.16);
            let lion = lion_country && (h & 7) != 0;

            carve_surface_den(
                v, wx, wz, inward_x, inward_z,
                base_x, base_z, seed, h, lion,
            );
        }
    }
}

// Publicly exported for use in world/mod.rs
pub fn surface_height(seed: u64, x: i64, z: i64) -> i32 {
    let xf = x as f64;
    let zf = z as f64;
    let cont = continentalness(seed, xf, zf);
    let erode = fbm2(xf + 1_200.0, zf - 800.0, 0.00034, 5, seed ^ tag(b"erosion-provinces"));
    let weird = fbm2(xf - 400.0, zf + 1_100.0, 0.00078, 5, seed ^ tag(b"weirdness"));
    let base = calculate_height(seed, x, z, cont, erode, weird);
    let (lake_shaped, _, _) = apply_lake_basins(base, xf, zf, seed, cont);
    let (river_shaped, _, _, _) = apply_rivers_and_canyons(lake_shaped, xf, zf, seed, cont);
    let (final_height, _, _) = apply_volcano(seed, x, z, river_shaped);
    let base_surface = final_height.round().clamp(FLOOR_Y as f64 + 2.0, CEIL_Y as f64) as i32;
    sculpted_surface_height(seed, x, z, base_surface)
        .clamp(FLOOR_Y + 2, CEIL_Y)
}

// Pick an elevated, gently sloped surface around the active origin chunk.
// Spawn candidates avoid deterministic cave entrances and sharp local peaks.
pub(super) fn highest_spawn(seed: u64, center_x: i64, center_z: i64) -> (i64, i64, i32) {
    let mut best_x = center_x;
    let mut best_z = center_z;
    let mut best_y = i32::MIN;
    let mut best_score = f64::NEG_INFINITY;
    let mut fallback = (center_x, center_z, i32::MIN);
    let mut fallback_score = f64::NEG_INFINITY;

    // Search a wider area and favour elevated shelves over knife-edge peaks.
    // This runs only once during world startup, not during chunk generation.
    for dz in (-160_i64..=160).step_by(16) {
        for dx in (-160_i64..=160).step_by(16) {
            let x = center_x + dx;
            let z = center_z + dz;
            if near_karst_entrance(seed, x, z) || near_surface_cave_entrance(seed, x, z) {
                continue;
            }

            let y = surface_height(seed, x, z);
            if y <= SEA_LEVEL + 8 {
                continue;
            }

            let east = surface_height(seed, x + 12, z);
            let west = surface_height(seed, x - 12, z);
            let south = surface_height(seed, x, z + 12);
            let north = surface_height(seed, x, z - 12);
            let max_grade = [east, west, south, north]
                .into_iter()
                .map(|n| (n - y).abs() as f64 / 12.0)
                .fold(0.0_f64, f64::max);
            let mean_grade = ((east - y).abs() + (west - y).abs()
                + (south - y).abs() + (north - y).abs()) as f64 / 48.0;

            let height_penalty = (y - (SEA_LEVEL + 155)).max(0) as f64 * 0.45;
            let score = y as f64 - max_grade * 95.0 - mean_grade * 32.0 - height_penalty;
            if score > fallback_score {
                fallback_score = score;
                fallback = (x, z, y);
            }

            // A spawn should be comfortably walkable in every cardinal direction.
            if max_grade > 0.78 {
                continue;
            }
            if score > best_score {
                best_score = score;
                best_x = x;
                best_z = z;
                best_y = y;
            }
        }
    }

    if best_y == i32::MIN {
        (best_x, best_z, best_y) = fallback;
    }
    if best_y == i32::MIN {
        best_y = surface_height(seed, center_x, center_z);
    }
    (best_x, best_z, best_y)
}

// ============================================================
// STRATA & SURFACE MIXING
// ============================================================
#[inline]
fn strata(y: i32, yy: f64) -> u8 {
    if y < WORLD_MIN_Y + 8 { return BASALT; }
    if y < -190 { return match ((yy / 9.0).floor() as i32).rem_euclid(4) { 0 => DEEPSLATE, 1 => TUFF, 2 => SLATE, _ => DEEPSLATE }; }
    if y < -120 { return match ((yy / 11.0).floor() as i32).rem_euclid(5) { 0 => DEEPSLATE, 1 => ANDESITE, 2 => SLATE, 3 => TUFF, _ => DEEPSLATE }; }
    if y < -55 { return match ((yy / 13.0).floor() as i32).rem_euclid(5) { 0 => STONE, 1 => GRANITE, 2 => ANDESITE, 3 => BASALT, _ => STONE }; }
    match ((yy / 15.0).floor() as i32).rem_euclid(4) { 0 => STONE, 1 => DIORITE, 2 => GRANITE, _ => STONE }
}

#[inline]
fn surface_block(c: &ColumnData, y: i32, micro: f64) -> u8 {
    if c.is_road {
        return if c.road_class <= 2 { ANDESITE } else { GRAVEL };
    }
    if c.is_river {
        return if c.moisture > 0.18 { MUD } else { GRAVEL };
    }
    if c.is_lake {
        return if c.moisture > 0.10 { MUD } else { CLAY };
    }
    if c.is_canyon && c.slope > 0.30 {
        return if c.temp > 0.18 && c.moisture < 0.05 { TERRACOTTA } else { STONE };
    }
    match c.biome {
        Biome::DeepOcean => if c.moisture > 0.30 { MUD } else if c.moisture < -0.25 { GRAVEL } else { CLAY },
        Biome::Ocean => if c.moisture > 0.40 { MUD } else { SAND },
        Biome::Beach => if c.temp > 0.30 { RED_SAND } else { SAND },
        Biome::Swamp => if micro > 0.8 { MUD } else { CLAY },
        Biome::Desert => if micro > 0.7 { RED_SAND } else { SAND },
        Biome::Badlands => if (y / 3).rem_euclid(2) == 0 { TERRACOTTA } else { ORANGE_TERRACOTTA },
        Biome::Plains | Biome::Forest | Biome::Jungle => {
            if micro > 0.82 { DIRT } 
            else if micro < 0.15 && c.moisture > 0.2 { MOSSY_STONE }
            else { GRASS }
        },
        Biome::Taiga => if micro > 0.7 { PODZOL } else { DIRT },
        Biome::Mycelial => MYCELIUM,
        Biome::SnowPlains => if micro > 0.6 { PACKED_ICE } else { SNOW },
        Biome::Alpine => if c.slope > 0.55 { GRAVEL } else if c.slope > 0.35 { STONE } else { SNOW },
        Biome::Glacier => PACKED_ICE,
        Biome::Volcanic => if (y / 5).rem_euclid(3) == 0 { BASALT } else { OBSIDIAN },
    }
}

#[inline]
fn subsurface_block(c: &ColumnData, y: i32, depth: i32, warp: f64) -> u8 {
    if c.biome == Biome::Volcanic { return if depth < 8 { BASALT } else { strata(y, y as f64 + warp) }; }
    if c.biome == Biome::Badlands && depth < 15 {
        return match ((y as f64 + warp) / 4.0).floor() as i32 % 3 {
            0 => TERRACOTTA, 1 => ORANGE_TERRACOTTA, _ => UMBER,
        };
    }
    if depth <= 3 {
        return match c.biome {
            Biome::Desert | Biome::Beach | Biome::Ocean => SAND,
            Biome::Badlands => TERRACOTTA,
            Biome::Swamp | Biome::DeepOcean => CLAY,
            Biome::Alpine | Biome::Glacier => STONE,
            _ => DIRT,
        };
    }
    if depth <= 8 {
        return match c.biome {
            Biome::Desert | Biome::Beach | Biome::Ocean => SANDSTONE,
            Biome::Badlands => RED_SANDSTONE,
            Biome::Swamp | Biome::DeepOcean => CLAY,
            _ => strata(y, y as f64 + warp),
        };
    }
    if c.slope > 0.45 && depth < 12 { return GRAVEL; }
    strata(y, y as f64 + warp)
}

// ============================================================
// PADDED ACCESS HELPERS
// ============================================================
#[inline(always)]
fn pindex(x: usize, y: usize, z: usize) -> usize { y * PADDED_AREA + z * PADDED_SIDE + x }

#[inline(always)]
pub(super) fn padded_block(v: &[u8], x: i32, y: i32, z: i32) -> u8 {
    if x < 0 || z < 0 || y < 0 || x >= PADDED_SIDE as i32 || z >= PADDED_SIDE as i32 || y >= CHUNK_HEIGHT as i32 { return AIR; }
    v[pindex(x as usize, y as usize, z as usize)]
}

#[inline(always)]
fn set_pad(v: &mut [u8], x: i32, y: i32, z: i32, id: u8) {
    if x >= 0 && z >= 0 && y >= 0 && x < PADDED_SIDE as i32 && z < PADDED_SIDE as i32 && y < CHUNK_HEIGHT as i32 {
        v[pindex(x as usize, y as usize, z as usize)] = id;
    }
}

#[inline(always)]
fn solid(id: u8) -> bool { id != AIR && id != WATER }
#[inline(always)]
fn in_xz(x: i32, z: i32) -> bool { x >= 0 && z >= 0 && x < PADDED_SIDE as i32 && z < PADDED_SIDE as i32 }
#[inline]
fn get_wy(v: &[u8], x: i32, wy: i32, z: i32) -> u8 {
    if wy < WORLD_MIN_Y || wy >= WORLD_MAX_Y { return AIR; }
    padded_block(v, x, y_to_index(wy) as i32, z)
}
#[inline]
fn put(v: &mut [u8], x: i32, wy: i32, z: i32, id: u8) {
    if wy <= FLOOR_Y || wy >= WORLD_MAX_Y { return; }
    set_pad(v, x, y_to_index(wy) as i32, z, id);
}
#[inline]
fn carve(v: &mut [u8], x: i32, wy: i32, z: i32) {
    if wy <= FLOOR_Y || wy >= WORLD_MAX_Y { return; }
    let yi = y_to_index(wy) as i32;
    if solid(padded_block(v, x, yi, z)) { set_pad(v, x, yi, z, AIR); }
}
#[inline]
fn place_if_air(v: &mut [u8], x: i32, wy: i32, z: i32, id: u8) {
    if get_wy(v, x, wy, z) == AIR { put(v, x, wy, z, id); }
}
#[inline]
fn force(v: &mut [u8], x: i32, wy: i32, z: i32, id: u8) { put(v, x, wy, z, id); }
#[inline]
fn to_pad(wx: i64, wz: i64, base_x: i64, base_z: i64) -> (i32, i32) {
    ((wx - base_x) as i32 + PAD as i32, (wz - base_z) as i32 + PAD as i32)
}

// ------------------------------------------------------------
// NATURAL STREAMS AND WATERFALLS
// ------------------------------------------------------------
fn place_natural_waterfalls(v: &mut [u8], base_x: i64, base_z: i64, seed: u64) {
    const CELL: i64 = 224;
    const REACH: i64 = 104;
    const STREAM_STEPS: i32 = 38;
    const STEP: i64 = 2;
    const DIRECTIONS: [(i64, i64); 8] = [
        (1, 0), (1, 1), (0, 1), (-1, 1),
        (-1, 0), (-1, -1), (0, -1), (1, -1),
    ];
    let min_x = (base_x - REACH - PAD as i64).div_euclid(CELL);
    let max_x = (base_x + CHUNK_SIZE as i64 + REACH + PAD as i64).div_euclid(CELL);
    let min_z = (base_z - REACH - PAD as i64).div_euclid(CELL);
    let max_z = (base_z + CHUNK_SIZE as i64 + REACH + PAD as i64).div_euclid(CELL);

    for cell_z in min_z..=max_z {
        for cell_x in min_x..=max_x {
            let h = hash2(seed ^ tag(b"waterfall-sites"), cell_x, cell_z);
            if h % 100 >= 24 {
                continue;
            }
            let wx = cell_x * CELL + ((h >> 8) % CELL as u64) as i64;
            let wz = cell_z * CELL + ((h >> 19) % CELL as u64) as i64;
            if (wx as f64).hypot(wz as f64) < 210.0 {
                continue;
            }
            if wx + REACH < base_x - PAD as i64
                || wx - REACH > base_x + CHUNK_SIZE as i64 + PAD as i64
                || wz + REACH < base_z - PAD as i64
                || wz - REACH > base_z + CHUNK_SIZE as i64 + PAD as i64
            {
                continue;
            }

            let source_y = surface_height(seed, wx, wz);
            if source_y < SEA_LEVEL + 46 {
                continue;
            }

            // Find a real downhill starting bearing; reject ridges with no
            // meaningful drop so these features read as springs, not trenches.
            let mut heading = (0_i64, 0_i64);
            let mut lowest = source_y;
            for (dx, dz) in DIRECTIONS {
                let y = surface_height(seed, wx + dx * 22, wz + dz * 22);
                if y < lowest {
                    lowest = y;
                    heading = (dx, dz);
                }
            }
            if source_y - lowest < 12 {
                continue;
            }

            let mut current_x = wx;
            let mut current_z = wz;
            let mut previous_y = source_y;
            let mut lowest_y = source_y;
            let mut fall_count = 0_i32;
            let width = 1 + ((h >> 25) & 1) as i32;

            // Small spring bowl, edged with naturally irregular stone.
            for dz in -2_i64..=2 {
                for dx in -2_i64..=2 {
                    let d2 = dx * dx + dz * dz;
                    if d2 > 5 {
                        continue;
                    }
                    let x = wx + dx;
                    let z = wz + dz;
                    let g = surface_height(seed, x, z);
                    let (px, pz) = to_pad(x, z, base_x, base_z);
                    if !in_xz(px, pz) {
                        continue;
                    }
                    if d2 >= 4 && hash2(h, x, z) % 3 == 0 {
                        put(v, px, g + 1, pz, MOSSY_STONE);
                    } else {
                        put(v, px, g + 1, pz, WATER);
                    }
                }
            }

            // Follow the lowest neighboring terrain while retaining a little
            // heading inertia. This makes a winding stream that actually runs
            // downhill instead of a straight, fixed-bearing trench.
            for step in 0_i32..STREAM_STEPS {
                let mut best = (current_x + heading.0 * STEP, current_z + heading.1 * STEP);
                let mut best_y = surface_height(seed, best.0, best.1);
                let mut best_score = best_y as f64 + 3.0;

                for (dx, dz) in DIRECTIONS {
                    let dot = (dx * heading.0 + dz * heading.1) as f64;
                    if dot < -0.25 {
                        continue;
                    }
                    let nx = current_x + dx * STEP;
                    let nz = current_z + dz * STEP;
                    let ny = surface_height(seed, nx, nz);
                    let turn_penalty = (2.0 - dot / 2.0).max(0.0) * 1.8;
                    let lateral = noise2(nx as f64, nz as f64, 0.021, h ^ tag(b"spring-meander")) * 0.55;
                    let score = ny as f64 + turn_penalty + lateral;
                    if score < best_score {
                        best = (nx, nz);
                        best_y = ny;
                        best_score = score;
                    }
                }

                // Stop at a real local divide rather than letting water climb
                // over a ridge. Flat steps are allowed; uphill steps are not.
                if best_y > previous_y + 1 {
                    break;
                }
                let dx = best.0 - current_x;
                let dz = best.1 - current_z;
                let norm = ((dx * dx + dz * dz) as f64).sqrt().max(1.0);
                heading = ((dx as f64 / norm).round() as i64, (dz as f64 / norm).round() as i64);
                if heading == (0, 0) {
                    heading = (dx.signum(), dz.signum());
                }
                current_x = best.0;
                current_z = best.1;
                let center_y = best_y;
                let side_x = -(heading.1 as f64);
                let side_z = heading.0 as f64;

                for across in -width..=width {
                    let x = current_x + (side_x * across as f64).round() as i64;
                    let z = current_z + (side_z * across as f64).round() as i64;
                    let local_ground = surface_height(seed, x, z);
                    let (px, pz) = to_pad(x, z, base_x, base_z);
                    if !in_xz(px, pz) {
                        continue;
                    }

                    put(v, px, local_ground + 1, pz, WATER);
                    if previous_y > local_ground + 1 {
                        fall_count += 1;
                        for wy in local_ground + 2..=previous_y + 1 {
                            if get_wy(v, px, wy, pz) == AIR {
                                put(v, px, wy, pz, WATER);
                            }
                        }
                    }
                }

                previous_y = center_y;
                lowest_y = lowest_y.min(center_y);
                if step > 5 && source_y - lowest_y < 4 {
                    // It has not found a descent; avoid an unnaturally long
                    // flat stream across a plateau.
                    break;
                }
            }

            // The plunge pool is centred on the actual last stream point.
            // It receives the cascade without a disconnected, arbitrary pond.
            if fall_count > 0 {
                for dz in -4_i64..=4 {
                    for dx in -4_i64..=4 {
                        if dx * dx + dz * dz > 16 {
                            continue;
                        }
                        let x = current_x + dx;
                        let z = current_z + dz;
                        let g = surface_height(seed, x, z);
                        let (px, pz) = to_pad(x, z, base_x, base_z);
                        if in_xz(px, pz) {
                            put(v, px, g + 1, pz, WATER);
                        }
                    }
                }
            }
        }
    }
}

// Water columns at drops between adjacent river reaches become narrow cascades.
// This pass is deterministic and operates only on the current padded chunk.
fn connect_river_cascades(v: &mut [u8], cols: &[ColumnData]) {
    for pz in 1..PADDED_SIDE - 1 {
        for px in 1..PADDED_SIDE - 1 {
            let c = cols[pz * PADDED_SIDE + px];
            if !c.is_river || c.water_level == i32::MIN {
                continue;
            }
            let neighbors = [
                (px - 1, pz), (px + 1, pz), (px, pz - 1), (px, pz + 1),
            ];
            let mut target: Option<(usize, usize, ColumnData)> = None;
            for (nx, nz) in neighbors {
                let n = cols[nz * PADDED_SIDE + nx];
                if !n.is_river || n.water_level == i32::MIN {
                    continue;
                }
                if n.water_level + 2 <= c.water_level && n.surface + 2 <= c.surface {
                    if target.map_or(true, |(_, _, old)| n.water_level < old.water_level) {
                        target = Some((nx, nz, n));
                    }
                }
            }
            if let Some((nx, nz, lower)) = target {
                for wy in lower.water_level + 1..=c.water_level {
                    if get_wy(v, nx as i32, wy, nz as i32) == AIR {
                        put(v, nx as i32, wy, nz as i32, WATER);
                    }
                }
            }
        }
    }
}

// ============================================================
// LARGE-SCALE 3D CAVE SYSTEMS
// ============================================================
fn carve_3d_caves(
    v: &mut [u8], cols: &[ColumnData], base_x: i64, base_z: i64, seed: u64,
    bmap_source: bool,
) {
    for pz in 0..PADDED_SIDE {
        for px in 0..PADDED_SIDE {
            let c = cols[pz * PADDED_SIDE + px];
            let gx = base_x + px as i64 - PAD as i64;
            let gz = base_z + pz as i64 - PAD as i64;

            // Keep the initial spawn plateau solid. This is deliberately much
            // smaller than the safe terrain blend, so caves appear nearby.
            if (gx as f64).hypot(gz as f64) < SPAWN_CAVE_EXCLUSION {
                continue;
            }
            if c.surface <= WORLD_MIN_Y + 40 {
                continue;
            }
            // BMAP ocean columns are water-covered seabed, not cave provinces.
            // Skipping them avoids spending the expensive 3D cave pass beneath
            // thousands of square kilometres of open ocean.
            if bmap_source && c.surface < SEA_LEVEL && c.cont < -0.7 {
                continue;
            }

            let xi = px as i32;
            let zi = pz as i32;
            // At 14 m/voxel, the upper 180 blocks already represent 2.5 km
            // of geology. Keep map-world caves in this upper crustal band;
            // ordinary procedural worlds retain their full deep cave range.
            let y_start = if bmap_source {
                (c.surface - 180).max(WORLD_MIN_Y + 16)
            } else {
                WORLD_MIN_Y + 16
            };
            // Always leave a roof above naturally generated caves. Actual
            // entrances are generated separately as deterministic sinkholes.
            let y_end = c.surface - 9;
            if y_end <= y_start {
                continue;
            }

            let volcanic = c.biome == Biome::Volcanic;
            for wy in y_start..y_end {
                let current = get_wy(v, xi, wy, zi);
                if !solid(current) {
                    continue;
                }

                let depth = c.surface - wy;
                if depth < 10 {
                    continue;
                }

                // One low-frequency 3D warp bends every cave family. Two
                // differently scaled fields intersect to form continuous,
                // branching tubes instead of broad, disconnected noise sheets.
                let warp = noise3(
                    gx as f64, wy as f64, gz as f64, 0.0037,
                    seed ^ tag(b"cave-domain-warp"),
                );
                let nx = gx as f64 + warp * 47.0;
                let ny = wy as f64 + warp * 24.0;
                let nz = gz as f64 - warp * 39.0;

                let tube_a = noise3(
                    nx, ny, nz, 0.0142,
                    seed ^ tag(b"cave-tube-primary"),
                );
                let tube_b = noise3(
                    nx + 613.0, ny - 271.0, nz + 1_047.0, 0.0191,
                    seed ^ tag(b"cave-tube-secondary"),
                );
                let chamber = fbm3(
                    nx - 1_337.0, ny * 0.88 + 421.0, nz + 719.0, 0.0048, 3,
                    seed ^ tag(b"cave-chamber-volumes"),
                );
                let cavern_shape = ridged3(
                    nx + 2_119.0, ny - 733.0, nz - 1_427.0, 0.0081, 2,
                    seed ^ tag(b"cave-cathedral-shaping"),
                );

                let deep_factor = smoothstep(55.0, 330.0, depth as f64);
                let tube_width = if volcanic { 0.067 } else { 0.047 + deep_factor * 0.018 };
                let tube = tube_a.abs() < tube_width && tube_b.abs() < (0.078 + deep_factor * 0.018);
                let branch = tube_a.abs() < (0.105 + deep_factor * 0.025)
                    && tube_b.abs() < (0.038 + deep_factor * 0.010);

                // Caverns occupy depth-dependent bands: rare shallow karst
                // rooms, large mid-level chambers, and broader deep cathedrals.
                let chamber_threshold = if depth < 105 {
                    if volcanic { 0.78 } else { 0.73 }
                } else if depth < 275 {
                    if volcanic { 0.66 } else { 0.61 }
                } else if depth < 470 {
                    0.56
                } else {
                    0.53
                };
                let room = depth > 34
                    && chamber > chamber_threshold
                    && cavern_shape > if depth > 260 { 0.34 } else { 0.46 };

                // Fracture planes form tall, irregular shafts. Requiring the
                // secondary 3D field to agree prevents endless straight slots.
                let shaft = depth > 18 && depth < 185 && tube_b > 0.16
                    && noise2(
                        gx as f64 + warp * 21.0,
                        gz as f64 - warp * 17.0,
                        0.0043,
                        seed ^ tag(b"cave-vertical-fractures"),
                    ).abs() < 0.027;

                if tube || branch || room || shaft {
                    carve(v, xi, wy, zi);

                    // Sparse geological inclusions; their coordinates are
                    // world-seeded, so adjacent chunks agree exactly.
                    let deposit = hash3(
                        seed ^ tag(b"cave-mineral-seams"),
                        gx,
                        wy as i64,
                        gz,
                    );
                    if volcanic && wy < -90 && deposit % 131 == 0 {
                        put(v, xi, wy, zi, MAGMA);
                    } else if wy < -145 && deposit % 173 == 0 {
                        put(v, xi, wy, zi, CRYSTAL);
                    } else if wy < -35 && deposit % 229 == 0 {
                        put(v, xi, wy, zi, CALCITE);
                    }
                }
            }
        }
    }
}

// Add rare stalagmites, stalactites and crystal teeth to already-carved rooms.
// The floor/ceiling test stops formations from appearing in open air outdoors.
fn decorate_caves(
    v: &mut [u8], cols: &[ColumnData], base_x: i64, base_z: i64, seed: u64,
    bmap_source: bool,
) {
    for pz in 0..PADDED_SIDE {
        for px in 0..PADDED_SIDE {
            let c = cols[pz * PADDED_SIDE + px];
            let gx = base_x + px as i64 - PAD as i64;
            let gz = base_z + pz as i64 - PAD as i64;
            if (gx as f64).hypot(gz as f64) < SPAWN_CAVE_EXCLUSION {
                continue;
            }
            if bmap_source && c.surface < SEA_LEVEL && c.cont < -0.7 {
                continue;
            }
            let xi = px as i32;
            let zi = pz as i32;
            let low = if bmap_source {
                (c.surface - 178).max(WORLD_MIN_Y + 18)
            } else {
                WORLD_MIN_Y + 18
            };
            let high = c.surface - 10;
            if high <= low {
                continue;
            }

            for wy in low..high {
                if get_wy(v, xi, wy, zi) != AIR {
                    continue;
                }
                let below = get_wy(v, xi, wy - 1, zi);
                let above = get_wy(v, xi, wy + 1, zi);
                let h = hash3(seed ^ tag(b"cave-speleothems"), gx, wy as i64, gz);

                if solid(below) && above == AIR && h % 181 == 0 {
                    let length = 1 + ((h >> 8) % 4) as i32;
                    let material = if h & 7 == 0 { CRYSTAL } else { CALCITE };
                    for k in 0..length {
                        if get_wy(v, xi, wy + k, zi) == AIR {
                            put(v, xi, wy + k, zi, material);
                        } else {
                            break;
                        }
                    }
                } else if solid(above) && below == AIR && h % 197 == 0 {
                    let length = 1 + ((h >> 11) % 4) as i32;
                    let material = if h & 15 == 1 { CRYSTAL } else { CALCITE };
                    for k in 0..length {
                        if get_wy(v, xi, wy - k, zi) == AIR {
                            put(v, xi, wy - k, zi, material);
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================
// MEGASTRUCTURES & FEATURES
// ============================================================
fn plantable_soil(id: u8) -> bool {
    matches!(id, GRASS | DIRT | MUD | CLAY | SAND | PODZOL | MYCELIUM)
}

fn grow_giant_tree(v: &mut [u8], wx: i64, wz: i64, ground: i32, base_x: i64, base_z: i64, seed: u64) {
    let (x, z) = to_pad(wx, wz, base_x, base_z);
    if !in_xz(x, z) || !plantable_soil(get_wy(v, x, ground, z)) {
        return;
    }
    let height = 25_i32 + (hash2(seed, wx, wz) % 15) as i32;
    if get_wy(v, x, ground + 1, z) != AIR || get_wy(v, x, ground + height, z) != AIR {
        return;
    }
    for y in ground + 1..=ground + height {
        if get_wy(v, x, y, z) != AIR { return; }
    }

    for y in 1_i32..=height {
        let r = if y < 5 { 2_i32 } else if y < height - 5 { 1_i32 } else { 2_i32 };
        for dz in -r..=r {
            for dx in -r..=r {
                if dx * dx + dz * dz <= r * r {
                    let (tx, tz) = to_pad(wx + dx as i64, wz + dz as i64, base_x, base_z);
                    if in_xz(tx, tz) { place_if_air(v, tx, ground + y, tz, WOOD); }
                }
            }
        }
    }

    let canopy_base = ground + height - 10;
    for layer in 0_i32..15_i32 {
        let y = canopy_base + layer;
        let r = (6.0 * (1.0 - ((layer as f64 - 7.0) / 8.0).abs())).round() as i32;
        for dz in -r..=r {
            for dx in -r..=r {
                if dx * dx + dz * dz <= r * r {
                    let (tx, tz) = to_pad(wx + dx as i64, wz + dz as i64, base_x, base_z);
                    if in_xz(tx, tz)
                        && hash2(seed, wx + dx as i64, wz + dz as i64 + layer as i64) % 9 != 0
                    {
                        place_if_air(v, tx, y, tz, LEAVES);
                    }
                }
            }
        }
    }
}
fn grow_ziggurat(v: &mut [u8], wx: i64, wz: i64, ground: i32, base_x: i64, base_z: i64, seed: u64) {
    let base_r = 6_i64;
    let steps = 5_i32;
    for step in 0..steps {
        let r = base_r - (step as i64) * 2;
        let y = ground + step * 3;
        for dz in -r..=r {
            for dx in -r..=r {
                let (px, pz) = to_pad(wx + dx, wz + dz, base_x, base_z);
                if !in_xz(px, pz) { continue; }
                
                let edge = dx.abs() == r || dz.abs() == r;
                let block = if edge { ORANGE_TERRACOTTA } else { SANDSTONE };
                for k in 0..3_i32 {
                    let break_up = step > 0 && hash2(seed, wx + dx, wz + dz) % 5 == 0;
                    if !break_up { place_if_air(v, px, y + k, pz, block); }
                }
            }
        }
    }
    let (px, pz) = to_pad(wx, wz, base_x, base_z);
    if in_xz(px, pz) {
        place_if_air(v, px, ground + steps * 3 + 1, pz, UMBER);
        place_if_air(v, px, ground + steps * 3 + 2, pz, CRYSTAL);
    }
}

fn grow_sunken_temple(v: &mut [u8], wx: i64, wz: i64, ground: i32, base_x: i64, base_z: i64, seed: u64) {
    let r = 6_i64;
    for dz in -r..=r {
        for dx in -r..=r {
            let (px, pz) = to_pad(wx + dx, wz + dz, base_x, base_z);
            if !in_xz(px, pz) { continue; }
            
            force(v, px, ground, pz, PRISMARINE);
            
            let edge = dx.abs() == r || dz.abs() == r;
            let corner = dx.abs() == r && dz.abs() == r;
            if corner {
                for y in 1_i32..=12_i32 { force(v, px, ground + y, pz, PRISMARINE); }
                force(v, px, ground + 13_i32, pz, CRYSTAL);
            } else if edge && (dx + dz).abs() % 3 == 0 {
                for y in 1_i32..=10_i32 {
                    let broken = y > 6 && hash2(seed, wx + dx, wz + dz + y as i64) % 3 == 0;
                    if !broken { force(v, px, ground + y, pz, MOSSY_STONE); }
                }
            }
        }
    }
}

fn carve_karst_sinkhole(v: &mut [u8], cols: &[ColumnData], wx: i64, wz: i64, ground: i32, base_x: i64, base_z: i64, seed: u64) {
    let h = hash2(seed ^ tag(b"karst-sinkhole-shape"), wx, wz);
    let radius = 13_i64 + (h % 7) as i64;
    let depth = 10_i32 + ((h >> 5) % 11) as i32;

    // A terrain-following funnel avoids floating edges on sloped hillsides.
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            let distance = ((dx * dx + dz * dz) as f64).sqrt();
            if distance > radius as f64 {
                continue;
            }
            let local_x = wx + dx;
            let local_z = wz + dz;
            let (px, pz) = to_pad(local_x, local_z, base_x, base_z);
            if !in_xz(px, pz) {
                continue;
            }
            let local_ground = cols[pz as usize * PADDED_SIDE + px as usize].surface;
            let falloff = (1.0 - distance / radius as f64).max(0.0).powf(1.55);
            let local_depth = (depth as f64 * falloff).round() as i32;
            let floor = local_ground - local_depth;
            for wy in floor..=local_ground {
                carve(v, px, wy, pz);
            }
            if distance > radius as f64 - 1.8 && h & 3 == 0 {
                put(v, px, local_ground - 1, pz, MOSSY_STONE);
            }
        }
    }

    // A shallow, sloping passage leaves the bowl. There is deliberately no
    // vertical throat: the entrance should feel like a natural hillside doline,
    // not a deep well that forces the player to climb a sheer shaft.
    let angle = (h as f64 / u64::MAX as f64) * std::f64::consts::TAU;
    let dir_x = angle.cos();
    let dir_z = angle.sin();
    let side_x = -dir_z;
    let side_z = dir_x;
    for step in 0_i32..=40_i32 {
        let t = step as f64;
        let cx = wx + (dir_x * t).round() as i64;
        let cz = wz + (dir_z * t).round() as i64;
        let cy = ground - depth + 3 - (t * 0.16).round() as i32;
        for across in -2_i32..=2_i32 {
            for dy in -2_i32..=2_i32 {
                if across * across + dy * dy > 5 {
                    continue;
                }
                let x = cx + (side_x * across as f64).round() as i64;
                let z = cz + (side_z * across as f64).round() as i64;
                let (px, pz) = to_pad(x, z, base_x, base_z);
                if in_xz(px, pz) {
                    carve(v, px, cy + dy, pz);
                }
            }
        }
    }

    // A modest terminal chamber rewards following the passage without creating
    // another vertical pit beneath the entrance.
    let end_x = wx + (dir_x * 40.0).round() as i64;
    let end_z = wz + (dir_z * 40.0).round() as i64;
    let end_y = ground - depth - 4;
    for dy in -3_i32..=3_i32 {
        for dz in -5_i64..=5_i64 {
            for dx in -5_i64..=5_i64 {
                if dx * dx + dz * dz + (dy as i64 * dy as i64) > 35 {
                    continue;
                }
                let (px, pz) = to_pad(end_x + dx, end_z + dz, base_x, base_z);
                if in_xz(px, pz) {
                    carve(v, px, end_y + dy, pz);
                }
            }
        }
    }
}

// Deterministic karst-site lookup shared by spawn selection and chunk generation.
#[inline]
fn karst_site(seed: u64, cell_x: i64, cell_z: i64) -> Option<(i64, i64, u64)> {
    let h = hash2(seed ^ tag(b"karst-entrance-regions"), cell_x, cell_z);
    if h % 17 != 0 {
        return None;
    }
    let span = (KARST_CELL - 64) as u64;
    let x = cell_x * KARST_CELL + 32 + ((h >> 8) % span) as i64;
    let z = cell_z * KARST_CELL + 32 + ((h >> 19) % span) as i64;
    Some((x, z, h))
}

fn near_karst_entrance(seed: u64, x: i64, z: i64) -> bool {
    let cell_x = x.div_euclid(KARST_CELL);
    let cell_z = z.div_euclid(KARST_CELL);
    for dz in -1_i64..=1 {
        for dx in -1_i64..=1 {
            if let Some((sx, sz, _h)) = karst_site(seed, cell_x + dx, cell_z + dz) {
                let reach = KARST_REACH - 8;
                let ox = x - sx;
                let oz = z - sz;
                if ox * ox + oz * oz <= reach * reach {
                    return true;
                }
            }
        }
    }
    false
}

fn place_cave_entrances(v: &mut [u8], cols: &[ColumnData], base_x: i64, base_z: i64, seed: u64) {
    let min_x = (base_x - KARST_REACH - PAD as i64).div_euclid(KARST_CELL);
    let max_x = (base_x + CHUNK_SIZE as i64 + KARST_REACH + PAD as i64).div_euclid(KARST_CELL);
    let min_z = (base_z - KARST_REACH - PAD as i64).div_euclid(KARST_CELL);
    let max_z = (base_z + CHUNK_SIZE as i64 + KARST_REACH + PAD as i64).div_euclid(KARST_CELL);

    for cell_z in min_z..=max_z {
        for cell_x in min_x..=max_x {
            let Some((wx, wz, _site_hash)) = karst_site(seed, cell_x, cell_z) else {
                continue;
            };
            if (wx as f64).hypot(wz as f64) < 135.0 {
                continue;
            }
            if wx + KARST_REACH < base_x - PAD as i64
                || wx - KARST_REACH > base_x + CHUNK_SIZE as i64 + PAD as i64
                || wz + KARST_REACH < base_z - PAD as i64
                || wz - KARST_REACH > base_z + CHUNK_SIZE as i64 + PAD as i64
            {
                continue;
            }
            let ground = surface_height(seed, wx, wz);
            if ground <= SEA_LEVEL + 34 {
                continue;
            }
            let climate = noise2(wx as f64, wz as f64, 0.0011, seed ^ tag(b"karst-rock-provinces"));
            if climate < -0.62 {
                continue;
            }
            carve_karst_sinkhole(v, cols, wx, wz, ground, base_x, base_z, seed);
        }
    }
}

// ------------------------------------------------------------
// STRUCTURE STAMPING
// ------------------------------------------------------------
#[inline(always)]
fn put_world(v: &mut [u8], wx: i64, wy: i32, wz: i64, base_x: i64, base_z: i64, id: u8) {
    let (px, pz) = to_pad(wx, wz, base_x, base_z);
    if in_xz(px, pz) { force(v, px, wy, pz, id); }
}

#[inline(always)]
fn chunk_column_seed(seed: u64, x: i64, z: i64) -> u64 {
    let cx = x.div_euclid(CHUNK_SIZE as i64);
    let cz = z.div_euclid(CHUNK_SIZE as i64);
    hash2(seed ^ tag(b"independent-chunk-seeds"), cx, cz)
}

fn build_house(
    v: &mut [u8], wx: i64, wz: i64, ground: i32,
    base_x: i64, base_z: i64, seed: u64,
    half_w: i32, half_d: i32, floors: i32, style: u64,
) {
    let wall = match style % 5 {
        0 => WOOD, 1 => STONE, 2 => SANDSTONE, 3 => MOSSY_STONE, _ => TERRACOTTA,
    };
    let roof = match (style / 2) % 5 {
        0 => UMBER, 1 => PODZOL, 2 => RED_SANDSTONE,
        3 => ANDESITE, _ => ORANGE_TERRACOTTA,
    };
    let floor = if style % 2 == 0 { WOOD } else { GRANITE };
    let floor_height = 6_i32;
    let wall_top = ground + floors * floor_height;

    for dz in -half_d..=half_d {
        for dx in -half_w..=half_w {
            let edge = dx.abs() == half_w || dz.abs() == half_d;
            put_world(v, wx + dx as i64, ground, wz + dz as i64, base_x, base_z, floor);
            if !edge {
                let (px, pz) = to_pad(wx + dx as i64, wz + dz as i64, base_x, base_z);
                if in_xz(px, pz) {
                    for wy in ground + 1..=wall_top + half_w.min(half_d) {
                        carve(v, px, wy, pz);
                    }
                }
            }

            // Clear the interior, lay each storey, then build the outer walls.
            for level in 1..=floors {
                let floor_y = ground + level * floor_height;
                if !edge {
                    put_world(v, wx + dx as i64, floor_y, wz + dz as i64, base_x, base_z, floor);
                }
            }

            if edge {
                for level in 0..floors {
                    let y0 = ground + level * floor_height;
                    for dy in 1..floor_height {
                        let wy = y0 + dy;
                        let front_door = dz == -half_d && dx == 0 && level == 0 && dy <= 2;
                        if front_door { continue; }
                        let window = dy == 2 && (
                            (dx == 0 && dz.abs() == half_d) ||
                            (dz == 0 && dx.abs() == half_w)
                        );
                        let block = if window { ICE } else { wall };
                        put_world(v, wx + dx as i64, wy, wz + dz as i64, base_x, base_z, block);
                    }
                }
            }
        }
    }

    // Staggered pitched roof. Its footprint shrinks as it rises, giving the
    // small houses a steep silhouette and larger buildings a broad roofline.
    let max_layer = half_w.min(half_d).max(2);
    for layer in 0..=max_layer {
        let rx = half_w + 1 - layer;
        let rz = half_d + 1 - layer;
        if rx < 1 || rz < 1 { break; }
        let roof_y = wall_top + layer;
        for dz in -rz..=rz {
            for dx in -rx..=rx {
                let (px, pz) = to_pad(wx + dx as i64, wz + dz as i64, base_x, base_z);
                if in_xz(px, pz) {
                    force(v, px, roof_y, pz, roof);
                }
            }
        }
    }

    // Every storey is a usable interior, not an empty hollow shell. Each floor
    // receives a different room plan, furniture, shelving, storage and a stair.
    for level in 0..floors {
        let fy = ground + level * floor_height + 1;
        let interior_w = (half_w - 1).max(1);
        let interior_d = (half_d - 1).max(1);
        let room_seed = hash2(seed ^ tag(b"house-interior-plan"), wx + level as i64 * 13, wz - level as i64 * 17);

        // Alternating room divider with a real doorway.
        if half_w >= 4 && half_d >= 4 {
            for dz in -interior_d..=interior_d {
                if dz.abs() <= 1 { continue; }
                for dy in 0..4 {
                    let block = if dy == 0 || dy == 3 { wall } else if dy == 2 && dz % 3 == 0 { ICE } else { wall };
                    put_world(v, wx, fy + dy, wz + dz as i64, base_x, base_z, block);
                }
            }
        }

        // Dining table, four seats and an inlaid central tile.
        for (dx, dz) in [(-1_i64, -1_i64), (1, -1), (-1, 1), (1, 1)] {
            put_world(v, wx + dx, fy, wz + dz, base_x, base_z, WOOD);
        }
        put_world(v, wx, fy + 1, wz, base_x, base_z, WOOD);
        put_world(v, wx, fy + 2, wz, base_x, base_z, WOOD);
        put_world(v, wx, fy + 1, wz - 2, base_x, base_z, UMBER);

        // Wall-length bookcase / storage shelves. Patterned blocks imply filled shelves.
        for dx in -interior_w..=interior_w {
            if dx % 2 == 0 {
                put_world(v, wx + dx as i64, fy + 1, wz + interior_d as i64, base_x, base_z, WOOD);
                if room_seed & 3 != 0 {
                    put_world(v, wx + dx as i64, fy + 2, wz + interior_d as i64, base_x, base_z,
                        if room_seed & 4 == 0 { CALCITE } else { UMBER });
                }
            }
        }

        // Bed alcove with wood frame and leaf-textured bedding.
        let bed_z = wz - interior_d as i64 + 1;
        for dx in [-1_i64, 0, 1] {
            put_world(v, wx + dx, fy, bed_z, base_x, base_z, WOOD);
            put_world(v, wx + dx, fy + 1, bed_z, base_x, base_z, LEAVES);
        }
        put_world(v, wx - 1, fy + 2, bed_z, base_x, base_z, SNOW);

        // Fireplace and hearth on an outer wall, safely decorative rather than
        // a simulated fire source. A stone mantel and magma core create a glow.
        let hearth_x = wx + interior_w as i64 - 1;
        let hearth_z = wz + interior_d as i64 - 1;
        put_world(v, hearth_x, fy, hearth_z, base_x, base_z, STONE);
        put_world(v, hearth_x, fy + 1, hearth_z, base_x, base_z, MAGMA);
        put_world(v, hearth_x, fy + 2, hearth_z, base_x, base_z, STONE);
        put_world(v, hearth_x, fy + 3, hearth_z, base_x, base_z, STONE);

        // Compact switchback stairs connect the storeys through an open shaft.
        if level + 1 < floors {
            for step in 0..floor_height {
                let sx = wx - interior_w as i64 + 1 + (step / 2) as i64;
                let sz = wz + interior_d as i64 - 1 - (step / 2) as i64;
                put_world(v, sx, fy + step, sz, base_x, base_z, WOOD);
            }
        }

        // A runner and corner planters stop large rooms feeling bare.
        for dz in -interior_d..=interior_d {
            if dz.abs() <= 1 {
                put_world(v, wx, fy, wz + dz as i64, base_x, base_z, PODZOL);
            }
        }
        for (dx, dz) in [(-interior_w, -interior_d), (interior_w, -interior_d), (-interior_w, interior_d), (interior_w, interior_d)] {
            put_world(v, wx + dx as i64, fy, wz + dz as i64, base_x, base_z, WOOD);
            put_world(v, wx + dx as i64, fy + 1, wz + dz as i64, base_x, base_z, LEAVES);
            put_world(v, wx + dx as i64, fy + 2, wz + dz as i64, base_x, base_z, LEAVES);
        }
    }

    // Chimney and small porch make buildings distinct without requiring new block IDs.
    let chimney_x = wx + (half_w - 2).max(1) as i64;
    let chimney_z = wz + (half_d - 2).max(1) as i64;
    for dy in 1..=4 {
        put_world(v, chimney_x, wall_top + dy, chimney_z, base_x, base_z, STONE);
    }
    for dx in -1_i32..=1 {
        put_world(v, wx + dx as i64, ground + 1, wz - half_d as i64 - 1, base_x, base_z, WOOD);
    }
    let _ = seed;
}

fn build_tower(
    v: &mut [u8], wx: i64, wz: i64, ground: i32,
    base_x: i64, base_z: i64, seed: u64, radius: i32, height: i32, style: u64,
) {
    let stone = if style & 1 == 0 { MOSSY_STONE } else { STONE };
    for dy in 0..height {
        let y = ground + dy;
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                let edge = dx.abs() == radius || dz.abs() == radius;
                if !edge { continue; }
                let window = dy > 3 && dy % 7 == 3 && (dx == 0 || dz == 0);
                let block = if window { ICE } else if dy % 6 == 0 { ANDESITE } else { stone };
                put_world(v, wx + dx as i64, y, wz + dz as i64, base_x, base_z, block);
            }
        }
        if dy % 6 == 0 {
            for dz in -radius + 1..=radius - 1 {
                for dx in -radius + 1..=radius - 1 {
                    put_world(v, wx + dx as i64, y, wz + dz as i64, base_x, base_z, WOOD);
                }
            }
            // Every tower level gets an occupied landing, storage nook and a
            // spiral-like stair marker instead of an empty vertical tube.
            if dy > 0 {
                put_world(v, wx, y + 1, wz, base_x, base_z, WOOD);
                put_world(v, wx + radius as i64 - 1, y + 1, wz, base_x, base_z, UMBER);
                put_world(v, wx + radius as i64 - 1, y + 2, wz, base_x, base_z, CALCITE);
                put_world(v, wx - 1, y + 1, wz + 1, base_x, base_z, WOOD);
                put_world(v, wx, y + 1, wz + 1, base_x, base_z, WOOD);
            }
        }
    }
    for dy in 0..=3 {
        for dz in -radius - dy..=radius + dy {
            for dx in -radius - dy..=radius + dy {
                if dx.abs() == radius + dy || dz.abs() == radius + dy {
                    put_world(v, wx + dx as i64, ground + height + dy, wz + dz as i64, base_x, base_z, roof_block(style));
                }
            }
        }
    }
    put_world(v, wx, ground + height + 4, wz, base_x, base_z, CRYSTAL);
    let _ = seed;
}

#[inline(always)]
fn roof_block(style: u64) -> u8 {
    match style % 4 { 0 => UMBER, 1 => RED_SANDSTONE, 2 => ANDESITE, _ => ORANGE_TERRACOTTA }
}

fn build_path(v: &mut [u8], ax: i64, az: i64, bx: i64, bz: i64, y: i32, base_x: i64, base_z: i64) {
    let dx = bx - ax;
    let dz = bz - az;
    let steps = dx.abs().max(dz.abs()).max(1);
    for step in 0..=steps {
        let t = step as f64 / steps as f64;
        let x = ax + (dx as f64 * t).round() as i64;
        let z = az + (dz as f64 * t).round() as i64;
        put_world(v, x, y, z, base_x, base_z, GRAVEL);
        if step % 3 == 0 {
            put_world(v, x + 1, y, z, base_x, base_z, GRAVEL);
        }
    }
}

fn build_village(v: &mut [u8], wx: i64, wz: i64, ground: i32, base_x: i64, base_z: i64, seed: u64) {
    let h = hash2(seed ^ tag(b"village-layout"), wx, wz);
    let count = 12 + (h % 9) as usize;
    let rotation = (h as f64 / u64::MAX as f64) * std::f64::consts::TAU;
    build_tower(v, wx, wz, ground, base_x, base_z, seed, 4, 22 + (h % 13) as i32, h);

    for i in 0..count {
        let angle = rotation + i as f64 * std::f64::consts::TAU / count as f64;
        let radius = 27.0 + ((hash2(seed, wx + i as i64, wz - i as i64) >> 8) % 34) as f64;
        let hx = wx + (angle.cos() * radius).round() as i64;
        let hz = wz + (angle.sin() * radius).round() as i64;
        let hy = surface_height(seed, hx, hz);
        if (hy - ground).abs() > 13 || hy <= SEA_LEVEL + 2 { continue; }
        let style = hash2(seed ^ tag(b"village-house-style"), hx, hz);
        let half_w = 4 + (style % 3) as i32;
        let half_d = 4 + ((style >> 4) % 4) as i32;
        let floors = 1 + ((style >> 9) % 3) as i32;
        build_house(v, hx, hz, hy, base_x, base_z, style, half_w, half_d, floors, style >> 12);
        build_path(v, wx, wz, hx, hz, ground + 1, base_x, base_z);
    }
    // Market square, covered stalls, well and communal hall make a real hub.
    for dz in -8_i32..=8 {
        for dx in -8_i32..=8 {
            if dx.abs() == 8 || dz.abs() == 8 || (dx.abs() < 3 && dz.abs() < 3) {
                put_world(v, wx + dx as i64, ground + 1, wz + dz as i64, base_x, base_z, GRAVEL);
            }
        }
    }
    for (dx, dz) in [(-6_i64, -6_i64), (6, -6), (-6, 6), (6, 6)] {
        for dy in 1..=5 {
            put_world(v, wx + dx, ground + dy, wz + dz, base_x, base_z, WOOD);
        }
        put_world(v, wx + dx, ground + 6, wz + dz, base_x, base_z, UMBER);
        for ox in -2_i64..=2 {
            put_world(v, wx + dx + ox, ground + 5, wz + dz, base_x, base_z, UMBER);
        }
    }
    // Well basin with a raised rim and roof posts.
    for dy in 1..=2 {
        for dz in -2_i64..=2 {
            for dx in -2_i64..=2 {
                if dx.abs() == 2 || dz.abs() == 2 {
                    put_world(v, wx + dx, ground + dy, wz + dz, base_x, base_z, STONE);
                }
            }
        }
    }
    for (dx, dz) in [(-2_i64, -2_i64), (2, -2), (-2, 2), (2, 2)] {
        put_world(v, wx + dx, ground + 5, wz + dz, base_x, base_z, WOOD);
    }
    put_world(v, wx, ground + 1, wz, base_x, base_z, WATER);
    // Large communal hall: three furnished storeys and a broad roof.
    build_house(v, wx + 1, wz + 24, ground, base_x, base_z, seed ^ tag(b"village-great-hall"), 9, 8, 3, h >> 7);
}

fn build_manor(v: &mut [u8], wx: i64, wz: i64, ground: i32, base_x: i64, base_z: i64, seed: u64) {
    let style = hash2(seed ^ tag(b"manor-style"), wx, wz);
    build_house(v, wx, wz, ground, base_x, base_z, seed, 13, 11, 2, style);
    for (dx, dz) in [(-11_i64, -9_i64), (11, -9), (-11, 9), (11, 9)] {
        build_tower(v, wx + dx, wz + dz, ground, base_x, base_z, seed, 3, 26 + (style % 9) as i32, style);
    }
    // Grand front steps.
    for step in 1..=5_i64 {
        for dx in -2_i64..=2 {
            put_world(v, wx + dx, ground + 1, wz - 11 - step, base_x, base_z, STONE);
        }
    }
}

fn build_castle(v: &mut [u8], wx: i64, wz: i64, ground: i32, base_x: i64, base_z: i64, seed: u64) {
    let radius = 19_i32;
    let wall_h = 9_i32;
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            if dx.abs() != radius && dz.abs() != radius { continue; }
            let gate = dz == -radius && dx.abs() <= 2;
            if gate { continue; }
            for dy in 1..=wall_h {
                let block = if dy % 4 == 0 { ANDESITE } else { MOSSY_STONE };
                put_world(v, wx + dx as i64, ground + dy, wz + dz as i64, base_x, base_z, block);
            }
            put_world(v, wx + dx as i64, ground + wall_h + 1, wz + dz as i64, base_x, base_z, STONE);
        }
    }
    for dx in [-radius, radius] {
        for dz in [-radius, radius] {
            build_tower(v, wx + dx as i64, wz + dz as i64, ground, base_x, base_z, seed, 4, 31, dx as u64 ^ dz as u64);
        }
    }
    // Multi-storey great keep dominates the courtyard.
    build_house(v, wx, wz, ground, base_x, base_z, seed, 9, 8, 4, seed ^ 0xCA57_1E);
    // Filled courtyard buildings: barracks, chapel and storehouse.
    build_house(v, wx - 10, wz + 8, ground, base_x, base_z, seed ^ tag(b"castle-barracks"), 5, 7, 2, seed >> 7);
    build_house(v, wx + 10, wz + 8, ground, base_x, base_z, seed ^ tag(b"castle-chapel"), 5, 7, 2, seed >> 11);
    build_house(v, wx, wz - 11, ground, base_x, base_z, seed ^ tag(b"castle-storehouse"), 7, 5, 2, seed >> 15);
    // Courtyard paving and a central fountain plinth.
    for dz in -7_i64..=7 {
        for dx in -7_i64..=7 {
            if (dx + dz).rem_euclid(3) == 0 {
                put_world(v, wx + dx, ground + 1, wz + dz, base_x, base_z, GRAVEL);
            }
        }
    }
    put_world(v, wx, ground + 2, wz, base_x, base_z, PRISMARINE);
    put_world(v, wx, ground + 3, wz, base_x, base_z, WATER);
}

fn build_ruin(v: &mut [u8], wx: i64, wz: i64, ground: i32, base_x: i64, base_z: i64, seed: u64, radius: i32) {
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            if dx.abs() != radius && dz.abs() != radius { continue; }
            let h = hash2(seed, wx + dx as i64, wz + dz as i64);
            let height = 2 + (h % 9) as i32;
            if h % 5 == 0 { continue; }
            for dy in 1..=height {
                let block = if dy % 3 == 0 { ANDESITE } else { MOSSY_STONE };
                put_world(v, wx + dx as i64, ground + dy, wz + dz as i64, base_x, base_z, block);
            }
        }
    }
    for i in -2_i32..=2 {
        put_world(v, wx + i as i64, ground + 1, wz, base_x, base_z, PRISMARINE);
        put_world(v, wx, ground + 1, wz + i as i64, base_x, base_z, PRISMARINE);
    }
    put_world(v, wx, ground + 2, wz, base_x, base_z, CRYSTAL);
}

fn build_lighthouse(v: &mut [u8], wx: i64, wz: i64, ground: i32, base_x: i64, base_z: i64, seed: u64) {
    build_tower(v, wx, wz, ground, base_x, base_z, seed, 5, 38, seed);
    for dz in -7_i32..=7 {
        for dx in -7_i32..=7 {
            if dx.abs() == 7 || dz.abs() == 7 {
                put_world(v, wx + dx as i64, ground + 39, wz + dz as i64, base_x, base_z, UMBER);
            }
        }
    }
    put_world(v, wx, ground + 42, wz, base_x, base_z, CRYSTAL);
}

fn build_sky_bridge(
    v: &mut [u8], ax: i64, az: i64, ay: i32,
    bx: i64, bz: i64, by: i32, base_x: i64, base_z: i64,
) {
    let dx = bx - ax;
    let dz = bz - az;
    let steps = dx.abs().max(dz.abs()).max(1);
    let wide_axis_z = dx.abs() >= dz.abs();
    for step in 0..=steps {
        let t = step as f64 / steps as f64;
        let x = ax + (dx as f64 * t).round() as i64;
        let z = az + (dz as f64 * t).round() as i64;
        let y = ay + ((by - ay) as f64 * t).round() as i32;
        for side in -1_i64..=1_i64 {
            let (px, pz) = if wide_axis_z { (x, z + side) } else { (x + side, z) };
            put_world(v, px, y, pz, base_x, base_z, WOOD);
            if side != 0 && step % 3 == 0 {
                put_world(v, px, y + 1, pz, base_x, base_z, WOOD);
                put_world(v, px, y + 2, pz, base_x, base_z, WOOD);
            }
        }
        if step % 7 == 0 {
            put_world(v, x, y - 1, z, base_x, base_z, WOOD);
            put_world(v, x, y - 2, z, base_x, base_z, WOOD);
        }
    }
}
fn build_floating_island(
    v: &mut [u8], wx: i64, wz: i64, center_y: i32,
    rx: i32, rz: i32, depth: i32, base_x: i64, base_z: i64, seed: u64,
) {
    let min_dx = (base_x - PAD as i64 - wx).max(-(rx as i64));
    let max_dx = (base_x + CHUNK_SIZE as i64 + PAD as i64 - 1 - wx).min(rx as i64);
    let min_dz = (base_z - PAD as i64 - wz).max(-(rz as i64));
    let max_dz = (base_z + CHUNK_SIZE as i64 + PAD as i64 - 1 - wz).min(rz as i64);
    if min_dx > max_dx || min_dz > max_dz { return; }

    for dz in min_dz..=max_dz {
        for dx in min_dx..=max_dx {
            let gx = wx + dx;
            let gz = wz + dz;
            let n = fbm2(gx as f64, gz as f64, 0.026, 3, seed ^ tag(b"sky-island-coast"));
            let fine = noise2(gx as f64, gz as f64, 0.075, seed ^ tag(b"sky-island-edge"));
            let qx = dx as f64 / rx as f64;
            let qz = dz as f64 / rz as f64;
            let q = (qx * qx + qz * qz).sqrt() + n * 0.075 + fine * 0.035;
            if q >= 1.0 { continue; }

            let dome = (1.0 - q * q).max(0.0).sqrt();
            let crown_noise = noise2(gx as f64, gz as f64, 0.043, seed ^ tag(b"sky-island-crown"));
            let top = center_y + 7 + (dome * 5.0 + crown_noise * 3.2).round() as i32;
            let bottom = center_y - 5 - (dome * depth as f64 + n.abs() * 4.0).round() as i32;
            for y in bottom..=top {
                let shell_depth = (y - bottom).min(top - y) as f64;
                let volume_warp = noise3(
                    gx as f64, y as f64, gz as f64, 0.027,
                    seed ^ tag(b"sky-island-volume-warp"),
                );
                // Preserve the cap and base but erode the interior boundary in 3D.
                if y != top && y != bottom && shell_depth + volume_warp * 2.8 < 0.35 {
                    continue;
                }
                let block = if y == top {
                    if center_y > 405 { SNOW } else { GRASS }
                } else if y >= top - 3 {
                    DIRT
                } else if y < center_y - depth / 2 {
                    if (hash2(seed, gx, gz) & 7) == 0 { BASALT } else { DEEPSLATE }
                } else {
                    STONE
                };
                put_world(v, gx, y, gz, base_x, base_z, block);
            }
            // Sparse hanging rock teeth give the underside a broken silhouette.
            let tooth = hash2(seed ^ tag(b"sky-island-teeth"), gx, gz);
            if tooth % 23 == 0 {
                let length = 2 + ((tooth >> 8) % 7) as i32;
                for k in 1..=length {
                    put_world(v, gx, bottom - k, gz, base_x, base_z, BASALT);
                }
            }

            // Floating islands can support their own miniature ecosystems.
            // Tree rolls are world-coordinate hashed, so adjacent chunks build
            // exactly the same canopy rather than creating edge seams.
            let flora = hash2(seed ^ tag(b"sky-island-flora"), gx, gz);
            if flora % 1_100 == 0 {
                let (tx, tz) = to_pad(gx, gz, base_x, base_z);
                let kind = if flora & 3 == 0 { 2 } else if flora & 1 == 0 { 0 } else { 1 };
                grow_tree(v, tx, tz, top, kind, flora);
            } else if flora % 173 == 0 {
                put_world(v, gx, top + 1, gz, base_x, base_z, CRYSTAL);
            }
        }
    }
}

// Each sky landmark receives an absolute, world-seeded altitude. The chosen
// Y coordinate never follows terrain; a site is skipped if the footprint would
// intersect a mountain, rather than silently moving the city to another level.
fn sky_landmark_altitude(seed: u64, wx: i64, wz: i64, h: u64, city: bool) -> i32 {
    let band = ((h >> 23) & 3) as usize;
    // Four clearly separated absolute altitude bands. They are intentionally
    // high enough to clear the new continental terrain, but leave headroom for
    // city towers and the world ceiling. The height never follows local ground.
    let (low, span) = if city {
        [(278_i32, 42_i32), (342, 46), (406, 46), (466, 38)][band]
    } else {
        [(258_i32, 44_i32), (322, 48), (386, 48), (450, 48)][band]
    };
    let roll = ((h >> 7) & 0xFFFF) as f64 / 65_535.0;
    let broad_lift = fbm3(
        wx as f64,
        if city { 417.0 } else { 293.0 },
        wz as f64,
        0.00073,
        3,
        seed ^ tag(b"sky-altitude-provinces"),
    ) * 9.0;
    let ceiling_margin = if city { 112 } else { 66 };
    (low as f64 + roll * span as f64 + broad_lift)
        .round()
        .clamp(220.0, (CEIL_Y - ceiling_margin) as f64) as i32
}

// Keep the chosen altitude absolute. When high terrain occupies the footprint,
// skip this seed-site instead of shifting the island/city upward.
fn sky_site_has_clearance(
    seed: u64,
    wx: i64,
    wz: i64,
    center_y: i32,
    radius: i64,
    underside_clearance: i32,
) -> bool {
    let terrain_limit = center_y - underside_clearance;

    // Check a coarse 5x5 footprint including corners. This catches peaks that
    // the previous centre-plus-four-points test could miss below satellite isles.
    for gz in -2_i64..=2 {
        for gx in -2_i64..=2 {
            let x = wx + gx * radius / 2;
            let z = wz + gz * radius / 2;
            if surface_height(seed, x, z) >= terrain_limit {
                return false;
            }
        }
    }

    // Add an outer ring to cover the ends of bridges and the outer satellite
    // platforms. The altitude remains exactly center_y if this passes.
    for i in 0_i32..24_i32 {
        let angle = i as f64 * std::f64::consts::TAU / 24.0;
        let x = wx + (angle.cos() * radius as f64).round() as i64;
        let z = wz + (angle.sin() * radius as f64).round() as i64;
        if surface_height(seed, x, z) >= terrain_limit {
            return false;
        }
    }
    true
}

fn build_floating_archipelago(v: &mut [u8], wx: i64, wz: i64, base_x: i64, base_z: i64, world_seed: u64, site_seed: u64) {
    let h = hash2(site_seed ^ tag(b"floating-archipelago-layout"), wx, wz);
    let center_y = sky_landmark_altitude(world_seed, wx, wz, h, false);
    let rx = 26 + (h % 15) as i32;
    let rz = 23 + ((h >> 4) % 17) as i32;
    build_floating_island(v, wx, wz, center_y, rx, rz, 29, base_x, base_z, h);

    // Satellite islands deliberately occupy different heights. Their vertical
    // offsets are large enough to create a true skyline, not a flat ring.
    let satellites = 3 + ((h >> 20) % 3) as i32;
    for i in 0..satellites {
        let angle = (i as f64 / satellites as f64) * std::f64::consts::TAU
            + ((h >> (i * 3)) & 31) as f64 * 0.035;
        let distance = 43.0 + ((h >> (i * 5 + 7)) & 23) as f64;
        let sx = wx + (angle.cos() * distance).round() as i64;
        let sz = wz + (angle.sin() * distance).round() as i64;
        let vertical = (((h >> (i * 4 + 11)) & 63) as i32) - 31;
        let sy = (center_y + vertical).clamp(225, CEIL_Y - 66);
        let sr = 10 + ((h >> (i * 6 + 3)) & 8) as i32;
        build_floating_island(v, sx, sz, sy, sr, sr + 2, 16, base_x, base_z, h ^ i as u64);
        build_sky_bridge(v, wx, wz, center_y + 12, sx, sz, sy + 12, base_x, base_z);
    }
}

fn build_sky_city(v: &mut [u8], wx: i64, wz: i64, base_x: i64, base_z: i64, world_seed: u64, site_seed: u64) {
    let h = hash2(site_seed ^ tag(b"sky-city-layout"), wx, wz);
    let center_y = sky_landmark_altitude(world_seed, wx, wz, h, true);
    let rx = 39 + (h % 12) as i32;
    let rz = 35 + ((h >> 5) % 12) as i32;
    build_floating_island(v, wx, wz, center_y, rx, rz, 43, base_x, base_z, h);

    let city_floor = center_y + 12;

    // The central keep is intentionally tall and narrow, with a beacon crown
    // that makes the city readable from far below.
    let keep_height = 51 + ((h >> 16) % 17) as i32;
    build_tower(v, wx, wz, city_floor, base_x, base_z, h, 6, keep_height, h >> 3);
    for dy in keep_height + 5..=(keep_height + 15).min(CEIL_Y - city_floor - 2) {
        put_world(v, wx, city_floor + dy, wz, base_x, base_z, CRYSTAL);
    }

    // Dense but deliberately separated building districts around the plaza.
    let districts = 10 + ((h >> 20) % 5) as i32;
    for i in 0..districts {
        let angle = i as f64 * std::f64::consts::TAU / districts as f64
            + ((h >> 4) & 255) as f64 * 0.006;
        let distance = 19.0 + ((h >> ((i * 3 + 7) & 31)) & 15) as f64;
        let hx = wx + (angle.cos() * distance).round() as i64;
        let hz = wz + (angle.sin() * distance).round() as i64;
        let style = hash2(h ^ tag(b"sky-city-districts"), hx, hz);
        let half_w = 4 + (style & 3) as i32;
        let half_d = 4 + ((style >> 3) & 3) as i32;
        let floors = 2 + ((style >> 8) % 3) as i32;
        build_house(v, hx, hz, city_floor, base_x, base_z, style, half_w, half_d, floors, style >> 12);
        if i % 3 == 0 {
            let tower_h = 22 + ((style >> 14) % 19) as i32;
            build_tower(v, hx, hz, city_floor, base_x, base_z, style, 2, tower_h, style >> 5);
        }
    }

    // A broad, stepped plaza gives the centre a strong silhouette and connects
    // the radial districts to the keep.
    for ring in 7_i32..=13_i32 {
        let y = city_floor + if ring > 10 { 1 } else { 0 };
        for dz in -ring..=ring {
            for dx in -ring..=ring {
                if dx.abs() != ring && dz.abs() != ring { continue; }
                let wx2 = wx + dx as i64;
                let wz2 = wz + dz as i64;
                put_world(v, wx2, y, wz2, base_x, base_z, if ring % 2 == 0 { WOOD } else { STONE });
            }
        }
    }

    // Five to seven districts float around the central city. Each platform has
    // its own height, shape, tower/house and bridge connection.
    let satellites = 7 + ((h >> 25) % 4) as i32;
    for i in 0..satellites {
        let angle = i as f64 * std::f64::consts::TAU / satellites as f64
            + (h & 255) as f64 * 0.006;
        let distance = 61.0 + ((h >> ((i * 5 + 4) & 31)) & 31) as f64;
        let sx = wx + (angle.cos() * distance).round() as i64;
        let sz = wz + (angle.sin() * distance).round() as i64;
        let vertical = (((h >> ((i * 4 + 8) & 31)) & 95) as i32) - 47;
        let sy = (center_y + vertical).clamp(225, CEIL_Y - 68);
        let r = 13 + ((h >> ((i * 6 + 2) & 31)) & 7) as i32;
        let rz = r + 3 + ((h >> ((i * 3 + 14) & 31)) & 3) as i32;
        build_floating_island(v, sx, sz, sy, r, rz, 20, base_x, base_z, h ^ (i as u64 * 31));
        build_sky_bridge(v, wx, wz, city_floor, sx, sz, sy + 12, base_x, base_z);

        if i % 2 == 0 {
            let tower_h = 24 + ((h >> ((i * 3 + 11) & 31)) & 23) as i32;
            build_tower(v, sx, sz, sy + 12, base_x, base_z, h ^ i as u64, 3, tower_h, h >> 11);
        } else {
            let style = hash2(h ^ tag(b"sky-satellite-houses"), sx, sz);
            build_house(v, sx, sz, sy + 12, base_x, base_z, style, 4, 4, 2 + (style & 1) as i32, style >> 7);
        }
    }
}
fn build_standing_stones(
    v: &mut [u8], wx: i64, wz: i64, ground: i32,
    base_x: i64, base_z: i64, seed: u64,
) {
    let h = hash2(seed ^ tag(b"standing-stones"), wx, wz);
    let count = 6 + (h % 4) as i32;
    let rotation = (h as f64 / u64::MAX as f64) * std::f64::consts::TAU;
    let ring = 5.0 + ((h >> 12) & 7) as f64 * 0.42;

    for i in 0..count {
        let jitter = (hash2(h, wx + i as i64, wz - i as i64) & 255) as f64 / 255.0;
        let angle = rotation + i as f64 * std::f64::consts::TAU / count as f64;
        let radius = ring + (jitter - 0.5) * 1.6;
        let sx = wx + (angle.cos() * radius).round() as i64;
        let sz = wz + (angle.sin() * radius).round() as i64;
        let pillar = 3 + ((hash2(h ^ i as u64, sx, sz) >> 9) % 7) as i32;
        let material = if i % 3 == 0 { ANDESITE } else { MOSSY_STONE };
        for dy in 1..=pillar {
            put_world(v, sx, ground + dy, sz, base_x, base_z, material);
        }
        if i % 2 == 0 {
            put_world(v, sx, ground + pillar + 1, sz, base_x, base_z, CRYSTAL);
        }
    }

    for i in 0..8_i32 {
        let angle = i as f64 * std::f64::consts::TAU / 8.0;
        let x = wx + (angle.cos() * 2.5).round() as i64;
        let z = wz + (angle.sin() * 2.5).round() as i64;
        put_world(v, x, ground + 1, z, base_x, base_z, PRISMARINE);
    }
    put_world(v, wx, ground + 2, wz, base_x, base_z, CRYSTAL);
}

// Site evaluation samples local relief, moisture, temperature and drainage.
// Civilization is placed where the land supports it instead of using height alone.
fn structure_site_context(seed: u64, x: i64, z: i64) -> (i32, f64, f64, f64, bool) {
    let center = surface_height(seed, x, z);
    let mut max_delta = 0.0_f64;
    let mut total = 0.0_f64;
    for (dx, dz) in [(-32_i64, 0_i64), (32, 0), (0, -32), (0, 32), (-22, -22), (22, -22), (-22, 22), (22, 22)] {
        let h = surface_height(seed, x + dx, z + dz);
        let delta = (h - center).abs() as f64;
        max_delta = max_delta.max(delta);
        total += h as f64;
    }
    let slope = (max_delta / 32.0).clamp(0.0, 4.0);
    let wet = fbm2(x as f64, z as f64, 0.00031, 4, seed ^ tag(b"site-moisture"));
    let temp = fbm2(x as f64 - 1_700.0, z as f64 + 2_300.0, 0.00024, 4, seed ^ tag(b"site-temperature"));
    let drainage = river_edge_distance(x as f64, z as f64, seed ^ tag(b"site-drainage"), 920.0) < 70.0;
    let mean = total / 8.0;
    let shelf = (mean - center as f64).abs() < 12.0;
    (center, slope, wet, temp, drainage || shelf)
}

fn place_landmarks(v: &mut [u8], seed: u64, base_x: i64, base_z: i64) {
    // MAJOR: rare but large, seed-owned landmarks. A site is reconstructed by
    // every chunk it touches, so no building depends on streaming order.
    const MAJOR_CELL: i64 = 420;
    const MAJOR_REACH: i64 = 176;
    let min_x = (base_x - MAJOR_REACH - PAD as i64).div_euclid(MAJOR_CELL);
    let max_x = (base_x + CHUNK_SIZE as i64 + MAJOR_REACH + PAD as i64).div_euclid(MAJOR_CELL);
    let min_z = (base_z - MAJOR_REACH - PAD as i64).div_euclid(MAJOR_CELL);
    let max_z = (base_z + CHUNK_SIZE as i64 + MAJOR_REACH + PAD as i64).div_euclid(MAJOR_CELL);

    for cz in min_z..=max_z {
        for cx in min_x..=max_x {
            let h = hash2(seed ^ tag(b"major-landmark-regions"), cx, cz);
            if h % 100 >= 68 { continue; }
            let wx = cx * MAJOR_CELL + ((h >> 8) % MAJOR_CELL as u64) as i64;
            let wz = cz * MAJOR_CELL + ((h >> 19) % MAJOR_CELL as u64) as i64;
            if (wx as f64).hypot(wz as f64) < 160.0 { continue; }
            if wx + MAJOR_REACH < base_x - PAD as i64
                || wx - MAJOR_REACH > base_x + CHUNK_SIZE as i64 + PAD as i64
                || wz + MAJOR_REACH < base_z - PAD as i64
                || wz - MAJOR_REACH > base_z + CHUNK_SIZE as i64 + PAD as i64 { continue; }

            let (ground, slope, wet, temp, drainage) = structure_site_context(seed, wx, wz);
            let kind = (h >> 27) % 100;
            if ground <= SEA_LEVEL - 10 {
                if kind % 3 == 0 { grow_sunken_temple(v, wx, wz, ground, base_x, base_z, h); }
                continue;
            }

            if kind < 11 {
                let layout = hash2(h ^ tag(b"sky-city-layout"), wx, wz);
                let altitude = sky_landmark_altitude(seed, wx, wz, layout, true);
                if sky_site_has_clearance(seed, wx, wz, altitude, 116, 58) {
                    build_sky_city(v, wx, wz, base_x, base_z, seed, h);
                }
            } else if kind < 23 {
                let layout = hash2(h ^ tag(b"floating-archipelago-layout"), wx, wz);
                let altitude = sky_landmark_altitude(seed, wx, wz, layout, false);
                if sky_site_has_clearance(seed, wx, wz, altitude, 92, 48) {
                    build_floating_archipelago(v, wx, wz, base_x, base_z, seed, h);
                }
            } else if kind < 38 {
                if ground > SEA_LEVEL + 4 && slope < 0.34 && wet > -0.48 {
                    build_manor(v, wx, wz, ground, base_x, base_z, h);
                }
            } else if kind < 62 {
                if ground > SEA_LEVEL + 4 && slope < 0.22 && (drainage || wet > -0.18) && temp > -0.68 {
                    build_village(v, wx, wz, ground, base_x, base_z, h);
                }
            } else if kind < 78 {
                if ground > SEA_LEVEL + 18 && slope < 0.46 {
                    build_castle(v, wx, wz, ground, base_x, base_z, h);
                }
            } else if kind < 89 {
                if ground > SEA_LEVEL + 3 && slope < 0.58 {
                    build_tower(v, wx, wz, ground, base_x, base_z, h, 4, 25 + (h % 20) as i32, h);
                }
            } else if kind < 93 {
                build_ruin(v, wx, wz, ground, base_x, base_z, h, 7 + (h % 5) as i32);
            } else if kind < 98 {
                if ground > SEA_LEVEL + 2 {
                    build_lighthouse(v, wx, wz, ground, base_x, base_z, h);
                } else {
                    grow_sunken_temple(v, wx, wz, ground, base_x, base_z, h);
                }
            } else if ground > SEA_LEVEL + 5 {
                grow_giant_tree(v, wx, wz, ground, base_x, base_z, h);
            }
        }
    }

    // SKY: an independent, denser seed field makes floating archipelagos and
    // inhabited sky islands a regular discovery, not a once-in-a-million event.
    const SKY_CELL: i64 = 280;
    const SKY_REACH: i64 = 176;
    let min_x = (base_x - SKY_REACH - PAD as i64).div_euclid(SKY_CELL);
    let max_x = (base_x + CHUNK_SIZE as i64 + SKY_REACH + PAD as i64).div_euclid(SKY_CELL);
    let min_z = (base_z - SKY_REACH - PAD as i64).div_euclid(SKY_CELL);
    let max_z = (base_z + CHUNK_SIZE as i64 + SKY_REACH + PAD as i64).div_euclid(SKY_CELL);
    for cz in min_z..=max_z {
        for cx in min_x..=max_x {
            let h = hash2(seed ^ tag(b"sky-landmark-regions"), cx, cz);
            // Floating landmarks use their own field, independent of land
            // biome and settlement rolls. A 38% cell chance gives explorers
            // regular sky discoveries without filling every horizon.
            if h % 100 >= 38 { continue; }
            let wx = cx * SKY_CELL + ((h >> 8) % SKY_CELL as u64) as i64;
            let wz = cz * SKY_CELL + ((h >> 19) % SKY_CELL as u64) as i64;
            if (wx as f64).hypot(wz as f64) < 170.0 { continue; }
            if wx + SKY_REACH < base_x - PAD as i64
                || wx - SKY_REACH > base_x + CHUNK_SIZE as i64 + PAD as i64
                || wz + SKY_REACH < base_z - PAD as i64
                || wz - SKY_REACH > base_z + CHUNK_SIZE as i64 + PAD as i64 { continue; }

            if (h >> 27) % 100 < 42 {
                let layout = hash2(h ^ tag(b"sky-city-layout"), wx, wz);
                let altitude = sky_landmark_altitude(seed, wx, wz, layout, true);
                if sky_site_has_clearance(seed, wx, wz, altitude, 116, 58) {
                    build_sky_city(v, wx, wz, base_x, base_z, seed, h);
                }
            } else {
                let layout = hash2(h ^ tag(b"floating-archipelago-layout"), wx, wz);
                let altitude = sky_landmark_altitude(seed, wx, wz, layout, false);
                if sky_site_has_clearance(seed, wx, wz, altitude, 92, 48) {
                    build_floating_archipelago(v, wx, wz, base_x, base_z, seed, h);
                }
            }
        }
    }

    // SETTLEMENTS: villages, manors, castles and towers get their own field,
    // so the major-landmark spacing no longer controls how often civilization appears.
    const TOWN_CELL: i64 = 220;
    const TOWN_REACH: i64 = 112;
    let min_x = (base_x - TOWN_REACH - PAD as i64).div_euclid(TOWN_CELL);
    let max_x = (base_x + CHUNK_SIZE as i64 + TOWN_REACH + PAD as i64).div_euclid(TOWN_CELL);
    let min_z = (base_z - TOWN_REACH - PAD as i64).div_euclid(TOWN_CELL);
    let max_z = (base_z + CHUNK_SIZE as i64 + TOWN_REACH + PAD as i64).div_euclid(TOWN_CELL);
    for cz in min_z..=max_z {
        for cx in min_x..=max_x {
            let h = hash2(seed ^ tag(b"settlement-regions"), cx, cz);
            if h % 100 >= 22 { continue; }
            let wx = cx * TOWN_CELL + ((h >> 8) % TOWN_CELL as u64) as i64;
            let wz = cz * TOWN_CELL + ((h >> 19) % TOWN_CELL as u64) as i64;
            if (wx as f64).hypot(wz as f64) < 175.0 { continue; }
            if wx + TOWN_REACH < base_x - PAD as i64
                || wx - TOWN_REACH > base_x + CHUNK_SIZE as i64 + PAD as i64
                || wz + TOWN_REACH < base_z - PAD as i64
                || wz - TOWN_REACH > base_z + CHUNK_SIZE as i64 + PAD as i64 { continue; }

            let (ground, slope, wet, temp, drainage) = structure_site_context(seed, wx, wz);
            let kind = (h >> 24) % 100;
            if ground <= SEA_LEVEL - 10 {
                if kind < 30 { grow_sunken_temple(v, wx, wz, ground, base_x, base_z, h); }
                continue;
            }
            if ground <= SEA_LEVEL + 4 { continue; }
            if kind < 34 {
                if slope < 0.22 && (drainage || wet > -0.18) && temp > -0.68 {
                    build_village(v, wx, wz, ground, base_x, base_z, h);
                }
            } else if kind < 61 {
                if slope < 0.34 && wet > -0.48 {
                    build_manor(v, wx, wz, ground, base_x, base_z, h);
                }
            } else if kind < 70 {
                if slope < 0.46 && ground > SEA_LEVEL + 18 {
                    build_castle(v, wx, wz, ground, base_x, base_z, h);
                }
            } else if kind < 85 {
                if slope < 0.58 {
                    build_tower(v, wx, wz, ground, base_x, base_z, h, 3, 18 + (h % 17) as i32, h);
                }
            } else {
                build_ruin(v, wx, wz, ground, base_x, base_z, h, 8 + (h % 5) as i32);
            }
        }
    }

    // SMALL DISCOVERIES: dozens of little shrines, ruins, wayhouses and
    // watchtowers per explored region, each with its own deterministic seed.
    const MINOR_CELL: i64 = 56;
    const MINOR_REACH: i64 = 20;
    let min_x = (base_x - MINOR_REACH - PAD as i64).div_euclid(MINOR_CELL);
    let max_x = (base_x + CHUNK_SIZE as i64 + MINOR_REACH + PAD as i64).div_euclid(MINOR_CELL);
    let min_z = (base_z - MINOR_REACH - PAD as i64).div_euclid(MINOR_CELL);
    let max_z = (base_z + CHUNK_SIZE as i64 + MINOR_REACH + PAD as i64).div_euclid(MINOR_CELL);
    for cz in min_z..=max_z {
        for cx in min_x..=max_x {
            let h = hash2(seed ^ tag(b"minor-landmark-regions"), cx, cz);
            if h % 100 >= 24 { continue; }
            let wx = cx * MINOR_CELL + ((h >> 8) % MINOR_CELL as u64) as i64;
            let wz = cz * MINOR_CELL + ((h >> 18) % MINOR_CELL as u64) as i64;
            if wx + MINOR_REACH < base_x - PAD as i64
                || wx - MINOR_REACH > base_x + CHUNK_SIZE as i64 + PAD as i64
                || wz + MINOR_REACH < base_z - PAD as i64
                || wz - MINOR_REACH > base_z + CHUNK_SIZE as i64 + PAD as i64 { continue; }
            if (wx as f64).hypot(wz as f64) < 145.0 { continue; }
            let ground = surface_height(seed, wx, wz);
            if ground <= SEA_LEVEL - 8 {
                grow_sunken_temple(v, wx, wz, ground, base_x, base_z, h);
                continue;
            }

            match (h >> 24) % 6 {
                0 => build_ruin(v, wx, wz, ground, base_x, base_z, h, 4 + (h % 3) as i32),
                1 => build_tower(v, wx, wz, ground, base_x, base_z, h, 2, 10 + (h % 12) as i32, h),
                2 => grow_ziggurat(v, wx, wz, ground, base_x, base_z, h),
                3 => build_standing_stones(v, wx, wz, ground, base_x, base_z, h),
                4 => build_house(v, wx, wz, ground, base_x, base_z, h, 3, 3, 1, h >> 7),
                _ => {
                    let radius = 2 + (h & 1) as i32;
                    build_tower(v, wx, wz, ground, base_x, base_z, h, radius, 8 + (h % 10) as i32, h >> 5);
                    put_world(v, wx, ground + 12 + (h % 6) as i32, wz, base_x, base_z, CRYSTAL);
                }
            }
        }
    }
}

fn grow_tree(v: &mut [u8], x: i32, z: i32, ground: i32, kind: u32, h: u64) {
    if !in_xz(x, z) || !plantable_soil(get_wy(v, x, ground, z)) {
        return;
    }

    let (height, radius) = match kind {
        0 => (11 + (h % 10) as i32, 3),       // tall conifer
        1 => (9 + (h % 8) as i32, 4),         // broadleaf
        2 => (18 + (h % 13) as i32, 5),       // jungle emergent
        3 => (8 + (h % 7) as i32, 2),         // dry / twisted tree
        4 => (6 + (h % 4) as i32, 1),         // swamp tree with a small crown
        _ => (17 + (h % 10) as i32, 6),       // giant woodland tree
    };
    let top = ground + height;
    if top + radius + 5 >= WORLD_MAX_Y { return; }

    // Reject obstructed trunk columns before placing any leaves. This prevents
    // a crown being stamped into a cave roof, house roof, or another tree.
    if get_wy(v, x, ground + 1, z) != AIR { return; }
    for y in ground + 1..=top {
        if get_wy(v, x, y, z) != AIR { return; }
    }

    for y in ground + 1..=top {
        put(v, x, y, z, WOOD);
        if kind == 2 && y > ground + height / 3 && y % 4 == 0 {
            let side = if (h >> (y as u32 & 15)) & 1 == 0 { 1 } else { -1 };
            place_if_air(v, x + side, y - 1, z, WOOD);
            place_if_air(v, x, y - 1, z + side, WOOD);
        }
    }

    if kind == 0 {
        // Conical crown remains directly attached to the trunk.
        for layer in 0..height.min(12) {
            let y = top - layer / 2;
            let r = (radius - layer / 3).max(1);
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dz * dz <= r * r + 1 {
                        place_if_air(v, x + dx, y, z + dz, LEAVES);
                    }
                }
            }
        }
    } else {
        let crown_layers = if kind == 2 || kind == 5 { 8 } else { 5 };
        for layer in 0..crown_layers {
            let y = top - 2 + layer;
            let r = (radius as f64 * (1.0 - (layer as f64 / crown_layers as f64) * 0.60)).round() as i32;
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dz * dz <= r * r + 2
                        && hash2(h, (x + dx) as i64, (z + dz + layer) as i64) % 17 != 0
                    {
                        place_if_air(v, x + dx, y, z + dz, LEAVES);
                    }
                }
            }
        }
    }
}

fn grow_map_tree(v: &mut [u8], x: i32, z: i32, ground: i32, h: u64) {
    if !in_xz(x, z) || !plantable_soil(get_wy(v, x, ground, z))
        || get_wy(v, x, ground + 1, z) != AIR
    {
        return;
    }
    let height = 2 + ((h >> 8) % 2) as i32;
    for dy in 1..=height {
        put(v, x, ground + dy, z, WOOD);
    }
    let crown_y = ground + height;
    let radius = 1 + ((h >> 16) & 1) as i32;
    for dz in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dz * dz <= radius * radius + 1 {
                place_if_air(v, x + dx, crown_y, z + dz, LEAVES);
            }
        }
    }
    place_if_air(v, x, crown_y + 1, z, LEAVES);
}

fn grow_bush(v: &mut [u8], x: i32, z: i32, ground: i32, h: u64) {
    if !in_xz(x, z) || !plantable_soil(get_wy(v, x, ground, z))
        || get_wy(v, x, ground + 1, z) != AIR
    {
        return;
    }

    // Shrubs are small woody plants, not detached leaf cubes. Validate the
    // complete stem before placing any foliage so a blocked stem cannot leave
    // an unsupported crown behind.
    let stem = 1 + ((h >> 4) & 1) as i32;
    for dy in 1..=stem {
        if get_wy(v, x, ground + dy, z) != AIR { return; }
    }
    for dy in 1..=stem {
        put(v, x, ground + dy, z, WOOD);
    }
    let crown_y = ground + stem + 1;
    let r = 1 + (h % 2) as i32;
    for dz in -r..=r {
        for dx in -r..=r {
            if dx * dx + dz * dz > r * r { continue; }
            place_if_air(v, x + dx, crown_y, z + dz, LEAVES);
        }
    }
    place_if_air(v, x, crown_y + 1, z, LEAVES);
}
// ============================================================
// BMAP COUNTRY COLUMN ADAPTER
// ============================================================
#[inline]
fn bmap_biome(sample: &BmapSample) -> Biome {
    if sample.flags & 0x08 != 0 || sample.snow_persistence > 205 {
        return Biome::Glacier;
    }
    if sample.snow_persistence > 112 {
        return Biome::SnowPlains;
    }
    match sample.biome {
        1 | 2 | 11 => Biome::Plains,
        3 => Biome::Jungle,
        4 => Biome::Forest,
        5 | 13 => Biome::Taiga,
        6 | 7 => Biome::Alpine,
        8 => Biome::Glacier,
        9 => Biome::Swamp,
        10 => Biome::Plains,
        12 => if sample.moisture < 90 { Biome::Badlands } else { Biome::Desert },
        _ => Biome::Plains,
    }
}

#[inline]
fn bmap_column(seed: u64, x: i64, z: i64, map: &BmapWorld) -> ColumnData {
    let ocean = || {
        let floor = bmap::ocean_floor(x, z);
        let wave = noise2(x as f64, z as f64, 0.035, seed ^ tag(b"bmap-seafloor-detail")) * 0.35;
        let surface = (floor as f64 + wave).round() as i32;
        ColumnData {
            base_height: surface as f64,
            surface,
            water_level: SEA_LEVEL,
            lava_level: i32::MIN,
            biome: if surface < SEA_LEVEL - 7 { Biome::DeepOcean } else { Biome::Ocean },
            temp: 0.0,
            moisture: 0.35,
            erosion: 0.0,
            cont: -0.85,
            weird: 0.0,
            warp: 0.0,
            slope: 0.0,
            is_river: false,
            is_canyon: false,
            is_lake: false,
            is_road: false,
            road_class: 0,
        }
    };

    let Some(sample) = map.sample(x as f64, z as f64) else {
        return ocean();
    };

    // BMAP elevations are measured in metres; the fixed game height range is
    // represented at 14 metres per voxel. Horizontal coordinates use the same
    // scale in BmapWorld, preserving terrain aspect instead of flattening the
    // Himalaya into a low ridge.
    let macro_relief = fbm2(
        x as f64 + 1_731.0,
        z as f64 - 2_417.0,
        0.0024,
        3,
        seed ^ tag(b"bmap-subcell-relief"),
    );
    let fine_relief = noise2(
        x as f64 - 419.0,
        z as f64 + 883.0,
        0.041,
        seed ^ tag(b"bmap-rock-grain"),
    );
    let slope_context = (sample.slope_deg as f64 / 45.0).clamp(0.0, 1.0);
    let h = (sample.elevation_m / METERS_PER_BLOCK
        + macro_relief * (0.35 + slope_context * 0.85)
        + fine_relief * 0.18)
        .clamp((WORLD_MIN_Y + 8) as f64, (WORLD_MAX_Y - 10) as f64);
    let natural_ground = h.round() as i32;
    // BMAP flag 0x40 marks an embedded lake / wetland seed. Keep its
    // water surface at the encoded elevation and place a one-block bed below it.
    // It is separate from D8 channel cells, so lakes do not become fake rivers.
    let mapped_water = sample.flags & 0x40 != 0;
    let road_hit = if mapped_water { None } else { map.road_near(x as f64, z as f64) };
    // The BMAP soil byte is reused for lake depth on waterbody records. Convert
    // it to voxel depth so large lakes have a real submerged basin, not a
    // one-block puddle; ordinary land still uses the normal soil/warp field.
    let lake_depth_blocks = if mapped_water {
        ((sample.soil as f64 / METERS_PER_BLOCK).round() as i32).max(1)
    } else { 0 };
    let mut surface = if mapped_water { natural_ground - lake_depth_blocks } else { natural_ground };
    let mut water_level = if mapped_water { natural_ground } else { i32::MIN };
    let mut is_river = false;

    // Each channel pixel is represented by its D8 segment, not by a 500 m
    // square of water. The smooth bank profile creates a narrow bed and the
    // actual water fill is restricted to the channel's inner half-width.
    if sample.stream_distance_m <= 600 || sample.flags & 0x02 != 0 {
        if let Some(river) = map.river_near(x as f64, z as f64) {
            let width_blocks = river.half_width_m / METERS_PER_BLOCK;
            let distance_blocks = river.distance_m / METERS_PER_BLOCK;
            let shoulder = width_blocks + 1.0;
            if distance_blocks <= shoulder + 0.8 {
                let t = 1.0 - smoothstep(shoulder, shoulder + 0.8, distance_blocks);
                let depth = (1.5 + river.stream_order as f64 * 0.24
                    + if river.major { 1.0 } else { 0.0 })
                    .clamp(1.5, 5.0);
                surface = (natural_ground as f64 - depth * t).round() as i32;
                if distance_blocks <= width_blocks.max(0.65) {
                    water_level = natural_ground - 1;
                    is_river = true;
                }
            }
        }
    }

    let temp_c = sample.temperature_x10 as f64 * 0.1;
    let temp = (temp_c / 30.0).clamp(-1.0, 1.0);
    let moisture = sample.moisture as f64 / 127.5 - 1.0;
    let erosion = sample.erosion as f64 / 127.5 - 1.0;
    let cont = ((sample.elevation_m / 4_500.0) - 0.35).clamp(-1.0, 1.0);
    let weird = sample.tpi as f64 / 127.0;
    let biome = if is_river { Biome::Plains } else { bmap_biome(&sample) };
    let is_lake = mapped_water || (sample.flags & 0x10 != 0 && biome == Biome::Swamp);

    ColumnData {
        base_height: h,
        surface,
        water_level,
        lava_level: i32::MIN,
        biome,
        temp,
        moisture,
        erosion,
        cont,
        weird,
        warp: (sample.geology as f64 * 0.173
            + if mapped_water { 0.0 } else { sample.soil as f64 * 0.071 }).sin() * 2.0
            + sample.roughness as f64 / 255.0,
        slope: slope_context,
        is_river,
        is_canyon: sample.landform == 9,
        is_lake,
        is_road: road_hit.is_some(),
        road_class: road_hit.map_or(0, |hit| hit.class),
    }
}

/// A restrained regional-scale 3D surface field. Unlike the default world SDF,
/// this adds only a fraction of a voxel of weathering so it enriches the BMAP
/// terrain without moving ridgelines or drowning the source elevation model.
#[inline]
fn bmap_surface_density(seed: u64, x: i64, y: i32, z: i64, c: &ColumnData) -> f64 {
    let depth = (c.surface - y) as f64;
    if depth.abs() >= 3.0 { return depth; }
    let xf = x as f64;
    let yf = y as f64;
    let zf = z as f64;
    let warp = noise3(xf, yf, zf, 0.012, seed ^ tag(b"bmap-rock-warp")) * 0.9;
    let px = xf + warp;
    let py = yf - warp * 0.35;
    let pz = zf - warp;
    let weathering = noise3(px, py, pz, 0.038, seed ^ tag(b"bmap-weathering"));
    let grain = noise3(px + 191.0, py - 73.0, pz + 419.0, 0.091, seed ^ tag(b"bmap-grain"));
    let ruggedness = (0.25 + c.slope * 0.75 + c.erosion.abs() * 0.18
        + c.warp.abs() * 0.035).clamp(0.22, 1.25);
    depth + (weathering * 0.82 + grain * 0.24) * ruggedness
}

/// Surface query shared with saved-position validation.
pub(super) fn surface_height_bmap(seed: u64, x: i64, z: i64, map: &BmapWorld) -> i32 {
    bmap_column(seed, x, z, map).surface
}

// The existing generator remains the default path; BMAP is an optional source.
pub(super) fn generate_chunk(seed: u64, coord: ChunkCoord) -> GeneratedChunk {
    generate_chunk_with_bmap(seed, coord, None)
}

pub(super) fn generate_chunk_bmap(
    seed: u64,
    coord: ChunkCoord,
    map: &BmapWorld,
) -> GeneratedChunk {
    generate_chunk_with_bmap(seed, coord, Some(map))
}

fn generate_chunk_with_bmap(
    seed: u64,
    coord: ChunkCoord,
    bmap: Option<&BmapWorld>,
) -> GeneratedChunk {
    let mut padded = vec![AIR; PADDED_VOLUME];
    let base_x = coord.x as i64 * CHUNK_SIZE as i64;
    let base_z = coord.z as i64 * CHUNK_SIZE as i64;
    let mut cols = vec![ColumnData::default(); PADDED_AREA];

    // PASS 1: Climate & Heightmap
    for pz in 0..PADDED_SIDE {
        for px in 0..PADDED_SIDE {
            let gx = base_x + px as i64 - PAD as i64;
            let gz = base_z + pz as i64 - PAD as i64;
            if let Some(map) = bmap {
                cols[pz * PADDED_SIDE + px] = bmap_column(seed, gx, gz, map);
                continue;
            }
            let xf = gx as f64;
            let zf = gz as f64;

            let cont = continentalness(seed, xf, zf);
            let erode = fbm2(xf + 1_200.0, zf - 800.0, 0.00034, 5, seed ^ tag(b"erosion-provinces"));
            let climate_x = xf * 0.819 - zf * 0.574;
            let climate_z = xf * 0.574 + zf * 0.819;
            let wet_broad = fbm2(climate_x, climate_z, 0.00024, 4, seed ^ tag(b"moisture-belts"));
            let wet_local = fbm2(xf + 700.0, zf - 900.0, 0.00165, 3, seed ^ tag(b"rain-shadow"));
            let wet = wet_broad * 0.68 + wet_local * 0.32;
            let latitude = (climate_z * 0.000082).sin() * 0.34;
            let t0 = latitude + fbm2(climate_x, climate_z, 0.00022, 5, seed ^ tag(b"temperature-belts")) * 0.66;
            let weird = fbm2(xf - 400.0, zf + 1_100.0, 0.00078, 5, seed ^ tag(b"weirdness"));

            let terrain = calculate_height(seed, gx, gz, cont, erode, weird);
            let (lake_height, lake_level, is_lake) = apply_lake_basins(terrain, xf, zf, seed, cont);
            let (river_height, is_river, is_canyon, river_level) =
                apply_rivers_and_canyons(lake_height, xf, zf, seed, cont);
            let (h, lava, volcanic) = apply_volcano(seed, gx, gz, river_height);

            let base_surface = h.round().clamp(FLOOR_Y as f64 + 2.0, CEIL_Y as f64) as i32;
            let surface = sculpted_surface_height(seed, gx, gz, base_surface)
                .clamp(FLOOR_Y + 2, CEIL_Y);
            let mut water_level = i32::MIN;
            let lava_level = lava.unwrap_or(i32::MIN);

            if is_river { water_level = river_level; }
            else if let Some(level) = lake_level { water_level = level; }
            if surface < SEA_LEVEL && water_level == i32::MIN { water_level = SEA_LEVEL; }
            if volcanic { water_level = i32::MIN; }

            let temp = t0 - (surface - 35).max(0) as f64 * 0.0046;
            let snowline = 190.0 + temp * 118.0;
            let spawn = (xf * xf + zf * zf).sqrt() < SPAWN_RADIUS * 0.8;

            let fungal_noise = if wet > 0.10 && temp > -0.30 && temp < 0.25 {
                fbm2(xf, zf, 0.00092, 2, seed ^ tag(b"fungal-regions"))
            } else { -1.0 };
            let badlands_noise = if temp > 0.20 && wet < 0.02 {
                fbm2(xf, zf, 0.0011, 3, seed ^ tag(b"badlands"))
            } else { -1.0 };
            let biome = if spawn { Biome::Plains }
                else if volcanic { Biome::Volcanic }
                else if surface < SEA_LEVEL - 30 { Biome::DeepOcean }
                else if surface < SEA_LEVEL - 2 { Biome::Ocean }
                else if surface <= SEA_LEVEL + 2 { if wet > 0.30 && temp > 0.0 { Biome::Swamp } else { Biome::Beach } }
                else if temp < -0.45 { if wet > 0.05 { Biome::Glacier } else { Biome::SnowPlains } }
                else if surface as f64 > snowline { Biome::Alpine }
                else if fungal_noise > 0.38 { Biome::Mycelial }
                else if temp > 0.28 && wet < -0.10 && badlands_noise > 0.15 { Biome::Badlands }
                else if temp > 0.33 && wet < -0.23 { Biome::Desert }
                else if temp > 0.28 && wet > 0.38 { Biome::Jungle }
                else if temp < -0.18 { Biome::Taiga }
                else if wet > 0.32 && surface < SEA_LEVEL + 9 { Biome::Swamp }
                else if wet > 0.12 { Biome::Forest }
                else { Biome::Plains };

            cols[pz * PADDED_SIDE + px] = ColumnData {
                base_height: h, surface, water_level, lava_level, biome,
                temp, moisture: wet, erosion: erode, cont, weird,
                warp: fbm2(xf, zf, 0.006, 3, seed ^ tag(b"strata-warp")) * 9.0,
                slope: 0.0, is_river, is_canyon, is_lake,
                is_road: false, road_class: 0,
            };
        }
    }

    // PASS 2: Slope Calculation
    for pz in 0..PADDED_SIDE {
        for px in 0..PADDED_SIDE {
            let i = pz * PADDED_SIDE + px;
            let h = cols[i].surface as f64;
            let l = if px > 0 { cols[i - 1].surface as f64 } else { h };
            let r = if px + 1 < PADDED_SIDE { cols[i + 1].surface as f64 } else { h };
            let u = if pz > 0 { cols[i - PADDED_SIDE].surface as f64 } else { h };
            let d = if pz + 1 < PADDED_SIDE { cols[i + PADDED_SIDE].surface as f64 } else { h };
            cols[i].slope = if bmap.is_some() {
                let gx = (r - l) * 0.5;
                let gz = (d - u) * 0.5;
                (gx.hypot(gz).atan().to_degrees() / 90.0).clamp(0.0, 1.0)
            } else {
                ((r - l).abs().max((d - u).abs()) * 0.125).clamp(0.0, 1.0)
            };
        }
    }

    // PASS 3: Voxel Filling & Strata
    for pz in 0..PADDED_SIDE {
        for px in 0..PADDED_SIDE {
            let c = cols[pz * PADDED_SIDE + px];
            let gx = base_x + px as i64 - PAD as i64;
            let gz = base_z + pz as i64 - PAD as i64;
            let xi = px as i32;
            let zi = pz as i32;
            let micro = noise2(gx as f64, gz as f64, 0.15, seed ^ tag(b"surface-mix"));

            // Include a small band above the reference column so the implicit
            // 3D surface can create natural ledges and shallow overhangs.
            let top_y = if bmap.is_some() {
                (c.surface + 3).min(WORLD_MAX_Y - 1)
            } else {
                (c.surface + 15).min(WORLD_MAX_Y - 1)
            };
            for yi in 0..=y_to_index(top_y) {
                let wy = index_to_y(yi);
                let depth = c.surface - wy;
                // BMAP columns are explicit heightfields: never extend solid
                // terrain above their sampled surface. The default generator
                // still uses its volumetric SDF to form ledges and overhangs.
                if let Some(_) = bmap {
                    if bmap_surface_density(seed, gx, wy, gz, &c) <= 0.0 {
                        continue;
                    }
                } else if depth < 92 {
                    let density = terrain_volume_density(seed, gx, wy, gz, &c);
                    if density <= 0.0 {
                        continue;
                    }
                }
                let id = if wy == c.surface || (bmap.is_some() && depth < 0) {
                    surface_block(&c, wy, micro)
                } else if depth < 92 {
                    geological_shell_block(seed, gx, wy, gz, &c, depth)
                } else {
                    subsurface_block(&c, wy, depth, c.warp)
                };
                padded[pindex(px, yi, pz)] = id;
            }

            if c.water_level != i32::MIN && c.water_level > c.surface {
                for wy in c.surface + 1..=c.water_level { put(&mut padded, xi, wy, zi, WATER); }
                if c.temp < -0.32 { put(&mut padded, xi, c.water_level, zi, ICE); }
            }
            if c.lava_level != i32::MIN && c.lava_level > c.surface {
                for wy in c.surface + 1..=c.lava_level { put(&mut padded, xi, wy, zi, MAGMA); }
            }
        }
    }

    // PASS 3B: the procedural river network is used only in seed-generated
    // worlds. BMAP columns already contain raster-derived D8 river beds.
    if bmap.is_none() {
        connect_river_cascades(&mut padded, &cols);
        place_natural_waterfalls(&mut padded, base_x, base_z, seed);
    }

    // PASS 4: 3D cave systems, sinkholes, hillside caves and animal dens.
    carve_3d_caves(&mut padded, &cols, base_x, base_z, seed, bmap.is_some());
    decorate_caves(&mut padded, &cols, base_x, base_z, seed, bmap.is_some());
    if bmap.is_none() {
        place_cave_entrances(&mut padded, &cols, base_x, base_z, seed);
        place_surface_caves(&mut padded, &cols, base_x, base_z, seed);
    }

    // PASS 5: Region-seeded landmarks (villages, manors, castles, sky cities, ruins...).
    // The same region candidate is rebuilt by every intersecting chunk, so large
    // structures stay seamless across chunk boundaries and load order changes.
    if bmap.is_none() {
        place_landmarks(&mut padded, seed, base_x, base_z);
    }

    // Geodes
    for cz in (base_z - 64).div_euclid(64)..=(base_z + CHUNK_SIZE as i64 + 64).div_euclid(64) {
        for cx in (base_x - 64).div_euclid(64)..=(base_x + CHUNK_SIZE as i64 + 64).div_euclid(64) {
            let h = hash2(seed ^ tag(b"geode"), cx, cz);
            if h % 6 == 0 {
                let gx = cx * 64 + 20 + (h & 31) as i64;
                let gz = cz * 64 + 20 + ((h >> 8) & 31) as i64;
                let gy = -80 - ((h >> 16) % 120) as i32;
                
                let r = 4.5 + ((h >> 5) & 3) as f64 * 0.45;
                let ri = r.ceil() as i64;
                for dy in -ri..=ri {
                    for dz in -ri..=ri {
                        for dx in -ri..=ri {
                            let d = ((dx * dx + dy * dy + dz * dz) as f64).sqrt();
                            if d > r { continue; }
                            let (px, pz) = to_pad(gx + dx, gz + dz, base_x, base_z);
                            if !in_xz(px, pz) { continue; }
                            
                            let y = gy + dy as i32;
                            if y <= FLOOR_Y { continue; }
                            
                            let id = if d > r - 1.2 { CALCITE } 
                                     else if d > r - 2.5 && hash2(seed, gx + dx, gz + dz) % 3 == 0 { CRYSTAL } 
                                     else { AIR };
                            put(&mut padded, px, y, pz, id);
                        }
                    }
                }
            }
        }
    }

    // PASS 6: Dense, biome-specific vegetation. Every column uses its owning
    // chunk seed, derived from world coordinates, so border chunks agree.
    for pz in 2..PADDED_SIDE - 2 {
        for px in 2..PADDED_SIDE - 2 {
            let c = cols[pz * PADDED_SIDE + px];
            if c.surface <= SEA_LEVEL || c.is_road { continue; }

            let gx = base_x + px as i64 - PAD as i64;
            let gz = base_z + pz as i64 - PAD as i64;
            let xi = px as i32;
            let zi = pz as i32;
            let g = c.surface;
            if get_wy(&padded, xi, g + 1, zi) != AIR { continue; }
            if gx * gx + gz * gz < 130 * 130 { continue; }

            let local_seed = chunk_column_seed(seed, gx, gz);
            let h = hash2(local_seed ^ tag(b"flora"), gx, gz);
            let cluster = fbm2(gx as f64, gz as f64, 0.0105, 3, seed ^ tag(b"forest-stands"));
            let clear_patch = fbm2(gx as f64, gz as f64, 0.0022, 2, seed ^ tag(b"forest-clearings"));

            if bmap.is_some() {
                let forest_bias = match c.biome {
                    Biome::Forest | Biome::Jungle => 150,
                    Biome::Taiga => 105,
                    Biome::Plains => 16,
                    _ => 0,
                };
                if forest_bias > 0 && cluster > -0.48 && clear_patch < 0.74
                    && c.slope < 0.72 && h % 1_000 < forest_bias
                {
                    grow_map_tree(&mut padded, xi, zi, g, h);
                }
                continue;
            }

            match c.biome {
                Biome::Forest => {
                    if cluster > -0.40 && clear_patch < 0.68 && c.slope < 0.76 && h % 1_000 < 18 {
                        let kind = if c.moisture > 0.35 { 5 } else if h & 3 == 0 { 0 } else { 1 };
                        grow_tree(&mut padded, xi, zi, g, kind, h);
                    } else if h % 1_000 < 11 && c.slope < 0.45 {
                        grow_bush(&mut padded, xi, zi, g, h);
                    }
                }
                Biome::Taiga => {
                    if cluster > -0.44 && c.slope < 0.82 && h % 1_000 < 14 {
                        grow_tree(&mut padded, xi, zi, g, 0, h);
                    } else if h % 1_000 < 8 {
                        grow_bush(&mut padded, xi, zi, g, h);
                    }
                }
                Biome::Jungle => {
                    if cluster > -0.48 && c.slope < 0.82 && h % 1_000 < 22 {
                        grow_tree(&mut padded, xi, zi, g, 2, h);
                    } else if h % 1_000 < 13 {
                        grow_bush(&mut padded, xi, zi, g, h);
                    }
                }
                Biome::Plains => {
                    if cluster > 0.28 && clear_patch < 0.34 && c.slope < 0.38 && h % 1_000 < 4 {
                        grow_tree(&mut padded, xi, zi, g, 1, h);
                    } else if h % 1_000 < 5 && c.slope < 0.3 {
                        grow_bush(&mut padded, xi, zi, g, h);
                    }
                }
                Biome::Swamp => {
                    if cluster > -0.35 && c.slope < 0.72 && h % 1_000 < 10 {
                        grow_tree(&mut padded, xi, zi, g, 4, h);
                    }
                }
                Biome::Mycelial => {
                    if cluster > -0.35 && h % 1_000 < 14 {
                        grow_tree(&mut padded, xi, zi, g, 2, h);
                        if h & 7 == 0 { place_if_air(&mut padded, xi + 2, g + 1, zi, CRYSTAL); }
                    } else if h % 1_000 < 9 {
                        grow_bush(&mut padded, xi, zi, g, h);
                    }
                }
                Biome::Desert | Biome::Badlands => {
                    if h % 1_000 < 7 { grow_tree(&mut padded, xi, zi, g, 3, h); }
                }
                _ => {}
            }
        }
    }

    // PASS 7: Mesh & Extraction
    let mesh: ChunkMesh = super::mesh::build_chunk(seed, coord, &padded);

    let mut voxels = vec![AIR; super::CHUNK_VOLUME];
    for y in 0..CHUNK_HEIGHT {
        for z in 0..CHUNK_SIZE {
            let src = pindex(PAD, y, z + PAD);
            let dst = y * super::CHUNK_AREA + z * CHUNK_SIZE;
            voxels[dst..dst + CHUNK_SIZE].copy_from_slice(&padded[src..src + CHUNK_SIZE]);
        }
    }

    GeneratedChunk { coord, voxels, mesh }
}
