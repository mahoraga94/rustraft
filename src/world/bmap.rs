//! BMAP v2 reader and metric sampling layer for Rustraft.
//!
//! World coordinates are voxel blocks from the north-west corner of the BMAP
//! bounding rectangle: +X east, +Z south. One block represents 14 source metres
//! on every axis, keeping the national elevation range inside Rustraft's fixed
//! vertical volume without flattening the Himalaya. Cells are sampled bilinearly
//! for continuous terrain fields and by nearest
//! valid cell for categorical fields. Everything is loaded once and then
//! shared immutably by the chunk worker.

use std::{
    error::Error,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const HEADER_SIZE: usize = 128;
const RECORD_SIZE: usize = 32;
const VERSION: u16 = 2;
const FLAG_INSIDE: u8 = 0x01;
const FLAG_CHANNEL: u8 = 0x02;
const FLAG_MAJOR_CHANNEL: u8 = 0x04;
const FLAG_SNOW_ICE: u8 = 0x08;
const FLAG_FLOODPLAIN: u8 = 0x10;
const FLAG_WATERBODY: u8 = 0x40;
const FLAG_ROAD: u8 = 0x80;
const MAX_CELLS: u64 = 20_000_000;
/// BMAP records describe real metric geography. Rustraft has a fixed 1024-block
/// vertical span, so BMAP worlds use a uniform 14 metres per voxel on all axes.
pub const METERS_PER_BLOCK: f64 = 14.0;

const D8: [(isize, isize); 8] = [
    (1, 0),   // east
    (1, -1),  // north-east
    (0, -1),  // north
    (-1, -1), // north-west
    (-1, 0),  // west
    (-1, 1),  // south-west
    (0, 1),   // south
    (1, 1),   // south-east
];

#[derive(Clone, Copy, Debug)]
pub struct BmapSample {
    pub elevation_m: f64,
    pub biome: u8,
    pub climate: u8,
    pub moisture: u8,
    pub slope_deg: u8,
    pub settlement: u8,
    pub geology: u8,
    pub flags: u8,
    pub landform: u8,
    pub roughness: u8,
    pub aspect: u8,
    pub stream_distance_m: u16,
    pub precipitation_mm: u16,
    pub temperature_x10: i16,
    pub snow_persistence: u8,
    pub vegetation: u8,
    pub flow_log2: u8,
    pub flow_dir: u8,
    pub river_order: u8,
    pub soil: u8,
    pub curvature: i8,
    pub tpi: i8,
    pub tectonic_zone: u8,
    pub erosion: u8,
    pub flow_accumulation: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct RiverHit {
    /// Distance from the requested point to the nearest reconstructed channel.
    pub distance_m: f64,
    /// Approximate half-width of the water-bearing channel.
    pub half_width_m: f64,
    pub stream_order: u8,
    pub major: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct RoadHit {
    /// Perpendicular distance from the requested voxel column to the seeded road.
    pub distance_m: f64,
    /// Raster-derived half width plus half a voxel to avoid visible gaps.
    pub half_width_m: f64,
    /// 1 national highway, 2 strategic highway, 3 major connector,
    /// 4 mountain road, 5 trekking route.
    pub class: u8,
}

pub struct BmapWorld {
    country: String,
    nx: usize,
    ny: usize,
    min_lat: f64,
    max_lat: f64,
    min_lon: f64,
    max_lon: f64,
    step_x_m: f64,
    step_z_m: f64,
    profile_seed: u64,
    flags: u32,
    valid_cells: u64,
    cells: Vec<u8>,
    spawn: (i64, i64, i32),
}

impl BmapWorld {
    /// Load and fully validate a BMAP v2 file. The cell payload remains packed
    /// at 32 bytes/cell; there is no per-cell heap allocation.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Box<dyn Error>> {
        let path = path.as_ref();
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut h = [0_u8; HEADER_SIZE];
        file.read_exact(&mut h)?;

        if &h[0..4] != b"BMAP" {
            return Err(format!("{} is not a BMAP file", path.display()).into());
        }
        let version = u16le(&h[4..6]);
        let header_size = u16le(&h[6..8]) as usize;
        let flags = u32le(&h[8..12]);
        let record_size = u16le(&h[80..82]) as usize;
        if version != VERSION || header_size != HEADER_SIZE || record_size != RECORD_SIZE {
            return Err(format!(
                "unsupported BMAP layout: version={version}, header={header_size}, record={record_size}; expected v2/128/32"
            ).into());
        }

        let country = String::from_utf8_lossy(&h[12..28])
            .trim_end_matches('\0')
            .trim()
            .to_owned();
        let min_lat = f64le(&h[28..36]);
        let max_lat = f64le(&h[36..44]);
        let min_lon = f64le(&h[44..52]);
        let max_lon = f64le(&h[52..60]);
        let nx = u32le(&h[60..64]) as usize;
        let ny = u32le(&h[64..68]) as usize;
        let nominal_cell_m = f32::from_le_bytes(h[68..72].try_into()?) as f64;
        let profile_seed = u64::from_le_bytes(h[72..80].try_into()?);
        let valid_cells = u64::from_le_bytes(h[84..92].try_into()?);

        if nx == 0 || ny == 0 || !min_lat.is_finite() || !max_lat.is_finite()
            || !min_lon.is_finite() || !max_lon.is_finite()
            || min_lat >= max_lat || min_lon >= max_lon
            || !nominal_cell_m.is_finite() || nominal_cell_m <= 0.0
        {
            return Err("BMAP header contains invalid bounds, dimensions or cell spacing".into());
        }
        let count = (nx as u64).checked_mul(ny as u64)
            .ok_or("BMAP dimensions overflow")?;
        if count > MAX_CELLS {
            return Err(format!("BMAP has {count} cells; safety limit is {MAX_CELLS}").into());
        }
        let payload_len = count.checked_mul(RECORD_SIZE as u64)
            .ok_or("BMAP payload size overflow")?;
        let expected_len = (HEADER_SIZE as u64).checked_add(payload_len)
            .ok_or("BMAP file size overflow")?;
        if file_len != expected_len {
            return Err(format!(
                "BMAP length mismatch: expected {expected_len} bytes, got {file_len}"
            ).into());
        }

        let mean_lat = (min_lat + max_lat) * 0.5;
        let step_x_m = (max_lon - min_lon) * 111_320.0 * mean_lat.to_radians().cos() / nx as f64;
        let step_z_m = (max_lat - min_lat) * 111_132.0 / ny as f64;
        if !step_x_m.is_finite() || !step_z_m.is_finite() || step_x_m <= 0.0 || step_z_m <= 0.0 {
            return Err("BMAP geographic bounds produced an invalid metric grid".into());
        }

        let payload_len_usize = usize::try_from(payload_len)
            .map_err(|_| "BMAP payload does not fit this platform's address space")?;
        let mut cells = vec![0_u8; payload_len_usize];
        file.seek(SeekFrom::Start(HEADER_SIZE as u64))?;
        file.read_exact(&mut cells)?;

        let mut actual_inside = 0_u64;
        for record in cells.chunks_exact(RECORD_SIZE) {
            if record[8] & FLAG_INSIDE != 0 { actual_inside += 1; }
        }
        if actual_inside != valid_cells {
            return Err(format!(
                "BMAP inside-cell count mismatch: header={valid_cells}, payload={actual_inside}"
            ).into());
        }
        if valid_cells == 0 {
            return Err("BMAP contains no in-country cells".into());
        }

        let mut result = Self {
            country,
            nx,
            ny,
            min_lat,
            max_lat,
            min_lon,
            max_lon,
            step_x_m,
            step_z_m,
            profile_seed,
            flags,
            valid_cells,
            cells,
            spawn: (0, 0, 0),
        };
        result.spawn = result.find_spawn();
        Ok(result)
    }

    #[inline]
    pub fn country(&self) -> &str { &self.country }

    #[inline]
    pub fn dimensions(&self) -> (usize, usize) { (self.nx, self.ny) }

    #[inline]
    pub fn metric_cell_size(&self) -> (f64, f64) { (self.step_x_m, self.step_z_m) }

    #[inline]
    pub fn valid_cells(&self) -> u64 { self.valid_cells }

    #[inline]
    pub fn profile_seed(&self) -> u64 { self.profile_seed }

    #[inline]
    pub fn approximate_profile(&self) -> bool { self.flags & 1 != 0 }

    #[inline]
    pub fn geographic_bounds(&self) -> (f64, f64, f64, f64) {
        (self.min_lat, self.max_lat, self.min_lon, self.max_lon)
    }

    /// World-space dimensions in Rustraft voxel blocks, with the same
    /// north-west origin used by chunk generation and D8 reconstruction.
    #[inline]
    pub fn world_extent(&self) -> (f64, f64) {
        let (x, z) = self.world_extent_m();
        (x / METERS_PER_BLOCK, z / METERS_PER_BLOCK)
    }

    #[inline]
    pub fn world_extent_m(&self) -> (f64, f64) {
        (self.nx as f64 * self.step_x_m, self.ny as f64 * self.step_z_m)
    }

    /// Spawn is chosen once from the suitability raster and constrained to
    /// moderate elevation and grade. It is not asserted to be a real town.
    #[inline]
    pub fn spawn(&self) -> (i64, i64, i32) { self.spawn }

    #[inline]
    pub fn spawn_chunk(&self) -> (i32, i32) {
        (
            self.spawn.0.div_euclid(super::CHUNK_SIZE as i64) as i32,
            self.spawn.1.div_euclid(super::CHUNK_SIZE as i64) as i32,
        )
    }

    /// Bilinearly sample continuous fields. Categorical attributes come from
    /// the closest valid in-country cell, preventing biome/soil averaging.
    pub fn sample(&self, x_blocks: f64, z_blocks: f64) -> Option<BmapSample> {
        if !x_blocks.is_finite() || !z_blocks.is_finite() || x_blocks < 0.0 || z_blocks < 0.0 {
            return None;
        }
        // Public coordinates are Rustraft blocks. Convert to source metres.
        let x_m = x_blocks * METERS_PER_BLOCK;
        let z_m = z_blocks * METERS_PER_BLOCK;
        let (extent_x, extent_z) = self.world_extent_m();
        if x_m >= extent_x || z_m >= extent_z { return None; }

        // Convert metric coordinates to centre-index coordinates.
        let gx = x_m / self.step_x_m - 0.5;
        let gz = z_m / self.step_z_m - 0.5;
        let x0 = gx.floor() as isize;
        let z0 = gz.floor() as isize;
        let tx = gx - x0 as f64;
        let tz = gz - z0 as f64;
        let candidates = [
            (x0, z0, (1.0 - tx) * (1.0 - tz)),
            (x0 + 1, z0, tx * (1.0 - tz)),
            (x0, z0 + 1, (1.0 - tx) * tz),
            (x0 + 1, z0 + 1, tx * tz),
        ];

        let mut nearest: Option<(f64, usize)> = None;
        let mut weight_sum = 0.0;
        let mut elevation_sum = 0.0;
        let mut moisture_sum = 0.0;
        let mut slope_sum = 0.0;
        let mut settlement_sum = 0.0;
        let mut precipitation_sum = 0.0;
        let mut temperature_sum = 0.0;
        let mut snow_sum = 0.0;
        let mut vegetation_sum = 0.0;
        let mut erosion_sum = 0.0;
        let mut roughness_sum = 0.0;
        let mut curvature_sum = 0.0;
        let mut tpi_sum = 0.0;

        for (col, row, weight) in candidates {
            if col < 0 || row < 0 || col >= self.nx as isize || row >= self.ny as isize {
                continue;
            }
            let idx = row as usize * self.nx + col as usize;
            let rec = self.record(idx);
            if rec[8] & FLAG_INSIDE == 0 { continue; }
            let distance_sq = (x_m - (col as f64 + 0.5) * self.step_x_m).powi(2)
                + (z_m - (row as f64 + 0.5) * self.step_z_m).powi(2);
            if nearest.map_or(true, |(best, _)| distance_sq < best) {
                nearest = Some((distance_sq, idx));
            }
            weight_sum += weight;
            elevation_sum += rec_u16(rec, 0) as f64 * weight;
            moisture_sum += rec[4] as f64 * weight;
            slope_sum += rec[5] as f64 * weight;
            settlement_sum += rec[6] as f64 * weight;
            precipitation_sum += rec_u16(rec, 14) as f64 * weight;
            temperature_sum += rec_i16(rec, 16) as f64 * weight;
            snow_sum += rec[18] as f64 * weight;
            vegetation_sum += rec[19] as f64 * weight;
            roughness_sum += rec[10] as f64 * weight;
            erosion_sum += rec[27] as f64 * weight;
            if rec[8] & FLAG_ROAD == 0 {
                curvature_sum += (rec[24] as i8) as f64 * weight;
                tpi_sum += (rec[25] as i8) as f64 * weight;
            }
        }

        // A strict half-cell coverage rule clips the country raster to its
        // stored polygon rather than letting the bilinear kernel grow land.
        if weight_sum < 0.5 { return None; }
        let (_, idx) = nearest?;
        let rec = self.record(idx);
        let inv = weight_sum.recip();
        Some(BmapSample {
            // Small seeded lakes may be narrower than the 500 m raster cell.
            // Preserve their encoded flat water surface rather than blending it
            // with adjacent hills when the nearest categorical cell is water.
            elevation_m: if rec[8] & FLAG_WATERBODY != 0 {
                rec_u16(rec, 0) as f64
            } else {
                elevation_sum * inv
            },
            biome: rec[2], climate: rec[3],
            moisture: (moisture_sum * inv).round().clamp(0.0, 255.0) as u8,
            slope_deg: (slope_sum * inv).round().clamp(0.0, 89.0) as u8,
            settlement: (settlement_sum * inv).round().clamp(0.0, 255.0) as u8,
            geology: rec[7], flags: rec[8], landform: rec[9],
            roughness: (roughness_sum * inv).round().clamp(0.0, 255.0) as u8,
            aspect: rec[11],
            stream_distance_m: rec_u16(rec, 12),
            precipitation_mm: (precipitation_sum * inv).round().clamp(0.0, 65535.0) as u16,
            temperature_x10: (temperature_sum * inv).round().clamp(-32768.0, 32767.0) as i16,
            snow_persistence: (snow_sum * inv).round().clamp(0.0, 255.0) as u8,
            vegetation: (vegetation_sum * inv).round().clamp(0.0, 255.0) as u8,
            flow_log2: rec[20], flow_dir: rec[21], river_order: rec[22], soil: rec[23],
            // Road cells reuse the old curvature/TPI slots for their encoded
            // cross-track offset and road class. Do not expose those metadata
            // bytes as geomorphometry to the terrain generator.
            curvature: if rec[8] & FLAG_ROAD != 0 { 0 } else {
                (curvature_sum * inv).round().clamp(-128.0, 127.0) as i8
            },
            tpi: if rec[8] & FLAG_ROAD != 0 { 0 } else {
                (tpi_sum * inv).round().clamp(-128.0, 127.0) as i8
            },
            tectonic_zone: rec[26],
            erosion: (erosion_sum * inv).round().clamp(0.0, 255.0) as u8,
            flow_accumulation: rec_u32(rec, 28),
        })
    }

    /// Find the closest river segment represented by a channel cell's D8
    /// downstream edge. This turns a 500 m hydrographic raster into metre-scale
    /// channels in the voxel world instead of filling whole raster cells.
    pub fn river_near(&self, x_blocks: f64, z_blocks: f64) -> Option<RiverHit> {
        if !x_blocks.is_finite() || !z_blocks.is_finite()
            || x_blocks < 0.0 || z_blocks < 0.0
        { return None; }
        let x_m = x_blocks * METERS_PER_BLOCK;
        let z_m = z_blocks * METERS_PER_BLOCK;
        let (extent_x, extent_z) = self.world_extent_m();
        if x_m >= extent_x || z_m >= extent_z { return None; }
        let col = (x_m / self.step_x_m).floor() as isize;
        let row = (z_m / self.step_z_m).floor() as isize;
        // All channel segments end at one of the adjacent D8 cells; a 3x3
        // neighbourhood is sufficient at this raster resolution.
        let rx = 1_isize;
        let rz = 1_isize;
        let mut best: Option<RiverHit> = None;

        for dz in -rz..=rz {
            for dx in -rx..=rx {
                let sx = col + dx;
                let sz = row + dz;
                if sx < 0 || sz < 0 || sx >= self.nx as isize || sz >= self.ny as isize {
                    continue;
                }
                let idx = sz as usize * self.nx + sx as usize;
                let rec = self.record(idx);
                if rec[8] & FLAG_CHANNEL == 0 { continue; }
                let dir = rec[21];
                if dir >= 8 { continue; }
                let (ddx, ddz) = D8[dir as usize];
                let ex = sx + ddx;
                let ez = sz + ddz;
                if ex < 0 || ez < 0 || ex >= self.nx as isize || ez >= self.ny as isize {
                    continue;
                }
                let ax = (sx as f64 + 0.5) * self.step_x_m;
                let az = (sz as f64 + 0.5) * self.step_z_m;
                let bx = (ex as f64 + 0.5) * self.step_x_m;
                let bz = (ez as f64 + 0.5) * self.step_z_m;
                let distance = point_segment_distance(x_m, z_m, ax, az, bx, bz);
                let order = rec[22];
                let major = rec[8] & FLAG_MAJOR_CHANNEL != 0;
                let half_width = (4.0 + order as f64 * 2.3 + if major { 13.0 } else { 0.0 })
                    .clamp(5.0, 38.0);
                if best.map_or(true, |hit| distance < hit.distance_m) {
                    best = Some(RiverHit { distance_m: distance, half_width_m: half_width, stream_order: order, major });
                }
            }
        }
        best.filter(|hit| hit.distance_m <= hit.half_width_m + 10.0)
    }

    /// Reconstruct a narrow road/trail stripe from the per-cell embedded
    /// corridor metadata. The generator stores local bearing and signed
    /// cross-track offset, so a 500 m atlas can still render roads at voxel scale.
    pub fn road_near(&self, x_blocks: f64, z_blocks: f64) -> Option<RoadHit> {
        if !x_blocks.is_finite() || !z_blocks.is_finite() || x_blocks < 0.0 || z_blocks < 0.0 {
            return None;
        }
        let x_m = x_blocks * METERS_PER_BLOCK;
        let z_m = z_blocks * METERS_PER_BLOCK;
        let (extent_x, extent_z) = self.world_extent_m();
        if x_m >= extent_x || z_m >= extent_z { return None; }
        let col = (x_m / self.step_x_m).floor() as usize;
        let row = (z_m / self.step_z_m).floor() as usize;
        let rec = self.record(row * self.nx + col);
        if rec[8] & FLAG_ROAD == 0 { return None; }

        let bearing = rec[11] as f64 / 255.0 * std::f64::consts::TAU;
        let normal_x = -bearing.sin();
        let normal_z = bearing.cos();
        let center_x = (col as f64 + 0.5) * self.step_x_m;
        let center_z = (row as f64 + 0.5) * self.step_z_m;
        let encoded_offset = (rec[24] as i8) as f64 * 5.0;
        let local_offset = (x_m - center_x) * normal_x + (z_m - center_z) * normal_z;
        let distance_m = (encoded_offset + local_offset).abs();
        let class = rec[25].min(5).max(1);
        let core_half_width = match class { 1 => 6.0, 2 => 5.0, 3 => 4.0, 4 => 3.0, _ => 1.8 };
        let half_width_m = core_half_width + METERS_PER_BLOCK * 0.45;
        (distance_m <= half_width_m).then_some(RoadHit { distance_m, half_width_m, class })
    }

    /// Return the map's sampled ground elevation or an ocean-floor elevation
    /// outside the national polygon. `None` is deliberately water, never
    /// procedural land; this is what makes the mapped region finite.
    pub fn surface_height(&self, x_blocks: i64, z_blocks: i64) -> i32 {
        if let Some(sample) = self.sample(x_blocks as f64, z_blocks as f64) {
            (sample.elevation_m / METERS_PER_BLOCK).round().clamp(-25.0, 630.0) as i32
        } else {
            ocean_floor(x_blocks, z_blocks)
        }
    }

    fn find_spawn(&self) -> (i64, i64, i32) {
        let mut best = (0_i64, 0_i64, 0_i32);
        let mut best_score = f64::NEG_INFINITY;
        let mut fallback = best;
        let mut fallback_score = f64::NEG_INFINITY;
        for row in 0..self.ny {
            for col in 0..self.nx {
                let rec = self.record(row * self.nx + col);
                if rec[8] & FLAG_INSIDE == 0 { continue; }
                let elevation = rec_u16(rec, 0) as i32;
                let slope = rec[5] as f64;
                let suitability = rec[6] as f64;
                let score = suitability - slope * 1.7 - (elevation - 2600).max(0) as f64 * 0.012;
                if score > fallback_score {
                    fallback_score = score;
                    fallback = self.cell_center(col, row, elevation);
                }
                if slope > 28.0 || elevation < 80 || elevation > 4200 { continue; }
                if score > best_score {
                    best_score = score;
                    best = self.cell_center(col, row, elevation);
                }
            }
        }
        if best_score.is_finite() { best } else { fallback }
    }

    #[inline]
    fn cell_center(&self, col: usize, row: usize, elevation: i32) -> (i64, i64, i32) {
        (
            (((col as f64 + 0.5) * self.step_x_m) / METERS_PER_BLOCK).round() as i64,
            (((row as f64 + 0.5) * self.step_z_m) / METERS_PER_BLOCK).round() as i64,
            (elevation as f64 / METERS_PER_BLOCK).round() as i32,
        )
    }

    #[inline(always)]
    fn record(&self, index: usize) -> &[u8] {
        let start = index * RECORD_SIZE;
        &self.cells[start..start + RECORD_SIZE]
    }
}

/// Smooth ocean-floor relief. It remains below the fixed sea level, so every
/// out-of-map column is water from its seabed up to Y=0.
#[inline]
pub fn ocean_floor(x: i64, z: i64) -> i32 {
    let xf = x as f64;
    let zf = z as f64;
    let broad = smooth_hash_noise(x, z, 320.0, 0x0CE4_A11C_5EA5_0001);
    let detail = smooth_hash_noise(x, z, 67.0, 0x0CE4_A11C_5EA5_0002);
    let shelf = 2.0 + (broad * 0.5 + 0.5) * 5.0 + (detail * 0.5 + 0.5) * 1.5;
    let trench = ((xf * 0.00021).sin() * (zf * 0.00017).cos()).abs() * 3.0;
    (-(shelf + trench).round() as i32).clamp(-12, -2)
}

#[inline]
fn point_segment_distance(px: f64, pz: f64, ax: f64, az: f64, bx: f64, bz: f64) -> f64 {
    let vx = bx - ax;
    let vz = bz - az;
    let wx = px - ax;
    let wz = pz - az;
    let denom = vx * vx + vz * vz;
    let t = if denom > 1.0e-12 { ((wx * vx + wz * vz) / denom).clamp(0.0, 1.0) } else { 0.0 };
    (px - (ax + vx * t)).hypot(pz - (az + vz * t))
}

#[inline]
fn smooth_hash_noise(x: i64, z: i64, scale: f64, seed: u64) -> f64 {
    let fx = x as f64 / scale;
    let fz = z as f64 / scale;
    let ix = fx.floor() as i64;
    let iz = fz.floor() as i64;
    let tx = fade(fx - ix as f64);
    let tz = fade(fz - iz as f64);
    let a = hash_noise(ix, iz, seed);
    let b = hash_noise(ix + 1, iz, seed);
    let c = hash_noise(ix, iz + 1, seed);
    let d = hash_noise(ix + 1, iz + 1, seed);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * tz
}

#[inline]
fn fade(t: f64) -> f64 { t * t * (3.0 - 2.0 * t) }

#[inline]
fn hash_noise(x: i64, z: i64, seed: u64) -> f64 {
    let mut h = seed ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (z as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h >> 11) as f64 / 4_503_599_627_370_496.0 * 2.0 - 1.0
}

#[inline]
fn f64le(bytes: &[u8]) -> f64 {
    f64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3],
        bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}
#[inline]
fn u16le(bytes: &[u8]) -> u16 { u16::from_le_bytes([bytes[0], bytes[1]]) }
#[inline]
fn u32le(bytes: &[u8]) -> u32 { u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) }
#[inline]
fn rec_u16(rec: &[u8], at: usize) -> u16 { u16le(&rec[at..at + 2]) }
#[inline]
fn rec_i16(rec: &[u8], at: usize) -> i16 { i16::from_le_bytes([rec[at], rec[at + 1]]) }
#[inline]
fn rec_u32(rec: &[u8], at: usize) -> u32 { u32le(&rec[at..at + 4]) }

// Keep otherwise-unused header metadata available for future map browsers and
// format diagnostics without introducing per-frame metadata work.
#[allow(dead_code)]
fn _header_metadata(map: &BmapWorld) -> (f64, f64, f64, f64, u64, u32) {
    (map.min_lat, map.max_lat, map.min_lon, map.max_lon, map.profile_seed, map.flags)
}

#[allow(dead_code)]
const _: u8 = FLAG_SNOW_ICE | FLAG_FLOODPLAIN;
