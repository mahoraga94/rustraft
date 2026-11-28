use crate::math::{Aabb, Vec3};

use super::{
    generator::{padded_block, river_flow_direction, PAD},
    index_to_y, ChunkCoord, ChunkMesh, DrawRange, MeshSection, CHUNK_HEIGHT,
    AIR, ANDESITE, BASALT, CALCITE, CHUNK_SIZE, CLAY, CRYSTAL,
    DEEPSLATE, DIORITE, DIRT, GRASS, GRANITE, GRAVEL, ICE, LEAVES,
    MAGMA, MOSSY_STONE, MUD, MYCELIUM, OBSIDIAN, ORANGE_TERRACOTTA,
    PACKED_ICE, PODZOL, PRISMARINE, RED_SAND, RED_SANDSTONE, SAND,
    SANDSTONE, SECTION_HEIGHT, SECTIONS_PER_CHUNK, SLATE, SNOW,
    STONE, TERRACOTTA, TUFF, UMBER, WATER, WOOD, WORLD_MIN_Y,
};

use crate::render::texture::{
    MAT_ANDESITE, MAT_BARK, MAT_BASALT, MAT_CALCITE, MAT_CLAY,
    MAT_CRYSTAL, MAT_DEEPSLATE, MAT_DIORITE, MAT_DIRT, MAT_GRANITE,
    MAT_GRASS_BLADE, MAT_GRASS_SIDE, MAT_GRASS_TOP, MAT_GRAVEL,
    MAT_ICE, MAT_LEAVES, MAT_MAGMA, MAT_MOSSY_STONE, MAT_MUD,
    MAT_MYCELIUM_SIDE, MAT_MYCELIUM_TOP, MAT_OBSIDIAN,
    MAT_ORANGE_TERRACOTTA, MAT_PACKED_ICE, MAT_PODZOL_SIDE,
    MAT_PODZOL_TOP, MAT_PRISMARINE, MAT_RED_SAND, MAT_RED_SANDSTONE,
    MAT_SAND, MAT_SANDSTONE, MAT_SLATE, MAT_SNOW, MAT_STONE,
    MAT_TERRACOTTA, MAT_TUFF, MAT_UMBER, MAT_WATER, MAT_WOOD_END,
};

// ------------------------------------------------------------
// GPU VERTEX: 28 BYTES
// ------------------------------------------------------------
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [i8; 3],
    pub tint: [u8; 3],
    pub material: u8,
    pub ao: u8,
    pub uv: [f32; 2],
}

impl Vertex {
    #[inline(always)]
    fn new(
        position: [f32; 3],
        normal: [f32; 3],
        tint: [u8; 3],
        uv: [f32; 2],
        material: u8,
        ao: u8,
    ) -> Self {
        Self {
            position,
            normal: [
                (normal[0] * 127.0).round() as i8,
                (normal[1] * 127.0).round() as i8,
                (normal[2] * 127.0).round() as i8,
            ],
            tint,
            material,
            ao,
            uv,
        }
    }
}

#[inline(always)]
fn hash(mut h: u64) -> u64 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline(always)]
fn coord_hash(seed: u64, x: i64, y: i32, z: i64) -> u64 {
    hash(
        seed
            ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ (z as u64).wrapping_mul(0x94D0_49BB_1331_11EB),
    )
}

#[inline(always)]
fn block_tint(id: u8, seed: u64, x: i64, z: i64) -> [u8; 3] {
    let h = coord_hash(seed, x, 0, z);
    let factor = 0.988 + ((h >> 56) as u8) as f32 * (0.012 / 255.0);
    let base = match id {
        GRASS => [255.0, 255.0, 247.0],
        DIRT => [255.0, 251.0, 244.0],
        MUD => [249.0, 250.0, 245.0],
        SAND => [255.0, 255.0, 248.0],
        STONE => [250.0, 252.0, 255.0],
        GRANITE => [255.0, 251.0, 251.0],
        BASALT => [247.0, 250.0, 255.0],
        GRAVEL => [255.0, 253.0, 246.0],
        WOOD => [255.0, 251.0, 242.0],
        LEAVES => [250.0, 255.0, 246.0],
        MOSSY_STONE => [249.0, 255.0, 246.0],
        CRYSTAL => [255.0, 255.0, 255.0],
        SNOW => [251.0, 254.0, 255.0],
        CLAY => [246.0, 250.0, 255.0],
        SANDSTONE => [255.0, 252.0, 244.0],
        RED_SAND => [255.0, 244.0, 238.0],
        RED_SANDSTONE => [255.0, 246.0, 240.0],
        TERRACOTTA => [255.0, 248.0, 240.0],
        ORANGE_TERRACOTTA => [255.0, 244.0, 232.0],
        DEEPSLATE => [244.0, 248.0, 253.0],
        TUFF => [247.0, 252.0, 247.0],
        ANDESITE => [250.0, 252.0, 254.0],
        DIORITE => [255.0, 255.0, 252.0],
        OBSIDIAN => [240.0, 240.0, 250.0],
        MAGMA => [255.0, 248.0, 238.0],
        ICE => [248.0, 253.0, 255.0],
        PACKED_ICE => [244.0, 250.0, 255.0],
        PODZOL => [255.0, 250.0, 244.0],
        MYCELIUM => [252.0, 246.0, 255.0],
        CALCITE => [255.0, 255.0, 253.0],
        SLATE => [247.0, 250.0, 255.0],
        UMBER => [255.0, 250.0, 244.0],
        PRISMARINE => [244.0, 255.0, 251.0],
        _ => [255.0, 255.0, 255.0],
    };
    [
        (base[0] * factor).round() as u8,
        (base[1] * factor).round() as u8,
        (base[2] * factor).round() as u8,
    ]
}

#[inline(always)]
fn material_for(id: u8, normal: [f32; 3]) -> u8 {
    match id {
        GRASS => if normal[1] > 0.5 { MAT_GRASS_TOP } else { MAT_GRASS_SIDE },
        PODZOL => if normal[1] > 0.5 { MAT_PODZOL_TOP } else { MAT_PODZOL_SIDE },
        MYCELIUM => if normal[1] > 0.5 { MAT_MYCELIUM_TOP } else { MAT_MYCELIUM_SIDE },
        DIRT => MAT_DIRT,
        MUD => MAT_MUD,
        SAND => MAT_SAND,
        RED_SAND => MAT_RED_SAND,
        STONE => MAT_STONE,
        GRANITE => MAT_GRANITE,
        BASALT => MAT_BASALT,
        GRAVEL => MAT_GRAVEL,
        MOSSY_STONE => MAT_MOSSY_STONE,
        CRYSTAL => MAT_CRYSTAL,
        LEAVES => MAT_LEAVES,
        SNOW => MAT_SNOW,
        CLAY => MAT_CLAY,
        SANDSTONE => MAT_SANDSTONE,
        RED_SANDSTONE => MAT_RED_SANDSTONE,
        TERRACOTTA => MAT_TERRACOTTA,
        ORANGE_TERRACOTTA => MAT_ORANGE_TERRACOTTA,
        DEEPSLATE => MAT_DEEPSLATE,
        TUFF => MAT_TUFF,
        ANDESITE => MAT_ANDESITE,
        DIORITE => MAT_DIORITE,
        OBSIDIAN => MAT_OBSIDIAN,
        MAGMA => MAT_MAGMA,
        ICE => MAT_ICE,
        PACKED_ICE => MAT_PACKED_ICE,
        CALCITE => MAT_CALCITE,
        SLATE => MAT_SLATE,
        UMBER => MAT_UMBER,
        PRISMARINE => MAT_PRISMARINE,
        WOOD => if normal[1].abs() > 0.5 { MAT_WOOD_END } else { MAT_BARK },
        _ => MAT_STONE,
    }
}

// ------------------------------------------------------------
// WORLD-ALIGNED UV (point[1] is WORLD Y, may be negative; the
// atlas repeats, so negative UVs tile correctly).
// ------------------------------------------------------------
#[inline(always)]
fn face_uv(
    coord: ChunkCoord,
    point: [f32; 3],
    normal: [f32; 3],
    material: u8,
    block_y: f32,
) -> [f32; 2] {
    let base_x = (coord.x as i64 * CHUNK_SIZE as i64).rem_euclid(256) as f32;
    let base_z = (coord.z as i64 * CHUNK_SIZE as i64).rem_euclid(256) as f32;

    if material == MAT_GRASS_SIDE
        || material == MAT_PODZOL_SIDE
        || material == MAT_MYCELIUM_SIDE
    {
        let local_v = (point[1] - block_y).clamp(0.0, 1.0);
        if normal[0].abs() > 0.5 {
            return [base_z + point[2], local_v];
        }
        return [base_x + point[0], local_v];
    }

    if normal[0].abs() > 0.5 {
        [base_z + point[2], point[1]]
    } else if normal[1].abs() > 0.5 {
        [base_x + point[0], base_z + point[2]]
    } else {
        [base_x + point[0], point[1]]
    }
}

#[inline(always)]
fn occludes(id: u8) -> bool { id != AIR && id != WATER }

#[inline]
fn corner_ao(
    padded: &[u8],
    block: [i32; 3],
    corner: [f32; 3],
    normal: [f32; 3],
) -> u8 {
    let n = [normal[0] as i32, normal[1] as i32, normal[2] as i32];
    let (a, b) = if n[0] != 0 { (1, 2) }
        else if n[1] != 0 { (0, 2) }
        else { (0, 1) };

    // corner Y is world; convert back to an index for the lookup.
    let padded_corner = [
        corner[0] + PAD as f32,
        corner[1] - WORLD_MIN_Y as f32,
        corner[2] + PAD as f32,
    ];
    let block_index_y = block[1];

    let sa = if padded_corner[a] >= block[a] as f32 + 0.5 { 1 } else { -1 };
    let sb = if padded_corner[b] >= block[b] as f32 + 0.5 { 1 } else { -1 };

    let outside = [block[0] + n[0], block_index_y + n[1], block[2] + n[2]];
    let mut p1 = outside;
    let mut p2 = outside;
    let mut p3 = outside;
    p1[a] += sa;
    p2[b] += sb;
    p3[a] += sa;
    p3[b] += sb;

    let side1 = occludes(padded_block(padded, p1[0], p1[1], p1[2]));
    let side2 = occludes(padded_block(padded, p2[0], p2[1], p2[2]));
    let corner_occ = occludes(padded_block(padded, p3[0], p3[1], p3[2]));

    let level = if side1 && side2 {
        0
    } else {
        3 - side1 as u8 - side2 as u8 - corner_occ as u8
    };
    const AO: [u8; 4] = [148, 184, 221, 255];
    AO[level as usize]
}

const TRIANGLES: [usize; 6] = [0, 1, 2, 2, 3, 0];

#[inline]
fn push_quad(
    out: &mut Vec<Vertex>,
    padded: &[u8],
    coord: ChunkCoord,
    block: [i32; 3],
    corners: [[f32; 3]; 4],
    normal: [f32; 3],
    color: [u8; 3],
    material: u8,
) {
    let mut ao = [255_u8; 4];
    let mut uv = [[0.0_f32; 2]; 4];
    for i in 0..4 {
        ao[i] = corner_ao(padded, block, corners[i], normal);
        uv[i] = face_uv(coord, corners[i], normal, material, corners[0][1].min(corners[1][1]).min(corners[2][1]).min(corners[3][1]));
    }
    for index in TRIANGLES {
        out.push(Vertex::new(corners[index], normal, color, uv[index], material, ao[index]));
    }
}

#[inline]
fn push_water_quad(
    out: &mut Vec<Vertex>,
    coord: ChunkCoord,
    corners: [[f32; 3]; 4],
    normal: [f32; 3],
    flow: [f32; 3],
) {
    let mut uv = [[0.0_f32; 2]; 4];
    for i in 0..4 {
        uv[i] = face_uv(coord, corners[i], normal, MAT_WATER, 0.0);
    }
    let tint = [
        ((flow[0].clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8,
        ((flow[1].clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round() as u8,
        (flow[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ];
    for index in TRIANGLES {
        out.push(Vertex::new(corners[index], normal, tint, uv[index], MAT_WATER, 255));
    }
}

// ------------------------------------------------------------
// SOLID BLOCKS (y range is an INDEX range)
// ------------------------------------------------------------
fn append_opaque(
    seed: u64,
    coord: ChunkCoord,
    padded: &[u8],
    out: &mut Vec<Vertex>,
    y_begin: usize,
    y_end: usize,
) {
    for z in 0..CHUNK_SIZE {
        let pz = (PAD + z) as i32;
        let zf = z as f32;
        let z1 = zf + 1.0;
        for x in 0..CHUNK_SIZE {
            let px = (PAD + x) as i32;
            let xf = x as f32;
            let x1 = xf + 1.0;
            let global_x = coord.x as i64 * CHUNK_SIZE as i64 + x as i64;
            let global_z = coord.z as i64 * CHUNK_SIZE as i64 + z as i64;

            for y in y_begin..y_end {
                let yi = y as i32;
                let id = padded_block(padded, px, yi, pz);
                if id == AIR || id == WATER { continue; }

                let y0 = index_to_y(y) as f32;
                let y1 = y0 + 1.0;
                let color = block_tint(id, seed, global_x, global_z);
                let block = [px, yi, pz];

                if matches!(padded_block(padded, px, yi, pz + 1), AIR | WATER) {
                    let n = [0.0, 0.0, 1.0];
                    push_quad(out, padded, coord, block,
                        [[xf, y0, z1], [x1, y0, z1], [x1, y1, z1], [xf, y1, z1]],
                        n, color, material_for(id, n));
                }
                if matches!(padded_block(padded, px - 1, yi, pz), AIR | WATER) {
                    let n = [-1.0, 0.0, 0.0];
                    push_quad(out, padded, coord, block,
                        [[xf, y0, zf], [xf, y0, z1], [xf, y1, z1], [xf, y1, zf]],
                        n, color, material_for(id, n));
                }
                if matches!(padded_block(padded, px + 1, yi, pz), AIR | WATER) {
                    let n = [1.0, 0.0, 0.0];
                    push_quad(out, padded, coord, block,
                        [[x1, y0, z1], [x1, y0, zf], [x1, y1, zf], [x1, y1, z1]],
                        n, color, material_for(id, n));
                }
                if matches!(padded_block(padded, px, yi, pz - 1), AIR | WATER) {
                    let n = [0.0, 0.0, -1.0];
                    push_quad(out, padded, coord, block,
                        [[x1, y0, zf], [xf, y0, zf], [xf, y1, zf], [x1, y1, zf]],
                        n, color, material_for(id, n));
                }
                if matches!(padded_block(padded, px, yi + 1, pz), AIR | WATER) {
                    let n = [0.0, 1.0, 0.0];
                    push_quad(out, padded, coord, block,
                        [[xf, y1, z1], [x1, y1, z1], [x1, y1, zf], [xf, y1, zf]],
                        n, color, material_for(id, n));
                }
                if matches!(padded_block(padded, px, yi - 1, pz), AIR | WATER) {
                    let n = [0.0, -1.0, 0.0];
                    push_quad(out, padded, coord, block,
                        [[xf, y0, zf], [x1, y0, zf], [x1, y0, z1], [xf, y0, z1]],
                        n, color, material_for(id, n));
                }
            }
        }
    }
}

#[inline]
fn local_water_surface(padded: &[u8], x: i32, z: i32, around_y: i32) -> Option<i32> {
    let low = (around_y - 8).max(0);
    let high = (around_y + 8).min(CHUNK_HEIGHT as i32 - 1);
    let mut best: Option<(i32, i32)> = None;
    for y in low..=high {
        if padded_block(padded, x, y, z) == WATER
            && padded_block(padded, x, y + 1, z) == AIR
        {
            let distance = (y - around_y).abs();
            if best.map_or(true, |(_, old_distance)| distance < old_distance) {
                best = Some((y, distance));
            }
        }
    }
    best.map(|(y, _)| y)
}

// Water follows the local drop between neighboring surface columns. Still
// lakes/oceans get a gentle low-speed ripple; cascades animate vertically.
#[inline]
fn local_water_bed(padded: &[u8], x: i32, z: i32, around_y: i32) -> Option<i32> {
    let low = (around_y - 72).max(0);
    for y in (low..around_y).rev() {
        let id = padded_block(padded, x, y, z);
        if id != AIR && id != WATER && id != ICE {
            return Some(y);
        }
    }
    None
}

#[inline]
fn water_flow(seed: u64, coord: ChunkCoord, padded: &[u8], x: i32, z: i32, y: i32) -> [f32; 3] {
    let world_x = coord.x as i64 * CHUNK_SIZE as i64 + x as i64 - PAD as i64;
    let world_z = coord.z as i64 * CHUNK_SIZE as i64 + z as i64 - PAD as i64;
    if let Some(flow) = river_flow_direction(seed, world_x, world_z) {
        return flow;
    }

    // Water surfaces in non-river channels are often level even while their beds descend.
    // Use the submerged bed gradient for a meaningful current direction.
    let Some(own_bed) = local_water_bed(padded, x, z, y) else {
        return [0.0, 0.0, 0.14];
    };
    let mut flow_x = 0.0_f32;
    let mut flow_z = 0.0_f32;
    for (dx, dz) in [(-1_i32, 0_i32), (1, 0), (0, -1), (0, 1)] {
        let Some(neighbor_surface) = local_water_surface(padded, x + dx, z + dz, y) else {
            continue;
        };
        let Some(neighbor_bed) = local_water_bed(padded, x + dx, z + dz, neighbor_surface) else {
            continue;
        };
        // A lower neighboring bed is downhill. A higher one contributes the
        // opposite gradient, producing a stable central-difference direction.
        let downhill = (own_bed - neighbor_bed) as f32;
        flow_x += dx as f32 * downhill;
        flow_z += dz as f32 * downhill;
    }
    let length_sq = flow_x * flow_x + flow_z * flow_z;
    if length_sq > 0.01 {
        let magnitude = length_sq.sqrt();
        let inv_len = magnitude.recip();
        let speed = (0.20 + magnitude * 0.075).clamp(0.20, 1.0);
        [flow_x * inv_len, flow_z * inv_len, speed]
    } else {
        [0.0, 0.0, 0.14]
    }
}

// ------------------------------------------------------------
// WATER
// ------------------------------------------------------------
fn append_water(
    seed: u64,
    coord: ChunkCoord,
    padded: &[u8],
    out: &mut Vec<Vertex>,
    y_begin: usize,
    y_end: usize,
) {
    for z in 0..CHUNK_SIZE {
        let pz = (PAD + z) as i32;
        let zf = z as f32;
        let z1 = zf + 1.0;
        for x in 0..CHUNK_SIZE {
            let px = (PAD + x) as i32;
            let xf = x as f32;
            let x1 = xf + 1.0;
            for y in y_begin..y_end {
                let yi = y as i32;
                if padded_block(padded, px, yi, pz) != WATER { continue; }
                let y0 = index_to_y(y) as f32;
                let y1 = y0 + 1.0;

                if padded_block(padded, px, yi + 1, pz) == AIR {
                    push_water_quad(out, coord,
                        [[xf, y1, z1], [x1, y1, z1], [x1, y1, zf], [xf, y1, zf]],
                        [0.0, 1.0, 0.0], water_flow(seed, coord, padded, px, pz, yi));
                }
                if padded_block(padded, px, yi, pz + 1) == AIR {
                    push_water_quad(out, coord,
                        [[xf, y0, z1], [x1, y0, z1], [x1, y1, z1], [xf, y1, z1]],
                        [0.0, 0.0, 1.0], [0.0, 0.0, 0.86]);
                }
                if padded_block(padded, px - 1, yi, pz) == AIR {
                    push_water_quad(out, coord,
                        [[xf, y0, zf], [xf, y0, z1], [xf, y1, z1], [xf, y1, zf]],
                        [-1.0, 0.0, 0.0], [0.0, 0.0, 0.86]);
                }
                if padded_block(padded, px + 1, yi, pz) == AIR {
                    push_water_quad(out, coord,
                        [[x1, y0, z1], [x1, y0, zf], [x1, y1, zf], [x1, y1, z1]],
                        [1.0, 0.0, 0.0], [0.0, 0.0, 0.86]);
                }
                if padded_block(padded, px, yi, pz - 1) == AIR {
                    push_water_quad(out, coord,
                        [[x1, y0, zf], [xf, y0, zf], [xf, y1, zf], [x1, y1, zf]],
                        [0.0, 0.0, -1.0], [0.0, 0.0, 0.86]);
                }
            }
        }
    }
}

// ------------------------------------------------------------
// GRASS BLADES
// ------------------------------------------------------------
#[inline]
fn append_blade(
    out: &mut Vec<Vertex>,
    coord: ChunkCoord,
    points: [[f32; 3]; 3],
    color: [u8; 3],
) {
    let a = [
        points[1][0] - points[0][0],
        points[1][1] - points[0][1],
        points[1][2] - points[0][2],
    ];
    let b = [
        points[2][0] - points[0][0],
        points[2][1] - points[0][1],
        points[2][2] - points[0][2],
    ];
    let mut n = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let inv = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).max(1.0e-12).sqrt().recip();
    n[0] *= inv; n[1] *= inv; n[2] *= inv;

    let base_x = (coord.x as i64 * CHUNK_SIZE as i64).rem_euclid(256) as f32;
    for i in [0_usize, 1, 2] {
        let p = points[i];
        out.push(Vertex::new(p, n, color, [base_x + p[0], p[1]], MAT_GRASS_BLADE, 255));
    }
    let back = [-n[0], -n[1], -n[2]];
    for i in [2_usize, 1, 0] {
        let p = points[i];
        out.push(Vertex::new(p, back, color, [base_x + p[0], p[1]], MAT_GRASS_BLADE, 255));
    }
}

fn append_grass(
    seed: u64,
    coord: ChunkCoord,
    padded: &[u8],
    out: &mut Vec<Vertex>,
    y_begin: usize,
    y_end: usize,
) {
    for z in 0..CHUNK_SIZE {
        let pz = (PAD + z) as i32;
        let zf = z as f32;
        for x in 0..CHUNK_SIZE {
            let px = (PAD + x) as i32;
            let xf = x as f32;
            let gx = coord.x as i64 * CHUNK_SIZE as i64 + x as i64;
            let gz = coord.z as i64 * CHUNK_SIZE as i64 + z as i64;

            for y in (y_begin..y_end).rev() {
                let yi = y as i32;
                let id = padded_block(padded, px, yi, pz);
                if id == AIR || id == WATER { continue; }
                if id != GRASS || padded_block(padded, px, yi + 1, pz) != AIR {
                    break;
                }

                let wy = index_to_y(y) as f32;
                let h = coord_hash(seed ^ 0xD1B5_4A35, gx, yi, gz);
                if h % 5 == 0 {
                    let mut state = h;
                    for blade in 0..3 {
                        state = hash(state.wrapping_add(0x9E37_79B9));
                        let angle = state as f32
                            * (std::f32::consts::TAU / u64::MAX as f32)
                            + blade as f32 * 2.094_395;
                        let dx = angle.cos();
                        let dz = angle.sin();
                        let height = 0.38 + ((state >> 8) & 255) as f32 / 255.0 * 0.27;
                        let width = 0.035 + ((state >> 17) & 31) as f32 / 31.0 * 0.035;
                        let side_x = -dz * width;
                        let side_z = dx * width;
                        let base = [xf + 0.5, wy + 1.004, zf + 0.5];
                        let left = [base[0] - side_x, base[1], base[2] - side_z];
                        let right = [base[0] + side_x, base[1], base[2] + side_z];
                        let tip = [
                            base[0] + dx * height * 0.16,
                            base[1] + height,
                            base[2] + dz * height * 0.16,
                        ];
                        let color = match blade {
                            0 => [225, 255, 207],
                            1 => [192, 241, 166],
                            _ => [209, 250, 183],
                        };
                        append_blade(out, coord, [left, tip, right], color);
                    }
                }
                break;
            }
        }
    }
}

// ------------------------------------------------------------
// BUILD ONE CHUNK — 8 independently culled vertical sections
// ------------------------------------------------------------
pub(super) fn build_chunk(
    seed: u64,
    coord: ChunkCoord,
    padded: &[u8],
) -> ChunkMesh {
    let mut vertices = Vec::with_capacity(24_000);
    let mut sections = Vec::with_capacity(SECTIONS_PER_CHUNK);

    for s in 0..SECTIONS_PER_CHUNK {
        let y_begin = s * SECTION_HEIGHT;
        let y_end = y_begin + SECTION_HEIGHT;

        let opaque_first = vertices.len() as i32;
        append_opaque(seed, coord, padded, &mut vertices, y_begin, y_end);
        let opaque = DrawRange {
            first: opaque_first,
            count: vertices.len() as i32 - opaque_first,
        };

        let grass_first = vertices.len() as i32;
        append_grass(seed, coord, padded, &mut vertices, y_begin, y_end);
        let grass = DrawRange {
            first: grass_first,
            count: vertices.len() as i32 - grass_first,
        };

        let water_first = vertices.len() as i32;
        append_water(seed, coord, padded, &mut vertices, y_begin, y_end);
        let water = DrawRange {
            first: water_first,
            count: vertices.len() as i32 - water_first,
        };

        let center_y = index_to_y(y_begin) as f32 + SECTION_HEIGHT as f32 * 0.5;
        sections.push(MeshSection {
            bounds: Aabb::new(
                Vec3::new(8.0, center_y, 8.0),
                Vec3::new(8.0, SECTION_HEIGHT as f32 * 0.5, 8.0),
            ),
            opaque,
            grass,
            water,
        });
    }

    ChunkMesh { coord, vertices, sections }
}
