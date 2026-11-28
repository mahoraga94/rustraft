use std::f32::consts::TAU;

// ============================================================
// MATERIAL LAYERS
// Keep these IDs stable: the world generator / mesher stores them in
// block data and the shader samples them as texture-array layer indices.
// ============================================================

pub const MAT_GRASS_TOP: u8 = 0;
pub const MAT_GRASS_SIDE: u8 = 1;
pub const MAT_DIRT: u8 = 2;
pub const MAT_MUD: u8 = 3;
pub const MAT_STONE: u8 = 4;
pub const MAT_GRANITE: u8 = 5;
pub const MAT_BASALT: u8 = 6;
pub const MAT_GRAVEL: u8 = 7;
pub const MAT_SAND: u8 = 8;
pub const MAT_BARK: u8 = 9;
pub const MAT_WOOD_END: u8 = 10;
pub const MAT_LEAVES: u8 = 11;
pub const MAT_GRASS_BLADE: u8 = 12;
pub const MAT_MOSSY_STONE: u8 = 13;
pub const MAT_CRYSTAL: u8 = 14;
pub const MAT_WATER: u8 = 15;
pub const MAT_SNOW: u8 = 16;
pub const MAT_CLAY: u8 = 17;
pub const MAT_SANDSTONE: u8 = 18;
pub const MAT_RED_SAND: u8 = 19;
pub const MAT_RED_SANDSTONE: u8 = 20;
pub const MAT_TERRACOTTA: u8 = 21;
pub const MAT_ORANGE_TERRACOTTA: u8 = 22;
pub const MAT_DEEPSLATE: u8 = 23;
pub const MAT_TUFF: u8 = 24;
pub const MAT_ANDESITE: u8 = 25;
pub const MAT_DIORITE: u8 = 26;
pub const MAT_OBSIDIAN: u8 = 27;
pub const MAT_MAGMA: u8 = 28;
pub const MAT_ICE: u8 = 29;
pub const MAT_PACKED_ICE: u8 = 30;
pub const MAT_PODZOL_TOP: u8 = 31;
pub const MAT_PODZOL_SIDE: u8 = 32;
pub const MAT_MYCELIUM_TOP: u8 = 33;
pub const MAT_MYCELIUM_SIDE: u8 = 34;
pub const MAT_CALCITE: u8 = 35;
pub const MAT_SLATE: u8 = 36;
pub const MAT_UMBER: u8 = 37;
pub const MAT_PRISMARINE: u8 = 38;

// ============================================================
// TEXTURE CONFIGURATION
// 64x64 gives four times the texel area of the old 32x32 tiles while
// keeping the whole 39-layer set comfortably below 2 MiB on the CPU.
// ============================================================

const SIZE: usize = 64;
const AREA: usize = SIZE * SIZE;
const MATERIALS: usize = 39;
const MAX_MIP: i32 = 6; // 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1

// These are deliberately restrained. The old values embossed every tiny
// colour variation and made otherwise-flat materials look like crumpled foil.
const NORMAL_STRENGTH: [f32; MATERIALS] = [
    3.2, 2.8, 3.0, 2.0, 3.8, 2.8, 3.6, 3.4, 1.8, 4.2, 2.8, 2.6, 2.4,
    3.0, 3.8, 0.65, 1.4, 2.2, 2.8, 1.8, 2.8, 2.2, 2.2, 4.0, 3.2, 2.4,
    2.2, 2.0, 2.8, 0.7, 1.0, 2.8, 2.4, 1.8, 1.8, 1.6, 3.6, 2.8, 2.8,
];

pub struct TextureSet {
    albedo: u32,
    normal: u32,
}

type Rgb = [u8; 3];

// ============================================================
// DETERMINISTIC, TILEABLE PRIMITIVES
// ============================================================

#[inline(always)]
fn hash(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

#[inline(always)]
fn hash2(seed: u32, x: i32, y: i32) -> u32 {
    hash(
        seed ^ (x as u32).wrapping_mul(0x9E37_79B9)
            ^ (y as u32).wrapping_mul(0x85EB_CA6B),
    )
}

#[inline(always)]
fn unit01(h: u32) -> f32 {
    (h >> 8) as f32 * (1.0 / 16_777_215.0)
}

#[inline(always)]
fn byte(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline(always)]
fn smooth01(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[inline(always)]
fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    smooth01((x - e0) / (e1 - e0))
}

#[inline(always)]
fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    [
        byte(lerp(a[0] as f32, b[0] as f32, t)),
        byte(lerp(a[1] as f32, b[1] as f32, t)),
        byte(lerp(a[2] as f32, b[2] as f32, t)),
    ]
}

#[inline(always)]
fn shade(c: Rgb, amount: f32) -> Rgb {
    [
        byte(c[0] as f32 * amount),
        byte(c[1] as f32 * amount),
        byte(c[2] as f32 * amount),
    ]
}

#[inline(always)]
fn add_rgb(c: Rgb, r: i32, g: i32, b: i32) -> Rgb {
    [
        (c[0] as i32 + r).clamp(0, 255) as u8,
        (c[1] as i32 + g).clamp(0, 255) as u8,
        (c[2] as i32 + b).clamp(0, 255) as u8,
    ]
}

// 4x4 ordered dither. It prevents smooth gradients from becoming banded,
// but the palette remains intentionally limited and pixel-art readable.
#[inline(always)]
fn bayer4(x: i32, y: i32) -> f32 {
    const B: [u8; 16] = [
        0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5,
    ];
    B[((y & 3) as usize) * 4 + (x & 3) as usize] as f32 * (1.0 / 16.0)
}

// Periodic value noise: samples at x=0 and x=SIZE meet exactly at the seam.
#[inline]
fn noise(x: i32, y: i32, cells: i32, seed: u32) -> f32 {
    let scale = cells as f32 / SIZE as f32;
    let fx = x as f32 * scale;
    let fy = y as f32 * scale;
    let ix = fx.floor() as i32;
    let iy = fy.floor() as i32;
    let tx = smooth01(fx - ix as f32);
    let ty = smooth01(fy - iy as f32);

    let x0 = ix.rem_euclid(cells);
    let y0 = iy.rem_euclid(cells);
    let x1 = (ix + 1).rem_euclid(cells);
    let y1 = (iy + 1).rem_euclid(cells);

    let a = unit01(hash2(seed, x0, y0));
    let b = unit01(hash2(seed, x1, y0));
    let c = unit01(hash2(seed, x0, y1));
    let d = unit01(hash2(seed, x1, y1));
    lerp(lerp(a, b, tx), lerp(c, d, tx), ty)
}

#[derive(Clone, Copy)]
struct Voro {
    f1: f32,
    f2: f32,
    hash: u32,
}

// Periodic cellular field. f2-f1 gives clean cell borders, while f1 gives
// distance from a cell's feature point. Nine neighbours are enough here.
#[inline]
fn voro(x: i32, y: i32, cells: i32, seed: u32) -> Voro {
    let scale = cells as f32 / SIZE as f32;
    let fx = x as f32 * scale;
    let fy = y as f32 * scale;
    let ix = fx.floor() as i32;
    let iy = fy.floor() as i32;
    let mut f1 = f32::MAX;
    let mut f2 = f32::MAX;
    let mut nearest_hash = 0;

    for oy in -1..=1 {
        for ox in -1..=1 {
            let cx = ix + ox;
            let cy = iy + oy;
            let h = hash2(seed, cx.rem_euclid(cells), cy.rem_euclid(cells));
            let jx = unit01(h) * 0.72 + 0.14;
            let jy = unit01(h.rotate_left(13).wrapping_mul(0x9E37_79B9)) * 0.72 + 0.14;
            let dx = fx - (cx as f32 + jx);
            let dy = fy - (cy as f32 + jy);
            let d2 = dx * dx + dy * dy;
            if d2 < f1 {
                f2 = f1;
                f1 = d2;
                nearest_hash = h;
            } else if d2 < f2 {
                f2 = d2;
            }
        }
    }

    Voro {
        f1: f1.sqrt(),
        f2: f2.sqrt(),
        hash: nearest_hash,
    }
}

#[inline]
fn palette(x: i32, y: i32, t: f32, colors: &[Rgb]) -> Rgb {
    if colors.len() == 1 {
        return colors[0];
    }
    let p = t.clamp(0.0, 1.0) * (colors.len() - 1) as f32;
    let lo = p.floor() as usize;
    let hi = (lo + 1).min(colors.len() - 1);
    if p - lo as f32 > bayer4(x, y) {
        colors[hi]
    } else {
        colors[lo]
    }
}

#[inline(always)]
fn luminance(c: Rgb) -> f32 {
    (c[0] as f32 * 0.2126 + c[1] as f32 * 0.7152 + c[2] as f32 * 0.0722) / 255.0
}

// ============================================================
// MATERIAL PALETTES
// ============================================================

const GRASS: [Rgb; 6] = [
    [31, 79, 30], [43, 105, 35], [58, 132, 43],
    [79, 158, 57], [111, 184, 73], [151, 205, 94],
];
const DIRT: [Rgb; 5] = [
    [58, 37, 23], [83, 54, 32], [109, 75, 43], [133, 96, 59], [154, 118, 78],
];
const STONE: [Rgb; 6] = [
    [57, 62, 72], [75, 81, 94], [96, 103, 117],
    [119, 127, 141], [145, 152, 166], [174, 181, 193],
];
const SAND: [Rgb; 5] = [
    [184, 150, 89], [211, 179, 112], [230, 202, 139],
    [244, 222, 166], [255, 240, 195],
];
const WATER: [Rgb; 5] = [
    [17, 55, 105], [25, 83, 139], [39, 119, 174],
    [76, 159, 204], [133, 205, 231],
];
const SNOW: [Rgb; 5] = [
    [177, 198, 223], [205, 220, 237], [226, 237, 248],
    [243, 248, 253], [255, 255, 255],
];
const LEAF: [Rgb; 5] = [
    [22, 58, 24], [35, 86, 31], [52, 119, 42], [76, 151, 55], [117, 183, 76],
];
const ICE: [Rgb; 5] = [
    [139, 187, 220], [174, 211, 237], [205, 230, 247],
    [229, 244, 253], [250, 255, 255],
];
const CRYSTAL: [Rgb; 5] = [
    [27, 78, 142], [43, 125, 190], [76, 170, 220],
    [139, 210, 242], [224, 250, 255],
];
const OBSIDIAN: [Rgb; 5] = [
    [12, 10, 25], [25, 19, 48], [44, 31, 77], [72, 50, 119], [118, 91, 174],
];

// ============================================================
// MATERIAL SAMPLER
// Each block family has its own visual language: organic streaks, grains,
// strata, crystal facets, glass fractures, or fluid wave bands. This is not
// one noise function with a different tint for every block.
// ============================================================

fn sample_material(id: u8, px: i32, py: i32) -> (Rgb, f32, f32) {
    let seed = 0x5255_5354_u32 ^ (id as u32).wrapping_mul(0xA511_E9B3);

    let broad = noise(px, py, 5, seed ^ 0x1021);
    let medium = noise(px, py, 13, seed ^ 0x2043);
    let fine = noise(px, py, 31, seed ^ 0x4087);
    let grain = unit01(hash2(seed ^ 0xB529, px, py));
    let cloud = broad * 0.52 + medium * 0.31 + fine * 0.17;
    let color: Rgb;
    let roughness: f32;

    match id {
        // Grass: broad living patches, fine blades, occasional tiny flowers.
        MAT_GRASS_TOP => {
            let patch = noise(px, py, 7, seed ^ 0xA11CE);
            let blade_warp = noise(px, py, 12, seed ^ 0xB1ADE);
            let blade_phase = (px as f32 * TAU * 9.0 / SIZE as f32
                + py as f32 * TAU * 4.0 / SIZE as f32
                + blade_warp * 2.8)
                .sin();
            let mut c = palette(px, py, cloud * 0.62 + patch * 0.38, &GRASS);
            if blade_phase > 0.78 && fine > 0.34 {
                c = mix(c, [119, 180, 65], 0.55);
            } else if blade_phase < -0.90 {
                c = shade(c, 0.72);
            }
            if patch < 0.22 && medium > 0.56 {
                c = mix(c, [26, 67, 29], 0.58);
            }
            // Small, sparse flowers; each 8x8 cell gets a stable flower type.
            let cx = px.div_euclid(8);
            let cy = py.div_euclid(8);
            let lx = px.rem_euclid(8);
            let ly = py.rem_euclid(8);
            let fh = hash2(seed ^ 0xFACE, cx, cy);
            if fh % 19 == 0 && (lx == 3 || lx == 4) && (ly == 3 || ly == 4) {
                c = match (fh >> 8) % 4 {
                    0 => [246, 207, 66],
                    1 => [250, 247, 232],
                    2 => [214, 130, 228],
                    _ => [246, 126, 133],
                };
            }
            color = c;
            roughness = 0.94;
        }

        // Grass side: unmistakable thin green turf cap above exposed soil.
        MAT_GRASS_SIDE => {
            let edge = noise(px, 0, 11, seed ^ 0xC0FFEE);
            let fringe = 0.155 + edge * 0.105;
            let v = py as f32 / SIZE as f32;
            if v < fringe {
                let mut c = palette(px, py, cloud * 0.55 + medium * 0.45, &GRASS);
                if v > fringe - 0.035 && grain > 0.55 {
                    c = [31, 79, 29];
                }
                color = c;
            } else {
                let mut c = palette(px, py, cloud, &DIRT);
                let pebble = voro(px, py, 17, seed ^ 0xDEAD);
                if pebble.f1 < 0.18 && pebble.hash % 3 == 0 {
                    c = [137, 119, 93];
                }
                if medium > 0.88 && grain < 0.5 {
                    c = [48, 35, 23];
                }
                color = c;
            }
            roughness = 0.96;
        }

        // Dirt: chunky earth, embedded stones and dark organic particles.
        MAT_DIRT => {
            let mut c = palette(px, py, cloud, &DIRT);
            let stone = voro(px, py, 19, seed ^ 0xDEAD);
            if stone.f1 < 0.20 && stone.hash % 3 != 0 {
                c = match (stone.hash >> 5) % 3 {
                    0 => [111, 105, 91],
                    1 => [143, 128, 105],
                    _ => [84, 82, 73],
                };
            }
            if broad < 0.20 && medium > 0.48 {
                c = shade(c, 0.56);
            }
            if grain > 0.986 {
                c = [194, 160, 112];
            }
            color = c;
            roughness = 0.98;
        }

        // Mud: dark saturated soil, polygonal drying plates and wet glints.
        MAT_MUD => {
            const P: [Rgb; 5] = [
                [31, 25, 22], [48, 37, 30], [68, 52, 40],
                [91, 70, 51], [113, 90, 66],
            ];
            let cell = voro(px, py, 7, seed ^ 0xC1A7);
            let edge = cell.f2 - cell.f1;
            let mut c = palette(px, py, cloud, &P);
            if edge < 0.045 {
                c = [22, 18, 16];
            } else if cell.f1 < 0.22 && cell.hash % 4 == 0 {
                c = [89, 69, 49];
            }
            let wet = noise(px, py, 9, seed ^ 0x5E7);
            if wet > 0.83 && grain > 0.48 && edge > 0.06 {
                c = [145, 119, 88];
            }
            color = c;
            roughness = 0.67;
        }

        // Stone: large fractured rock plates, not generic grey noise.
        MAT_STONE => {
            let cell = voro(px, py, 5, seed ^ 0x570E);
            let edge = cell.f2 - cell.f1;
            let mut c = palette(px, py, cloud * 0.75 + unit01(cell.hash) * 0.25, &STONE);
            if edge < 0.034 {
                c = [39, 44, 54];
            } else if edge < 0.065 && fine > 0.45 {
                c = [69, 75, 87];
            }
            if grain > 0.985 {
                c = [192, 198, 207];
            }
            if broad > 0.82 && medium > 0.56 {
                c = mix(c, [115, 128, 105], 0.22);
            }
            color = c;
            roughness = 0.90;
        }

        // Granite: coarse pink feldspar and dark mica grains.
        MAT_GRANITE => {
            const P: [Rgb; 5] = [
                [91, 76, 76], [119, 101, 99], [149, 128, 124],
                [177, 155, 148], [202, 181, 173],
            ];
            let mineral = voro(px, py, 22, seed ^ 0x6A4E);
            let mut c = palette(px, py, cloud, &P);
            if mineral.f1 < 0.24 {
                c = match mineral.hash % 5 {
                    0 => [224, 204, 196],
                    1 => [54, 47, 54],
                    2 => [190, 140, 133],
                    3 => [164, 174, 177],
                    _ => [231, 216, 203],
                };
            }
            if grain > 0.995 {
                c = [255, 246, 229];
            }
            color = c;
            roughness = 0.84;
        }

        // Basalt: dark volcanic rock with distinctive vertical column joints.
        MAT_BASALT => {
            const P: [Rgb; 4] = [[25, 30, 42], [39, 47, 62], [57, 67, 84], [79, 92, 111]];
            let warped_x = px as f32 + (noise(px, py, 4, seed ^ 0xC01) - 0.5) * 7.0;
            let column = (warped_x * TAU * 8.0 / SIZE as f32).sin().abs();
            let mut c = palette(px, py, cloud, &P);
            if column < 0.13 {
                c = [17, 21, 31];
            } else if column > 0.86 {
                c = [91, 105, 124];
            }
            let pore = voro(px, py, 25, seed ^ 0xF00D);
            if pore.f1 < 0.11 && pore.hash % 4 == 0 {
                c = [12, 16, 24];
            }
            color = c;
            roughness = 0.96;
        }

        // Gravel: separate rounded pebbles with dark gaps and individual tones.
        MAT_GRAVEL => {
            let stone = voro(px, py, 15, seed ^ 0x6A7E);
            let edge = stone.f2 - stone.f1;
            let base = match stone.hash % 7 {
                0 => [77, 79, 78],
                1 => [112, 105, 94],
                2 => [145, 132, 113],
                3 => [165, 158, 145],
                4 => [91, 101, 111],
                5 => [126, 119, 111],
                _ => [188, 177, 153],
            };
            let dome = (1.0 - stone.f1 * 1.45).clamp(0.0, 1.0);
            let mut c = shade(base, 0.63 + dome * 0.55);
            if edge < 0.055 {
                c = [39, 37, 34];
            }
            if dome > 0.68 && grain > 0.82 {
                c = [211, 202, 181];
            }
            color = c;
            roughness = 0.98;
        }

        // Sand: wind-made shallow ripples, warm grains and tiny shell pieces.
        MAT_SAND => {
            let warp = noise(px, py, 4, seed ^ 0x5A5A);
            let ridge = (py as f32 * TAU * 8.0 / SIZE as f32
                + warp * 4.2
                + (px as f32 * TAU * 2.0 / SIZE as f32).sin())
                .sin()
                * 0.5
                + 0.5;
            let mut c = palette(px, py, cloud * 0.43 + ridge * 0.57, &SAND);
            if ridge > 0.91 {
                c = [255, 244, 207];
            } else if ridge < 0.10 {
                c = [171, 137, 79];
            }
            if grain > 0.989 && medium > 0.45 {
                c = [255, 250, 230];
            }
            color = c;
            roughness = 0.96;
        }

        // Bark: long vertical furrows, warm ridges and occasional knots.
        MAT_BARK => {
            const P: [Rgb; 5] = [
                [34, 21, 13], [58, 36, 20], [83, 53, 29],
                [111, 75, 42], [143, 101, 59],
            ];
            let warp = noise(px, py, 5, seed ^ 0xB0B);
            let xline = px as f32
                + (warp - 0.5) * 8.0
                + (py as f32 * TAU * 3.0 / SIZE as f32).sin() * 2.0;
            let groove = (xline * TAU * 9.0 / SIZE as f32).sin();
            let mut c = palette(px, py, cloud * 0.38 + (groove * 0.5 + 0.5) * 0.62, &P);
            if groove < -0.91 {
                c = [24, 15, 9];
            } else if groove > 0.90 {
                c = [166, 119, 68];
            }
            let knot = voro(px, py, 3, seed ^ 0xA07);
            if knot.f1 < 0.12 && knot.hash % 5 == 0 {
                c = [37, 22, 12];
            }
            color = c;
            roughness = 0.96;
        }

        // Wood end: concentric growth rings, central pith, radial cracks.
        MAT_WOOD_END => {
            let dx = (px as f32 - 31.5) / 32.0;
            let dy = (py as f32 - 31.5) / 32.0;
            let radius = (dx * dx + dy * dy).sqrt();
            let warp = (noise(px, py, 4, seed ^ 0xE11E) - 0.5) * 0.055;
            let ring_wave = ((radius + warp) * 24.0).sin();
            let ring = if ring_wave > 0.24 { 1.0 } else { 0.72 };
            let heart = smooth(0.08, 0.92, radius);
            let mut c = [
                byte(lerp(105.0, 190.0, heart) * ring),
                byte(lerp(64.0, 139.0, heart) * ring),
                byte(lerp(35.0, 82.0, heart) * ring),
            ];
            if radius < 0.075 {
                c = [48, 29, 17];
            }
            let angle = dy.atan2(dx);
            let crack = (angle * 5.0).sin().abs();
            if crack < 0.045 && radius > 0.16 && radius < 0.91 {
                c = [49, 29, 16];
            }
            if radius > 0.91 {
                c = [53, 34, 22];
            }
            color = c;
            roughness = 0.86;
        }

        // Leaves: overlapping small leaf cells, dark gaps and vein glints.
        MAT_LEAVES => {
            let leaf = voro(px, py, 11, seed ^ 0x1EAF);
            let edge = leaf.f2 - leaf.f1;
            let mut c = if edge < 0.052 {
                [14, 39, 19]
            } else {
                match leaf.hash % 6 {
                    0 => [28, 75, 29],
                    1 => [38, 100, 34],
                    2 => [52, 128, 43],
                    3 => [72, 151, 53],
                    4 => [94, 171, 65],
                    _ => [119, 184, 78],
                }
            };
            if edge > 0.08 && leaf.f1 < 0.14 {
                c = mix(c, [153, 207, 100], 0.55);
            }
            if leaf.hash % 23 == 0 && edge > 0.06 {
                c = [190, 142, 49];
            }
            if grain > 0.992 && edge > 0.05 {
                c = [194, 225, 127];
            }
            color = c;
            roughness = 0.96;
        }

        // Grass blade: a single stylized blade with central rib and dark rim.
        MAT_GRASS_BLADE => {
            let v = py as f32 / (SIZE - 1) as f32;
            let center = 31.5 + (noise(0, py, 5, seed ^ 0xB1ADE) - 0.5) * 10.0;
            let distance = (px as f32 - center).abs() / 32.0;
            let mut c = palette(px, py, 0.12 + v * 0.72 + medium * 0.16, &GRASS);
            if distance > 0.38 {
                c = shade(c, 0.62);
            } else if distance < 0.055 {
                c = add_rgb(c, 25, 43, 17);
            }
            if py < 5 && distance < 0.18 {
                c = [161, 213, 99];
            }
            color = c;
            roughness = 0.91;
        }

        // Mossy stone: fractured stone with moss concentrated in seams/pockets.
        MAT_MOSSY_STONE => {
            let cell = voro(px, py, 6, seed ^ 0x570E);
            let edge = cell.f2 - cell.f1;
            let moss = noise(px, py, 7, seed ^ 0x30FE);
            let mut c = palette(px, py, cloud, &STONE);
            if edge < 0.035 {
                c = [39, 45, 50];
            }
            if moss > 0.54 && (edge < 0.12 || cell.f1 < 0.25) {
                c = palette(px, py, medium, &[[31, 75, 34], [48, 103, 43], [75, 137, 59]]);
            }
            if moss > 0.82 && grain > 0.70 {
                c = [135, 174, 85];
            }
            color = c;
            roughness = 0.93;
        }

        // Crystal: big translucent-looking blue facets with bright bevels.
        MAT_CRYSTAL => {
            let facet = voro(px, py, 6, seed ^ 0xC7A5);
            let edge = facet.f2 - facet.f1;
            let mut c = palette(px, py, unit01(facet.hash) * 0.76 + cloud * 0.24, &CRYSTAL);
            if edge < 0.047 {
                c = [205, 244, 255];
            } else if edge < 0.09 {
                c = [119, 204, 243];
            }
            if edge > 0.20 && facet.f1 > 0.30 {
                c = shade(c, 0.68);
            }
            if grain > 0.991 {
                c = [255, 255, 255];
            }
            color = c;
            roughness = 0.13;
        }

        // Water: blue horizontal wave bands, deep troughs and sharp glints.
        MAT_WATER => {
            let warp = noise(px, py, 5, seed ^ 0x3EA);
            let wave = ((py as f32 * TAU * 9.0 / SIZE as f32
                + warp * 4.2
                + (px as f32 * TAU * 2.0 / SIZE as f32).sin())
                .sin()
                * 0.5
                + 0.5);
            let mut c = palette(px, py, wave * 0.74 + medium * 0.26, &WATER);
            if wave > 0.91 && grain > 0.38 {
                c = [192, 232, 250];
            } else if wave < 0.09 {
                c = [12, 43, 89];
            }
            if grain > 0.992 {
                c = [247, 255, 255];
            }
            color = c;
            roughness = 0.10;
        }

        // Snow: soft white drifts with cool blue shadow pockets and sparkles.
        MAT_SNOW => {
            let drift = noise(px, py, 5, seed ^ 0x5A0F);
            let mut c = palette(px, py, 0.58 + cloud * 0.24 + drift * 0.18, &SNOW);
            if drift < 0.24 && medium < 0.62 {
                c = mix(c, [163, 187, 218], 0.52);
            }
            if grain > 0.991 {
                c = [255, 255, 255];
            }
            color = c;
            roughness = 0.88;
        }

        // Clay: compact pale sediment with small dry polygon seams.
        MAT_CLAY => {
            const P: [Rgb; 5] = [
                [139, 157, 177], [163, 181, 201], [188, 204, 221],
                [211, 224, 237], [232, 240, 247],
            ];
            let crack = voro(px, py, 9, seed ^ 0xC1A7);
            let edge = crack.f2 - crack.f1;
            let mut c = palette(px, py, cloud, &P);
            if edge < 0.026 {
                c = [116, 137, 159];
            }
            if grain > 0.992 {
                c = [250, 253, 255];
            }
            color = c;
            roughness = 0.78;
        }

        // Sandstone: visible stacked sediment bands with granular faces.
        MAT_SANDSTONE => {
            let warp = noise(px, py, 4, seed ^ 0x57A7A);
            let yy = py as f32 + (warp - 0.5) * 3.8;
            let phase = (yy * 9.0 / SIZE as f32).rem_euclid(1.0);
            let band = if phase < 0.27 { 0.86 } else if phase < 0.34 { 0.30 } else if phase < 0.72 { 0.62 } else { 0.48 };
            let mut c = palette(px, py, band * 0.66 + cloud * 0.34, &SAND);
            if phase < 0.045 {
                c = [145, 112, 68];
            }
            if grain > 0.989 {
                c = [255, 238, 194];
            }
            color = c;
            roughness = 0.94;
        }

        // Red sand: warm desert dune ripples.
        MAT_RED_SAND => {
            const P: [Rgb; 5] = [
                [151, 74, 43], [180, 94, 54], [207, 119, 72],
                [229, 151, 98], [247, 185, 128],
            ];
            let warp = noise(px, py, 4, seed ^ 0x5A5A);
            let wave = ((py as f32 * TAU * 8.0 / SIZE as f32 + warp * 4.0).sin() * 0.5 + 0.5);
            let mut c = palette(px, py, cloud * 0.40 + wave * 0.60, &P);
            if wave > 0.92 {
                c = [255, 207, 151];
            }
            if grain > 0.992 {
                c = [111, 55, 33];
            }
            color = c;
            roughness = 0.95;
        }

        // Red sandstone: stronger red layers and dark mineral seams.
        MAT_RED_SANDSTONE => {
            const P: [Rgb; 5] = [
                [145, 65, 39], [176, 87, 49], [204, 112, 65],
                [228, 143, 89], [246, 177, 117],
            ];
            let warp = noise(px, py, 4, seed ^ 0x57A7A);
            let phase = ((py as f32 + (warp - 0.5) * 4.0) * 9.0 / SIZE as f32).rem_euclid(1.0);
            let band = if phase < 0.12 { 0.30 } else if phase < 0.48 { 0.80 } else { 0.56 };
            let mut c = palette(px, py, band * 0.70 + cloud * 0.30, &P);
            if phase < 1.15 {
                c = [119, 53, 35];
            }
            if grain > 0.99 {
                c = [255, 202, 151];
            }
            color = c;
            roughness = 0.93;
        }

        // Terracotta: baked clay with faint flowing pigment streaks.
        MAT_TERRACOTTA => {
            const P: [Rgb; 5] = [
                [139, 86, 64], [166, 105, 78], [191, 127, 96],
                [216, 151, 117], [237, 178, 143],
            ];
            let streak = noise(px, 0, 13, seed ^ 0x7E22);
            let t = cloud * 0.72 + streak * 0.28;
            let mut c = palette(px, py, t, &P);
            if streak < 0.18 && grain > 0.35 {
                c = [119, 70, 53];
            }
            if grain > 0.992 {
                c = [247, 207, 177];
            }
            color = c;
            roughness = 0.90;
        }

        // Orange terracotta: a clearly hotter orange-red clay variant.
        MAT_ORANGE_TERRACOTTA => {
            const P: [Rgb; 5] = [
                [174, 78, 31], [205, 100, 39], [231, 126, 51],
                [247, 157, 75], [255, 190, 112],
            ];
            let streak = noise(px, 0, 12, seed ^ 0x7E22);
            let mut c = palette(px, py, cloud * 0.70 + streak * 0.30, &P);
            if streak < 0.17 && grain > 0.32 {
                c = [145, 62, 27];
            }
            if grain > 0.99 {
                c = [255, 217, 151];
            }
            color = c;
            roughness = 0.89;
        }

        // Deepslate: very dark blue-grey plates with thin angular seams.
        MAT_DEEPSLATE => {
            const P: [Rgb; 5] = [
                [25, 29, 40], [39, 45, 59], [56, 64, 81],
                [76, 86, 105], [99, 110, 130],
            ];
            let cell = voro(px, py, 6, seed ^ 0xDEE9);
            let edge = cell.f2 - cell.f1;
            let mut c = palette(px, py, cloud, &P);
            if edge < 0.033 {
                c = [13, 17, 26];
            } else if edge < 0.07 && fine > 0.45 {
                c = [33, 40, 54];
            }
            if grain > 0.993 {
                c = [147, 157, 174];
            }
            color = c;
            roughness = 0.95;
        }

        // Tuff: muted volcanic ash, porous flecks and soft mottling.
        MAT_TUFF => {
            const P: [Rgb; 5] = [
                [76, 87, 75], [97, 110, 93], [120, 134, 113],
                [145, 157, 132], [169, 179, 151],
            ];
            let pit = voro(px, py, 20, seed ^ 0x7177);
            let mut c = palette(px, py, cloud, &P);
            if pit.f1 < 0.18 && pit.hash % 3 == 0 {
                c = [57, 69, 60];
            }
            if pit.f1 < 0.13 && pit.hash % 5 == 1 {
                c = [190, 187, 156];
            }
            color = c;
            roughness = 0.97;
        }

        // Andesite: medium-grey fine-grained volcanic rock.
        MAT_ANDESITE => {
            const P: [Rgb; 5] = [
                [105, 111, 117], [128, 135, 140], [151, 157, 162],
                [174, 179, 183], [197, 200, 203],
            ];
            let mineral = voro(px, py, 26, seed ^ 0xADEC);
            let mut c = palette(px, py, cloud, &P);
            if mineral.f1 < 0.18 {
                c = if mineral.hash & 1 == 0 { [83, 91, 99] } else { [218, 220, 220] };
            }
            color = c;
            roughness = 0.92;
        }

        // Diorite: unmistakably pale stone with high-contrast dark grains.
        MAT_DIORITE => {
            const P: [Rgb; 4] = [
                [183, 186, 190], [207, 210, 214], [229, 231, 233], [246, 246, 246],
            ];
            let mineral = voro(px, py, 15, seed ^ 0xD10);
            let mut c = palette(px, py, cloud, &P);
            if mineral.f1 < 0.23 && mineral.hash % 3 != 0 {
                c = [57, 61, 68];
            }
            color = c;
            roughness = 0.90;
        }

        // Obsidian: near-black glass with large purple prismatic fractures.
        MAT_OBSIDIAN => {
            let facet = voro(px, py, 5, seed ^ 0x0B51);
            let edge = facet.f2 - facet.f1;
            let mut c = palette(px, py, unit01(facet.hash) * 0.78 + cloud * 0.22, &OBSIDIAN);
            if edge < 0.038 {
                c = [151, 116, 207];
            } else if edge < 0.075 {
                c = [75, 54, 125];
            }
            if grain > 0.995 {
                c = [238, 226, 255];
            }
            color = c;
            roughness = 0.08;
        }

        // Magma: dark basalt plates separated by bright molten fissures.
        MAT_MAGMA => {
            const P: [Rgb; 4] = [[25, 19, 18], [43, 30, 25], [63, 41, 29], [82, 53, 34]];
            let crack = voro(px, py, 5, seed ^ 0x1A6A);
            let edge = crack.f2 - crack.f1;
            let mut c = palette(px, py, cloud, &P);
            if edge < 0.075 {
                c = [255, 103, 22];
            }
            if edge < 0.035 {
                c = [255, 207, 71];
            }
            if edge < 0.022 && grain > 0.65 {
                c = [255, 246, 169];
            }
            color = c;
            roughness = 0.58;
        }

        // Ice: pale translucent blue planes with long branching cracks.
        MAT_ICE => {
            let crack = voro(px, py, 4, seed ^ 0x1CE);
            let edge = crack.f2 - crack.f1;
            let mut c = palette(px, py, 0.42 + cloud * 0.44, &ICE);
            if edge < 0.035 {
                c = [250, 255, 255];
            } else if edge < 0.07 {
                c = [151, 203, 231];
            }
            if grain > 0.993 {
                c = [255, 255, 255];
            }
            color = c;
            roughness = 0.07;
        }

        // Packed ice: deeper saturated blue, compact cloudy inclusions.
        MAT_PACKED_ICE => {
            const P: [Rgb; 5] = [
                [121, 170, 213], [151, 195, 230], [180, 216, 243],
                [211, 234, 250], [239, 249, 255],
            ];
            let cloud_field = noise(px, py, 6, seed ^ 0x1CE);
            let crack = voro(px, py, 8, seed ^ 0xDEAD);
            let mut c = palette(px, py, cloud_field, &P);
            if crack.f2 - crack.f1 < 0.035 {
                c = [224, 244, 255];
            }
            color = c;
            roughness = 0.12;
        }

        // Podzol top: dark forest floor with recognizable pine-needle litter.
        MAT_PODZOL_TOP => {
            const P: [Rgb; 5] = [
                [64, 43, 26], [88, 60, 34], [111, 77, 43],
                [137, 99, 57], [159, 121, 73],
            ];
            let litter = (px as f32 * TAU * 7.0 / SIZE as f32
                + py as f32 * TAU * 3.0 / SIZE as f32
                + medium * 3.0)
                .sin();
            let mut c = palette(px, py, cloud, &P);
            if litter > 0.72 && fine > 0.26 {
                c = [153, 103, 55];
            } else if litter < -0.86 {
                c = [48, 35, 22];
            }
            if grain > 0.989 {
                c = [179, 131, 77];
            }
            color = c;
            roughness = 0.97;
        }

        // Podzol side: thin brown forest litter over ordinary dark dirt.
        MAT_PODZOL_SIDE => {
            let edge = noise(px, 0, 10, seed ^ 0xC0FFEE);
            let fringe = 0.16 + edge * 0.12;
            let v = py as f32 / SIZE as f32;
            if v < fringe {
                color = palette(px, py, cloud, &[
                    [69, 45, 26], [94, 65, 37], [125, 88, 50], [154, 115, 72],
                ]);
            } else {
                color = palette(px, py, cloud, &DIRT);
            }
            roughness = 0.97;
        }

        // Mycelium top: lilac fungal soil with pale circular spore patches.
        MAT_MYCELIUM_TOP => {
            const P: [Rgb; 5] = [
                [91, 68, 112], [116, 88, 139], [143, 113, 166],
                [170, 140, 190], [198, 170, 214],
            ];
            let mut c = palette(px, py, cloud, &P);
            let spores = voro(px, py, 9, seed ^ 0x5B07);
            if spores.f1 < 0.16 && spores.hash % 3 == 0 {
                c = [232, 215, 239];
            }
            if grain > 0.989 {
                c = [246, 235, 250];
            }
            color = c;
            roughness = 0.94;
        }

        // Mycelium side: purple fungal cap over earthy underside.
        MAT_MYCELIUM_SIDE => {
            let edge = noise(px, 0, 10, seed ^ 0xC0FFEE);
            let fringe = 0.16 + edge * 0.12;
            let v = py as f32 / SIZE as f32;
            if v < fringe {
                color = palette(px, py, cloud, &[
                    [91, 68, 112], [116, 88, 139], [143, 113, 166],
                    [170, 140, 190], [198, 170, 214],
                ]);
            } else {
                color = palette(px, py, cloud, &DIRT);
            }
            roughness = 0.95;
        }

        // Calcite: chalk-white crystalline mineral with subtle pink inclusions.
        MAT_CALCITE => {
            const P: [Rgb; 5] = [
                [192, 195, 202], [216, 219, 224], [235, 237, 240],
                [247, 248, 249], [255, 255, 255],
            ];
            let vein = noise(px, py, 7, seed ^ 0xCA1C);
            let mut c = palette(px, py, cloud * 0.65 + vein * 0.35, &P);
            if vein > 0.83 && medium < 0.45 {
                c = [231, 210, 215];
            }
            if grain > 0.994 {
                c = [255, 255, 255];
            }
            color = c;
            roughness = 0.77;
        }

        // Slate: layered blue-grey sheets with thin horizontal cleavage lines.
        MAT_SLATE => {
            const P: [Rgb; 5] = [
                [58, 73, 88], [79, 94, 109], [101, 117, 132],
                [124, 140, 153], [149, 164, 175],
            ];
            let warp = noise(px, py, 4, seed ^ 0x51A7E);
            let phase = ((py as f32 + (warp - 0.5) * 3.0) * 8.0 / SIZE as f32).rem_euclid(1.0);
            let band = if phase < 0.08 { 0.22 } else if phase < 0.44 { 0.52 } else { 0.83 };
            let mut c = palette(px, py, band * 0.67 + cloud * 0.33, &P);
            if phase < 0.045 {
                c = [43, 57, 72];
            }
            if medium > 0.87 && grain > 0.55 {
                c = [113, 151, 132];
            }
            color = c;
            roughness = 0.90;
        }

        // Umber: earthy iron-rich brown with ochre mineral flecks.
        MAT_UMBER => {
            const P: [Rgb; 5] = [
                [64, 42, 25], [88, 60, 34], [116, 81, 47],
                [146, 105, 64], [177, 134, 85],
            ];
            let streak = noise(px, py, 5, seed ^ 0xBEEF);
            let mut c = palette(px, py, cloud * 0.78 + streak * 0.22, &P);
            if streak < 0.16 {
                c = [42, 29, 19];
            }
            let flake = voro(px, py, 18, seed ^ 0x60D);
            if flake.f1 < 0.15 && flake.hash % 13 == 0 {
                c = [229, 174, 77];
            }
            color = c;
            roughness = 0.92;
        }

        // Prismarine: teal-green aquatic crystal tiles with pale faceted rims.
        MAT_PRISMARINE => {
            const P: [Rgb; 5] = [
                [25, 94, 103], [39, 128, 137], [64, 158, 164],
                [103, 190, 190], [158, 220, 214],
            ];
            let facet = voro(px, py, 7, seed ^ 0xA15E);
            let edge = facet.f2 - facet.f1;
            let mut c = palette(px, py, unit01(facet.hash) * 0.72 + cloud * 0.28, &P);
            if edge < 0.045 {
                c = [193, 237, 225];
            } else if edge > 0.19 && medium < 0.42 {
                c = [18, 73, 81];
            }
            if grain > 0.993 {
                c = [239, 255, 245];
            }
            color = c;
            roughness = 0.27;
        }

        _ => {
            color = [255, 0, 255];
            roughness = 1.0;
        }
    }

    // Height is intentionally less contrasty than albedo. Water and polished
    // ice/glass stay nearly flat; fractured/granular solids retain readable
    // relief without turning every colour speck into a giant normal bump.
    let luma = luminance(color);
    let relief = match id {
        MAT_WATER => 0.48 + (medium - 0.5) * 0.035,
        MAT_ICE | MAT_PACKED_ICE => 0.50 + (fine - 0.5) * 0.045,
        MAT_CRYSTAL | MAT_OBSIDIAN | MAT_PRISMARINE => 0.42 + luma * 0.25,
        MAT_SNOW => 0.48 + (broad - 0.5) * 0.10,
        MAT_GRASS_BLADE => 0.30 + luma * 0.52,
        _ => 0.24 + luma * 0.62,
    };
    (color, relief.clamp(0.0, 1.0), roughness)
}

// ============================================================
// GPU TEXTURE CREATION
// ============================================================

impl TextureSet {
    pub fn new() -> Self {
        println!(
            "[TEXTURE] Building {} procedural 64x64 material layers...",
            MATERIALS
        );

        let total_pixels = AREA * MATERIALS;
        let mut albedo = vec![0_u8; total_pixels * 4];
        let mut normals = vec![0_u8; total_pixels * 3];
        let mut height = vec![0.0_f32; AREA];

        for layer in 0..MATERIALS {
            let layer_offset = layer * AREA;

            // Generate one complete layer first; its height field is then
            // converted to a tangent-space normal map with wrapped borders.
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let (rgb, h, rough) = sample_material(layer as u8, x as i32, y as i32);
                    let pixel = y * SIZE + x;
                    let dest = (layer_offset + pixel) * 4;
                    height[pixel] = h;
                    albedo[dest] = rgb[0];
                    albedo[dest + 1] = rgb[1];
                    albedo[dest + 2] = rgb[2];
                    albedo[dest + 3] = byte(rough * 255.0);
                }
            }

            let strength = NORMAL_STRENGTH[layer];
            for y in 0..SIZE {
                let up = (y + 1) % SIZE;
                let down = (y + SIZE - 1) % SIZE;
                for x in 0..SIZE {
                    let right = (x + 1) % SIZE;
                    let left = (x + SIZE - 1) % SIZE;

                    let h_ul = height[up * SIZE + left];
                    let h_ur = height[up * SIZE + right];
                    let h_dl = height[down * SIZE + left];
                    let h_dr = height[down * SIZE + right];
                    let h_l = height[y * SIZE + left];
                    let h_r = height[y * SIZE + right];
                    let h_u = height[up * SIZE + x];
                    let h_d = height[down * SIZE + x];

                    let gx = (h_ur + 2.0 * h_r + h_dr) - (h_ul + 2.0 * h_l + h_dl);
                    let gy = (h_ul + 2.0 * h_u + h_ur) - (h_dl + 2.0 * h_d + h_dr);
                    let nx = -gx * 0.125 * strength;
                    let ny = -gy * 0.125 * strength;
                    let inv = (nx * nx + ny * ny + 1.0).sqrt().recip();

                    let dest = (layer_offset + y * SIZE + x) * 3;
                    normals[dest] = byte((nx * inv * 0.5 + 0.5) * 255.0);
                    normals[dest + 1] = byte((ny * inv * 0.5 + 0.5) * 255.0);
                    normals[dest + 2] = byte((inv * 0.5 + 0.5) * 255.0);
                }
            }

            if (layer + 1) % 8 == 0 || layer + 1 == MATERIALS {
                println!("[TEXTURE] Generated {}/{} material layers", layer + 1, MATERIALS);
            }
        }

        let mut albedo_id = 0;
        let mut normal_id = 0;

        unsafe {
            gl::PixelStorei(gl::UNPACK_ALIGNMENT, 1);

            gl::GenTextures(1, &mut albedo_id);
            gl::BindTexture(gl::TEXTURE_2D_ARRAY, albedo_id);
            gl::TexImage3D(
                gl::TEXTURE_2D_ARRAY,
                0,
                gl::SRGB8_ALPHA8 as i32,
                SIZE as i32,
                SIZE as i32,
                MATERIALS as i32,
                0,
                gl::RGBA,
                gl::UNSIGNED_BYTE,
                albedo.as_ptr().cast(),
            );

            gl::GenTextures(1, &mut normal_id);
            gl::BindTexture(gl::TEXTURE_2D_ARRAY, normal_id);
            gl::TexImage3D(
                gl::TEXTURE_2D_ARRAY,
                0,
                gl::RGB8 as i32,
                SIZE as i32,
                SIZE as i32,
                MATERIALS as i32,
                0,
                gl::RGB,
                gl::UNSIGNED_BYTE,
                normals.as_ptr().cast(),
            );

            for texture in [albedo_id, normal_id] {
                gl::BindTexture(gl::TEXTURE_2D_ARRAY, texture);
                gl::TexParameteri(gl::TEXTURE_2D_ARRAY, gl::TEXTURE_WRAP_S, gl::REPEAT as i32);
                gl::TexParameteri(gl::TEXTURE_2D_ARRAY, gl::TEXTURE_WRAP_T, gl::REPEAT as i32);
                gl::TexParameteri(
                    gl::TEXTURE_2D_ARRAY,
                    gl::TEXTURE_WRAP_R,
                    gl::CLAMP_TO_EDGE as i32,
                );
                gl::TexParameteri(
                    gl::TEXTURE_2D_ARRAY,
                    gl::TEXTURE_MAG_FILTER,
                    gl::NEAREST as i32,
                );
                // Nearest between mip levels preserves the pixel-art character.
                gl::TexParameteri(
                    gl::TEXTURE_2D_ARRAY,
                    gl::TEXTURE_MIN_FILTER,
                    gl::NEAREST_MIPMAP_NEAREST as i32,
                );
                gl::TexParameteri(gl::TEXTURE_2D_ARRAY, gl::TEXTURE_BASE_LEVEL, 0);
                gl::TexParameteri(gl::TEXTURE_2D_ARRAY, gl::TEXTURE_MAX_LEVEL, MAX_MIP);
                gl::GenerateMipmap(gl::TEXTURE_2D_ARRAY);
            }

            gl::BindTexture(gl::TEXTURE_2D_ARRAY, 0);
            gl::PixelStorei(gl::UNPACK_ALIGNMENT, 4);
        }

        drop(albedo);
        drop(normals);
        drop(height);

        println!("[TEXTURE] Albedo + roughness array uploaded: 64x64, {} layers, 7 mip levels.", MATERIALS);
        println!("[TEXTURE] Normal array uploaded; wrapped Sobel normals generated.");
        println!("[TEXTURE] Distinct material patterns ready.");

        Self {
            albedo: albedo_id,
            normal: normal_id,
        }
    }

    pub fn bind(&self) {
        unsafe {
            gl::ActiveTexture(gl::TEXTURE0);
            gl::BindTexture(gl::TEXTURE_2D_ARRAY, self.albedo);
            gl::ActiveTexture(gl::TEXTURE1);
            gl::BindTexture(gl::TEXTURE_2D_ARRAY, self.normal);
            gl::ActiveTexture(gl::TEXTURE0);
        }
    }
}

impl Drop for TextureSet {
    fn drop(&mut self) {
        unsafe {
            gl::DeleteTextures(1, &self.albedo);
            gl::DeleteTextures(1, &self.normal);
        }
    }
}
