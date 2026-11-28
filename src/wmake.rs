//! WMAKE v5 — fully offline Nepal atlas + recursive procedural expansion engine.
//!
//! `--wmake Nepal` creates `Nepal.bmap` using only constants and deterministic
//! procedural engines embedded in this source file. It performs no network
//! access, invokes no external program, reads no GIS files, and needs no Python
//! or GDAL. The only input is the country profile name.
//!
//! This is a synthetic geographic reconstruction, not measured Nepal terrain.
//! Embedded control points encode the approximate national outline, Himalayan
//! physiographic belts, major massifs, broad basins and principal drainage
//! corridors. Procedural engines expand those sparse controls into a continuous
//! terrain field, then derive drainage, geomorphometry, climate, ecology, soils
//! and settlement suitability. The output is one BMAP v2 file.
//!
//! PIPELINE
//! --------
//! 1. Rasterize the embedded generalized Nepal boundary at 500 m nominal scale.
//! 2. Expand embedded settlement, peak, pass, lake, forest, climate, river and road seeds.
//! 3. Warp and synthesize tectonic belts, regional massifs, basins and connected valleys.
//! 4. Resolve sinks with priority flood; route D8 flow; calculate accumulation,
//!    stream hierarchy and floodplains while preserving the seeded river corridors.
//! 5. Derive terrain, climate, local snow pockets, vegetation, soils and settlement suitability.
//! 6. Write one atomic BMAP v2 file. All randomness is deterministic.
//!
//! ACCURACY
//! --------
//! The result is geographically informed procedural art, not a surveyed DEM.
//! Its control points are approximate and cannot encode every real ridge, river,
//! glacier, road, building or settlement. More octaves and more noise do not
//! recover missing measurements. Use real source data if positional accuracy is
//! required. This build intentionally has zero external data dependencies.
//!
//! BMAP v2 HEADER: 128 bytes. CELL: 32 bytes. Reader layout is unchanged.

use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    error::Error,
    fs::{self, File},
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
};

const FORMAT_VERSION: u16 = 2;
const HEADER_SIZE: u16 = 128;
const RECORD_SIZE: usize = 32;
const CELL_METERS: f64 = 500.0;
const PROFILE_ID_NEPAL: u16 = 1;
const PROFILE_SEED: u64 = 0x4E45_5041_4C20_3236;
const ALGORITHM_REVISION: u32 = 6;
const NO_FLOW: u8 = 255;
const MAX_RASTER_CELLS: u64 = 20_000_000;

const FLAG_INSIDE: u8 = 0x01;
const FLAG_CHANNEL: u8 = 0x02;
const FLAG_MAJOR_CHANNEL: u8 = 0x04;
const FLAG_SNOW_ICE: u8 = 0x08;
const FLAG_FLOODPLAIN: u8 = 0x10;
const FLAG_FILLED_SINK: u8 = 0x20;
const FLAG_WATERBODY: u8 = 0x40;
const FLAG_ROAD: u8 = 0x80;

pub mod biome {
    pub const OUTSIDE: u8 = 0;
    pub const TERAI_GRASSLAND: u8 = 1;
    pub const CROPLAND: u8 = 2;
    pub const SUBTROPICAL_FOREST: u8 = 3;
    pub const TEMPERATE_FOREST: u8 = 4;
    pub const MONTANE_FOREST: u8 = 5;
    pub const ALPINE_MEADOW: u8 = 6;
    pub const ROCK: u8 = 7;
    pub const SNOW_ICE: u8 = 8;
    pub const WETLAND: u8 = 9;
    pub const RIVER: u8 = 10;
    /// High suitability only; this does not assert a real settlement exists.
    pub const SETTLEMENT_CANDIDATE: u8 = 11;
    pub const DRY_SHRUBLAND: u8 = 12;
    pub const SUBALPINE_SCRUB: u8 = 13;
}

pub mod landform {
    pub const UNKNOWN: u8 = 0;
    pub const PLAIN: u8 = 1;
    pub const VALLEY_FLOOR: u8 = 2;
    pub const ALLUVIAL_FAN: u8 = 3;
    pub const LOWER_SLOPE: u8 = 4;
    pub const STEEP_SLOPE: u8 = 5;
    pub const RIDGE: u8 = 6;
    pub const SUMMIT: u8 = 7;
    pub const PLATEAU: u8 = 8;
    pub const CANYON: u8 = 9;
    pub const HIGH_MOUNTAIN: u8 = 10;
}

#[derive(Clone, Copy)]
struct Point {
    lat: f64,
    lon: f64,
}

/// Generalized outline, intentionally approximate.  It is not an official
/// administrative boundary and should be replaced by a boundary dataset when
/// exact national clipping is required.
const NEPAL_BORDER: &[Point] = &[
    // Generalized north/Himalayan boundary, west to east.
    Point { lat: 30.45, lon: 80.05 }, Point { lat: 30.36, lon: 80.35 },
    Point { lat: 30.25, lon: 80.75 }, Point { lat: 30.10, lon: 81.15 },
    Point { lat: 29.93, lon: 81.55 }, Point { lat: 29.76, lon: 81.95 },
    Point { lat: 29.58, lon: 82.35 }, Point { lat: 29.40, lon: 82.75 },
    Point { lat: 29.22, lon: 83.15 }, Point { lat: 29.04, lon: 83.55 },
    Point { lat: 28.87, lon: 83.95 }, Point { lat: 28.70, lon: 84.35 },
    Point { lat: 28.53, lon: 84.75 }, Point { lat: 28.36, lon: 85.15 },
    Point { lat: 28.19, lon: 85.55 }, Point { lat: 28.02, lon: 85.95 },
    Point { lat: 27.92, lon: 86.35 }, Point { lat: 27.84, lon: 86.75 },
    Point { lat: 27.78, lon: 87.15 }, Point { lat: 27.73, lon: 87.55 },
    Point { lat: 27.70, lon: 88.00 },
    // Eastern boundary and southern Terai edge, then west to the start.
    Point { lat: 27.45, lon: 88.08 }, Point { lat: 27.15, lon: 88.10 },
    Point { lat: 26.85, lon: 88.10 }, Point { lat: 26.60, lon: 87.90 },
    Point { lat: 26.48, lon: 87.55 }, Point { lat: 26.40, lon: 87.15 },
    Point { lat: 26.35, lon: 86.75 }, Point { lat: 26.34, lon: 86.30 },
    Point { lat: 26.34, lon: 85.85 }, Point { lat: 26.34, lon: 85.40 },
    Point { lat: 26.34, lon: 84.95 }, Point { lat: 26.34, lon: 84.50 },
    Point { lat: 26.34, lon: 84.05 }, Point { lat: 26.34, lon: 83.60 },
    Point { lat: 26.34, lon: 83.15 }, Point { lat: 26.34, lon: 82.70 },
    Point { lat: 26.34, lon: 82.25 }, Point { lat: 26.34, lon: 81.80 },
    Point { lat: 26.34, lon: 81.35 }, Point { lat: 26.36, lon: 80.95 },
    Point { lat: 26.42, lon: 80.60 }, Point { lat: 26.55, lon: 80.30 },
    Point { lat: 26.75, lon: 80.10 }, Point { lat: 27.20, lon: 80.05 },
    Point { lat: 27.70, lon: 80.05 }, Point { lat: 28.20, lon: 80.05 },
    Point { lat: 28.70, lon: 80.05 }, Point { lat: 29.20, lon: 80.05 },
    Point { lat: 29.70, lon: 80.05 }, Point { lat: 30.15, lon: 80.05 },
];

#[derive(Clone, Copy)]
struct Peak {
    lat: f64,
    lon: f64,
    amplitude_m: f64,
    radius_x_km: f64,
    radius_y_km: f64,
}

// Rounded massif influence fields, not exact summit coordinates or elevations.
const PEAKS: &[Peak] = &[
    Peak { lat: 27.9881, lon: 86.9250, amplitude_m: 3_600.0, radius_x_km: 8.5, radius_y_km: 7.0 }, // Everest
    Peak { lat: 27.7025, lon: 88.1475, amplitude_m: 3_000.0, radius_x_km: 13.0, radius_y_km: 9.0 }, // Kanchenjunga
    Peak { lat: 27.9617, lon: 86.9330, amplitude_m: 2_000.0, radius_x_km: 6.0, radius_y_km: 5.5 }, // Lhotse
    Peak { lat: 27.8897, lon: 87.0886, amplitude_m: 2_100.0, radius_x_km: 7.0, radius_y_km: 5.0 }, // Makalu
    Peak { lat: 28.0942, lon: 86.6608, amplitude_m: 1_700.0, radius_x_km: 8.0, radius_y_km: 6.0 }, // Cho Oyu
    Peak { lat: 28.5497, lon: 84.5610, amplitude_m: 2_450.0, radius_x_km: 12.0, radius_y_km: 8.0 }, // Manaslu
    Peak { lat: 28.6967, lon: 83.4875, amplitude_m: 2_700.0, radius_x_km: 14.0, radius_y_km: 9.0 }, // Dhaulagiri
    Peak { lat: 28.5958, lon: 83.8203, amplitude_m: 2_550.0, radius_x_km: 13.0, radius_y_km: 8.0 }, // Annapurna
    Peak { lat: 28.2700, lon: 85.7800, amplitude_m: 1_900.0, radius_x_km: 10.0, radius_y_km: 7.0 }, // Langtang
    Peak { lat: 28.3300, lon: 85.6100, amplitude_m: 1_500.0, radius_x_km: 8.0, radius_y_km: 6.0 },
    Peak { lat: 28.0000, lon: 82.8500, amplitude_m: 1_450.0, radius_x_km: 12.0, radius_y_km: 8.0 }, // western massif
    Peak { lat: 29.2000, lon: 82.9500, amplitude_m: 1_250.0, radius_x_km: 15.0, radius_y_km: 10.0 }, // Dolpo highlands
    Peak { lat: 29.3000, lon: 84.0000, amplitude_m: 1_150.0, radius_x_km: 14.0, radius_y_km: 10.0 }, // Mustang highlands
];


// ---------------------------------------------------------------------------
// EMBEDDED NEPAL ATLAS
// ---------------------------------------------------------------------------
// These are deliberately stored as compact, hand-curated control points.
// They are not downloaded maps, survey points, exact road alignments or
// official boundaries. The engine expands each anchor into continuous fields.

#[derive(Clone, Copy)]
struct InfluenceSeed {
    name: &'static str,
    lat: f64,
    lon: f64,
    rx_km: f64,
    ry_km: f64,
    strength: f32,
}

const fn influence(name: &'static str, lat: f64, lon: f64, rx_km: f64, ry_km: f64, strength: f32) -> InfluenceSeed {
    InfluenceSeed { name, lat, lon, rx_km, ry_km, strength }
}

// Secondary massif and sub-range controls. Existing PEAKS form the summit
// skeleton; these broader controls generate connected mountain shoulders.
const MOUNTAIN_SYSTEMS: &[InfluenceSeed] = &[
    influence("Api-Nampa massif", 30.00, 80.93, 24.0, 15.0, 720.0),
    influence("Saipal massif", 29.88, 81.48, 22.0, 15.0, 680.0),
    influence("Byas Rishi range", 30.03, 80.95, 17.0, 11.0, 520.0),
    influence("Gorakh Himal", 29.58, 82.12, 15.0, 10.0, 430.0),
    influence("Kanjiroba Himal", 29.35, 82.60, 22.0, 14.0, 760.0),
    influence("Patrasi Himal", 29.23, 82.48, 15.0, 10.0, 520.0),
    influence("Dolpo plateau rim", 29.18, 82.95, 28.0, 17.0, 500.0),
    influence("Mukut Himal", 28.83, 83.28, 16.0, 11.0, 520.0),
    influence("Dhaulagiri west shoulder", 28.72, 83.31, 18.0, 12.0, 720.0),
    influence("Dhaulagiri east shoulder", 28.67, 83.58, 17.0, 11.0, 640.0),
    influence("Annapurna north wall", 28.65, 83.93, 17.0, 11.0, 680.0),
    influence("Nilgiri group", 28.69, 83.76, 13.0, 9.0, 580.0),
    influence("Damodar Himal", 28.82, 84.04, 19.0, 12.0, 610.0),
    influence("Manang highlands", 28.66, 84.18, 16.0, 10.0, 460.0),
    influence("Peri Himal", 28.72, 84.49, 16.0, 10.0, 580.0),
    influence("Manaslu range", 28.55, 84.58, 18.0, 12.0, 680.0),
    influence("Ganesh Himal", 28.36, 85.12, 19.0, 13.0, 620.0),
    influence("Langtang Himal", 28.22, 85.58, 18.0, 12.0, 650.0),
    influence("Jugal Himal", 28.04, 85.82, 15.0, 10.0, 530.0),
    influence("Rolwaling Himal", 27.95, 86.25, 18.0, 12.0, 650.0),
    influence("Gaurishankar group", 27.97, 86.35, 16.0, 11.0, 720.0),
    influence("Khumbu Himal", 27.92, 86.82, 19.0, 13.0, 850.0),
    influence("Mahalangur east", 27.94, 87.02, 17.0, 12.0, 760.0),
    influence("Makalu-Barun group", 27.88, 87.10, 19.0, 13.0, 800.0),
    influence("Kangchenjunga west shoulder", 27.75, 87.82, 18.0, 12.0, 680.0),
    influence("Kangchenjunga massif", 27.70, 88.12, 18.0, 13.0, 850.0),
    influence("Mahalangur west", 28.08, 86.60, 15.0, 10.0, 610.0),
    influence("Tsharong highlands", 29.04, 84.45, 18.0, 13.0, 440.0),
    influence("Mustang north rim", 29.27, 84.05, 25.0, 15.0, 630.0),
    influence("Upper Humla ranges", 29.92, 81.78, 22.0, 14.0, 570.0),
    influence("Mugu highlands", 29.55, 82.18, 18.0, 12.0, 490.0),
    influence("Jumla mountain arc", 29.28, 82.22, 17.0, 11.0, 430.0),
    influence("Rukum high ridges", 28.62, 82.55, 15.0, 10.0, 430.0),
    influence("Rolpa ridges", 28.28, 82.65, 14.0, 9.0, 360.0),
    influence("Gulmi-Arghakhanchi hills", 27.95, 83.25, 16.0, 10.0, 320.0),
    influence("Mahabharat central ridge", 27.78, 84.65, 24.0, 8.0, 360.0),
    influence("Mahabharat eastern ridge", 27.55, 86.20, 22.0, 8.0, 380.0),
    influence("Kanchenjunga foothill wall", 27.42, 87.80, 19.0, 9.0, 400.0),
    influence("Churia western arc", 28.55, 81.10, 24.0, 7.0, 260.0),
    influence("Churia central arc", 27.85, 84.10, 26.0, 7.0, 280.0),
    influence("Churia eastern arc", 27.25, 86.35, 25.0, 7.0, 290.0),
];

// Towns, district headquarters and inhabited valley clusters. The radii
// represent settlement influence / likely cultivated terrace zones, not an
// assertion that every point is continuously built up.
const SETTLEMENTS: &[InfluenceSeed] = &[
    influence("Bhimdatta",28.963,80.177,13.0,8.0,0.92), influence("Dhangadhi",28.704,80.596,16.0,10.0,1.00),
    influence("Tikapur",28.528,81.118,10.0,7.0,0.72), influence("Attariya",28.752,80.550,8.0,6.0,0.70),
    influence("Dadeldhura",29.300,80.581,7.0,5.0,0.64), influence("Dipayal",29.260,80.937,7.0,5.0,0.62),
    influence("Silgadhi",29.264,80.987,5.0,4.0,0.48), influence("Martadi",29.460,81.480,5.0,4.0,0.46),
    influence("Mangalsen",29.134,81.216,6.0,4.0,0.52), influence("Chainpur Bajhang",29.553,81.185,5.0,4.0,0.44),
    influence("Baitadi",29.525,80.428,5.0,4.0,0.47), influence("Darchula",29.847,80.550,6.0,4.0,0.48),
    influence("Jumla",29.275,82.184,9.0,6.0,0.74), influence("Gamgadhi",29.530,82.150,5.0,4.0,0.48),
    influence("Dunai",28.944,82.899,5.0,4.0,0.52), influence("Juphal",28.982,82.819,4.0,3.0,0.42),
    influence("Simikot",29.971,81.818,6.0,4.0,0.52), influence("Hilsa",30.12,81.35,3.0,2.5,0.25),
    influence("Birendranagar",28.601,81.633,12.0,8.0,0.92), influence("Dailekh",28.844,81.710,6.0,4.0,0.55),
    influence("Jajarkot Khalanga",28.700,82.183,5.0,4.0,0.46), influence("Musikot Rukum",28.628,82.487,6.0,4.0,0.50),
    influence("Salyan Khalanga",28.375,82.168,5.0,4.0,0.50), influence("Tulsipur",28.131,82.297,8.0,6.0,0.70),
    influence("Ghorahi",28.034,82.485,10.0,7.0,0.82), influence("Lamahi",27.867,82.546,7.0,5.0,0.68),
    influence("Nepalgunj",28.050,81.617,12.0,8.0,0.95), influence("Kohalpur",28.210,81.687,8.0,6.0,0.75),
    influence("Gulariya",28.205,81.345,7.0,5.0,0.64), influence("Rajapur",28.450,81.100,6.0,4.0,0.50),
    influence("Tansen",27.867,83.546,7.0,5.0,0.68), influence("Butwal",27.700,83.448,13.0,8.0,0.98),
    influence("Bhairahawa",27.505,83.450,11.0,7.0,0.94), influence("Taulihawa",27.530,83.650,7.0,5.0,0.63),
    influence("Parasi",27.533,83.667,7.0,5.0,0.62), influence("Sandhikharka",27.978,83.125,6.0,4.0,0.55),
    influence("Beni",28.347,83.567,6.0,4.0,0.61), influence("Baglung",28.272,83.590,7.0,5.0,0.66),
    influence("Kushma",28.223,83.690,6.0,4.0,0.62), influence("Pokhara",28.209,83.985,18.0,11.0,1.00),
    influence("Waling",27.983,83.767,6.0,4.0,0.56), influence("Syangja",28.091,83.872,6.0,4.0,0.58),
    influence("Gorkha",28.000,84.633,7.0,5.0,0.68), influence("Besishahar",28.233,84.383,7.0,5.0,0.67),
    influence("Dumre",27.983,84.417,5.0,4.0,0.48), influence("Bandipur",27.938,84.407,4.0,3.0,0.42),
    influence("Damauli",27.967,84.267,7.0,5.0,0.66), influence("Chame",28.553,84.239,4.0,3.0,0.40),
    influence("Jomsom",28.780,83.723,5.0,4.0,0.55), influence("Marpha",28.750,83.683,3.5,2.5,0.36),
    influence("Kagbeni",28.835,83.785,3.5,2.5,0.38), influence("Muktinath",28.817,83.871,3.0,2.2,0.30),
    influence("Manang",28.666,84.019,4.0,3.0,0.42), influence("Dhunche",28.108,85.298,5.0,4.0,0.50),
    influence("Syabrubesi",28.166,85.333,4.0,3.0,0.43), influence("Trishuli",27.917,85.167,7.0,5.0,0.65),
    influence("Bidur",27.917,85.017,7.0,5.0,0.64), influence("Kathmandu",27.717,85.324,22.0,14.0,1.00),
    influence("Lalitpur",27.667,85.325,9.0,6.0,0.93), influence("Bhaktapur",27.672,85.429,8.0,5.0,0.90),
    influence("Banepa",27.630,85.522,7.0,5.0,0.70), influence("Dhulikhel",27.622,85.548,6.0,4.0,0.62),
    influence("Sindhuli",27.250,85.970,6.0,4.0,0.56), influence("Hetauda",27.428,85.032,10.0,7.0,0.85),
    influence("Bharatpur",27.683,84.433,13.0,9.0,0.96), influence("Ratnanagar",27.617,84.500,7.0,5.0,0.68),
    influence("Sauraha",27.583,84.500,5.0,4.0,0.48), influence("Janakpur",26.728,85.926,11.0,7.0,0.90),
    influence("Jaleshwar",26.650,85.800,6.0,4.0,0.56), influence("Bardibas",26.983,85.900,7.0,5.0,0.64),
    influence("Malangwa",26.858,85.560,6.0,4.0,0.55), influence("Gaur",26.767,85.278,6.0,4.0,0.52),
    influence("Kalaiya",27.030,85.000,7.0,5.0,0.64), influence("Birgunj",27.010,84.877,12.0,8.0,0.95),
    influence("Simara",27.167,84.980,7.0,5.0,0.62), influence("Nijgadh",27.200,85.150,6.0,4.0,0.56),
    influence("Lahan",26.720,86.480,8.0,6.0,0.72), influence("Rajbiraj",26.533,86.733,8.0,5.0,0.74),
    influence("Itahari",26.667,87.283,10.0,7.0,0.88), influence("Dharan",26.813,87.284,9.0,6.0,0.82),
    influence("Biratnagar",26.452,87.271,13.0,9.0,0.98), influence("Damak",26.667,87.700,8.0,6.0,0.76),
    influence("Birtamod",26.640,87.994,8.0,6.0,0.78), influence("Ilam",26.910,87.928,7.0,5.0,0.69),
    influence("Phidim",27.145,87.764,6.0,4.0,0.58), influence("Taplejung",27.353,87.670,6.0,4.0,0.56),
    influence("Khandbari",27.376,87.207,6.0,4.0,0.54), influence("Bhojpur",27.171,87.050,5.0,4.0,0.47),
    influence("Dhankuta",26.983,87.350,6.0,4.0,0.59), influence("Okhaldhunga",27.317,86.500,5.0,4.0,0.46),
    influence("Salleri",27.516,86.586,5.0,4.0,0.49), influence("Lukla",27.687,86.731,4.0,3.0,0.42),
    influence("Namche Bazaar",27.805,86.713,4.5,3.5,0.48), influence("Phaplu",27.516,86.584,4.0,3.0,0.40),
];

// Cultivated plains, valley floors and terraced hill districts. These seeds
// are not building footprints: they tell the land-use engine where agriculture
// is historically plausible after slope, elevation, moisture and climate tests.
const AGRICULTURE_ZONES: &[InfluenceSeed] = &[
    influence("Kanchanpur-Kailali paddy belt",28.70,80.55,34.0,12.0,0.95),
    influence("Bardia-Karnali alluvial farms",28.25,81.35,28.0,12.0,0.88),
    influence("Surkhet valley farms",28.60,81.63,13.0,8.0,0.82),
    influence("Dang-Deukhuri fields",27.95,82.45,34.0,12.0,0.92),
    influence("Banke-Babai farms",28.10,81.70,20.0,9.0,0.83),
    influence("Rupandehi-Kapilvastu plains",27.45,83.35,35.0,13.0,0.98),
    influence("Nawalparasi lowland farms",27.55,83.80,24.0,11.0,0.91),
    influence("Chitwan valley agriculture",27.55,84.45,26.0,12.0,0.94),
    influence("Makwanpur inner valley",27.42,85.05,16.0,9.0,0.80),
    influence("Kathmandu valley terraces",27.72,85.32,17.0,11.0,0.96),
    influence("Kavre-Panchkhal terraces",27.63,85.62,14.0,8.0,0.84),
    influence("Sindhuli-Bagmati fields",27.20,85.95,18.0,9.0,0.76),
    influence("Janakpur-Mithila paddy",26.75,85.90,30.0,12.0,0.99),
    influence("Sarlahi-Rautahat plains",26.85,85.45,28.0,11.0,0.96),
    influence("Parsa-Bara plains",27.05,84.95,25.0,10.0,0.94),
    influence("Saptari-Siraha plains",26.60,86.55,28.0,11.0,0.98),
    influence("Sunsari-Morang plains",26.55,87.25,31.0,13.0,1.00),
    influence("Jhapa paddy and tea fringe",26.62,87.85,24.0,12.0,0.95),
    influence("Ilam cardamom terraces",26.92,87.92,12.0,8.0,0.69),
    influence("Pokhara valley terraces",28.20,83.98,15.0,9.0,0.90),
    influence("Syangja-Gulmi hill terraces",27.98,83.65,26.0,10.0,0.78),
    influence("Baglung-Parbat terraces",28.25,83.60,17.0,9.0,0.70),
    influence("Gorkha-Lamjung hill farms",28.12,84.45,22.0,10.0,0.74),
    influence("Palpa-Arghakhanchi terraces",27.88,83.20,22.0,10.0,0.73),
    influence("Jumla apple and barley basin",29.27,82.18,8.0,5.0,0.48),
    influence("Mustang irrigated oases",28.95,83.90,9.0,5.0,0.42),
    influence("Manang high valley fields",28.66,84.02,7.0,4.0,0.38),
];

// Protected landscapes, national parks and conservation areas. These zones
// discourage dense settlement suitability and slightly favour natural cover.
const PROTECTED_AREAS: &[InfluenceSeed] = &[
    influence("Shuklaphanta National Park",28.85,80.20,19.0,11.0,0.95),
    influence("Bardia National Park",28.43,81.28,22.0,14.0,1.00),
    influence("Banke National Park",28.05,81.72,15.0,8.0,0.82),
    influence("Chitwan National Park",27.55,84.40,22.0,12.0,1.00),
    influence("Parsa National Park",27.35,84.75,17.0,9.0,0.88),
    influence("Koshi Tappu Wildlife Reserve",26.57,87.00,15.0,8.0,0.90),
    influence("Langtang National Park",28.20,85.55,22.0,16.0,0.96),
    influence("Sagarmatha National Park",27.92,86.82,18.0,15.0,1.00),
    influence("Makalu Barun National Park",27.78,87.18,22.0,16.0,0.98),
    influence("Shey Phoksundo National Park",29.18,82.95,30.0,18.0,1.00),
    influence("Rara National Park",29.52,82.08,12.0,9.0,0.94),
    influence("Khaptad National Park",29.27,81.13,13.0,10.0,0.92),
    influence("Api Nampa Conservation Area",29.95,80.95,22.0,15.0,0.92),
    influence("Annapurna Conservation Area",28.52,84.00,42.0,24.0,1.00),
    influence("Manaslu Conservation Area",28.55,84.58,20.0,15.0,0.98),
    influence("Kanchenjunga Conservation Area",27.70,87.85,22.0,16.0,0.98),
    influence("Dhorpatan Hunting Reserve",28.48,83.05,15.0,11.0,0.82),
    influence("Shivapuri Nagarjun National Park",27.82,85.38,9.0,7.0,0.90),
    influence("Gaurishankar Conservation Area",27.92,86.27,17.0,12.0,0.94),
];

// Lakes, glacial tarns, reservoirs and wetland complexes. Surface heights and
// outlines are approximate, deliberately softened into procedural shorelines.
#[derive(Clone, Copy)]
struct LakeSeed { name: &'static str, lat: f64, lon: f64, rx_km: f64, ry_km: f64, surface_m: u16, depth_m: u8 }
const LAKES: &[LakeSeed] = &[
    LakeSeed{name:"Rara",lat:29.526,lon:82.087,rx_km:1.7,ry_km:1.05,surface_m:2990,depth_m:100},
    LakeSeed{name:"Phoksundo",lat:29.199,lon:82.958,rx_km:1.45,ry_km:0.62,surface_m:3611,depth_m:90},
    LakeSeed{name:"Tilicho",lat:28.692,lon:83.858,rx_km:0.65,ry_km:0.42,surface_m:4919,depth_m:35},
    LakeSeed{name:"Shey Phoksundo upper tarn",lat:29.225,lon:82.982,rx_km:0.34,ry_km:0.24,surface_m:4200,depth_m:12},
    LakeSeed{name:"Gosaikunda",lat:28.2478,lon:85.386,rx_km:0.42,ry_km:0.32,surface_m:4380,depth_m:25},
    LakeSeed{name:"Gokyo Third",lat:27.9528,lon:86.6925,rx_km:0.52,ry_km:0.35,surface_m:4760,depth_m:35},
    LakeSeed{name:"Gokyo Second",lat:27.957,lon:86.690,rx_km:0.30,ry_km:0.22,surface_m:4720,depth_m:15},
    LakeSeed{name:"Gokyo Fourth",lat:27.963,lon:86.694,rx_km:0.27,ry_km:0.20,surface_m:4800,depth_m:12},
    LakeSeed{name:"Imja Tsho",lat:27.8944,lon:86.925,rx_km:0.60,ry_km:0.40,surface_m:5010,depth_m:80},
    LakeSeed{name:"Tsho Rolpa",lat:27.8605,lon:86.4778,rx_km:0.90,ry_km:0.46,surface_m:4580,depth_m:60},
    LakeSeed{name:"Indrasarovar",lat:27.6015,lon:85.1598,rx_km:0.80,ry_km:0.42,surface_m:1435,depth_m:40},
    LakeSeed{name:"Taudaha",lat:27.6568,lon:85.355,rx_km:0.30,ry_km:0.22,surface_m:1349,depth_m:5},
    LakeSeed{name:"Ghodaghodi",lat:28.6872,lon:80.9487,rx_km:0.82,ry_km:0.55,surface_m:205,depth_m:8},
    LakeSeed{name:"Jagdishpur reservoir",lat:27.6221,lon:83.1013,rx_km:0.72,ry_km:0.45,surface_m:110,depth_m:5},
    LakeSeed{name:"Syarpu",lat:28.6959,lon:82.4851,rx_km:0.52,ry_km:0.34,surface_m:1372,depth_m:15},
    LakeSeed{name:"Phewa",lat:28.214,lon:83.947,rx_km:1.1,ry_km:0.55,surface_m:742,depth_m:19},
    LakeSeed{name:"Begnas",lat:28.174,lon:84.103,rx_km:0.62,ry_km:0.38,surface_m:650,depth_m:10},
    LakeSeed{name:"Rupa",lat:28.164,lon:84.126,rx_km:0.40,ry_km:0.25,surface_m:600,depth_m:5},
    LakeSeed{name:"Panch Pokhari",lat:28.004,lon:85.742,rx_km:0.36,ry_km:0.27,surface_m:4100,depth_m:18},
    LakeSeed{name:"Dudh Pokhari",lat:27.897,lon:86.390,rx_km:0.24,ry_km:0.19,surface_m:4600,depth_m:12},
    LakeSeed{name:"Barun Pokhari",lat:27.890,lon:87.080,rx_km:0.34,ry_km:0.24,surface_m:4550,depth_m:20},
    LakeSeed{name:"Dingboche ponds",lat:27.890,lon:86.830,rx_km:0.32,ry_km:0.20,surface_m:4350,depth_m:8},
    LakeSeed{name:"Khaptad wetlands",lat:29.270,lon:81.120,rx_km:0.75,ry_km:0.48,surface_m:2800,depth_m:3},
    LakeSeed{name:"Koshi Tappu wetlands",lat:26.570,lon:87.000,rx_km:2.7,ry_km:1.1,surface_m:70,depth_m:3},
    LakeSeed{name:"Beeshazar",lat:27.620,lon:84.430,rx_km:0.95,ry_km:0.62,surface_m:286,depth_m:4},
    LakeSeed{name:"Mai Pokhari",lat:26.970,lon:88.000,rx_km:0.30,ry_km:0.24,surface_m:2100,depth_m:4},
    LakeSeed{name:"Gufa Pokhari",lat:27.270,lon:87.520,rx_km:0.34,ry_km:0.25,surface_m:2900,depth_m:6},
    LakeSeed{name:"Kyangjin glacial ponds",lat:28.211,lon:85.570,rx_km:0.48,ry_km:0.30,surface_m:3900,depth_m:10},
];

const FORESTS: &[InfluenceSeed] = &[
    influence("Shuklaphanta grassland-sal mosaic",28.82,80.20,18.0,12.0,0.86),
    influence("Bardia sal forest",28.42,81.28,22.0,11.0,0.98),
    influence("Banke forest",28.05,81.72,17.0,8.0,0.90),
    influence("Chitwan sal forest",27.55,84.45,23.0,12.0,1.00),
    influence("Parsa forest",27.35,84.75,18.0,9.0,0.92),
    influence("Koshi floodplain forest",26.62,87.00,17.0,8.0,0.85),
    influence("Mahabharat west broadleaf",28.30,82.90,23.0,12.0,0.80),
    influence("Mahabharat central broadleaf",27.90,84.40,25.0,13.0,0.90),
    influence("Mahabharat east broadleaf",27.48,86.55,24.0,12.0,0.88),
    influence("Langtang temperate forest",28.18,85.52,15.0,11.0,0.82),
    influence("Shivapuri-Nagarjun",27.82,85.38,10.0,7.0,0.92),
    influence("Annapurna temperate belt",28.42,83.90,21.0,13.0,0.91),
    influence("Manaslu forest belt",28.45,84.55,16.0,12.0,0.82),
    influence("Makalu-Barun forest",27.78,87.18,20.0,14.0,0.95),
    influence("Kanchenjunga forest",27.62,87.90,20.0,13.0,0.98),
    influence("Rara forest",29.48,82.08,11.0,8.0,0.88),
    influence("Khaptad oak-rhododendron",29.25,81.12,12.0,9.0,0.90),
    influence("Shey-Phoksundo dry alpine woodland",29.16,82.93,20.0,13.0,0.52),
    influence("Ilam tea and forest hills",26.93,87.92,17.0,11.0,0.94),
    influence("Panchthar forest hills",27.12,87.70,16.0,11.0,0.91),
    influence("Dhorpatan alpine meadow-forest",28.48,83.05,13.0,9.0,0.72),
    influence("Gaurishankar forest",27.92,86.27,16.0,11.0,0.88),
    influence("Tinjure-Milke rhododendron",27.25,87.45,15.0,10.0,0.95),
    influence("Terai community forest belt",27.05,85.75,42.0,8.0,0.68),
];

#[derive(Clone, Copy)]
struct ClimateSeed { name: &'static str, lat: f64, lon: f64, rx_km: f64, ry_km: f64, rain_delta_mm: f32, temp_delta_c: f32, snow_boost: f32 }
const CLIMATE_SEEDS: &[ClimateSeed] = &[
    ClimateSeed{name:"Daman winter-snow pocket",lat:27.60,lon:85.08,rx_km:15.0,ry_km:10.0,rain_delta_mm:240.0,temp_delta_c:-3.5,snow_boost:0.68},
    ClimateSeed{name:"Kalinchowk cold pocket",lat:27.78,lon:86.07,rx_km:13.0,ry_km:9.0,rain_delta_mm:170.0,temp_delta_c:-4.0,snow_boost:0.76},
    ClimateSeed{name:"Jiri winter snow",lat:27.63,lon:86.23,rx_km:12.0,ry_km:8.0,rain_delta_mm:190.0,temp_delta_c:-2.7,snow_boost:0.61},
    ClimateSeed{name:"Khaptad winter cold",lat:29.27,lon:81.13,rx_km:14.0,ry_km:10.0,rain_delta_mm:120.0,temp_delta_c:-3.1,snow_boost:0.62},
    ClimateSeed{name:"Jumla cold basin",lat:29.27,lon:82.18,rx_km:16.0,ry_km:10.0,rain_delta_mm:-180.0,temp_delta_c:-3.8,snow_boost:0.58},
    ClimateSeed{name:"Humla severe winter",lat:29.90,lon:81.80,rx_km:22.0,ry_km:14.0,rain_delta_mm:-260.0,temp_delta_c:-5.0,snow_boost:0.72},
    ClimateSeed{name:"Dolpo rain shadow",lat:29.15,lon:82.95,rx_km:30.0,ry_km:18.0,rain_delta_mm:-650.0,temp_delta_c:-1.6,snow_boost:0.36},
    ClimateSeed{name:"Mustang dry valley",lat:28.98,lon:83.95,rx_km:25.0,ry_km:15.0,rain_delta_mm:-720.0,temp_delta_c:1.8,snow_boost:0.18},
    ClimateSeed{name:"Upper Manang dry lee",lat:28.66,lon:84.05,rx_km:18.0,ry_km:12.0,rain_delta_mm:-480.0,temp_delta_c:0.8,snow_boost:0.28},
    ClimateSeed{name:"Pokhara wet orographic pocket",lat:28.20,lon:83.98,rx_km:24.0,ry_km:15.0,rain_delta_mm:980.0,temp_delta_c:0.7,snow_boost:0.04},
    ClimateSeed{name:"Eastern monsoon wet belt",lat:27.55,lon:87.35,rx_km:30.0,ry_km:18.0,rain_delta_mm:760.0,temp_delta_c:0.6,snow_boost:0.05},
    ClimateSeed{name:"Koshi humid hills",lat:26.95,lon:87.15,rx_km:28.0,ry_km:16.0,rain_delta_mm:540.0,temp_delta_c:0.9,snow_boost:0.0},
    ClimateSeed{name:"Western dry lee",lat:28.35,lon:82.25,rx_km:27.0,ry_km:14.0,rain_delta_mm:-280.0,temp_delta_c:0.4,snow_boost:0.05},
    ClimateSeed{name:"Api-Nampa cold west",lat:29.95,lon:80.95,rx_km:20.0,ry_km:14.0,rain_delta_mm:80.0,temp_delta_c:-3.4,snow_boost:0.52},
    ClimateSeed{name:"Langtang cold-moist",lat:28.22,lon:85.55,rx_km:18.0,ry_km:12.0,rain_delta_mm:320.0,temp_delta_c:-2.3,snow_boost:0.37},
    ClimateSeed{name:"Terai heat and humidity",lat:26.85,lon:84.7,rx_km:150.0,ry_km:18.0,rain_delta_mm:240.0,temp_delta_c:2.4,snow_boost:0.0},
];

#[derive(Clone, Copy)]
struct BasinSeed { name: &'static str, lat: f64, lon: f64, rx_km: f64, ry_km: f64, cut_m: f32 }
const BASINS: &[BasinSeed] = &[
    BasinSeed{name:"Kathmandu basin",lat:27.72,lon:85.32,rx_km:18.0,ry_km:12.0,cut_m:430.0},
    BasinSeed{name:"Pokhara basin",lat:28.21,lon:83.99,rx_km:24.0,ry_km:14.0,cut_m:250.0},
    BasinSeed{name:"Dang-Deukhuri basin",lat:27.95,lon:82.45,rx_km:40.0,ry_km:14.0,cut_m:300.0},
    BasinSeed{name:"Chitwan valley",lat:27.55,lon:84.40,rx_km:38.0,ry_km:18.0,cut_m:190.0},
    BasinSeed{name:"Surkhet valley",lat:28.60,lon:81.65,rx_km:18.0,ry_km:11.0,cut_m:160.0},
    BasinSeed{name:"Udayapur valley",lat:26.95,lon:86.70,rx_km:28.0,ry_km:12.0,cut_m:145.0},
    BasinSeed{name:"Jumla basin",lat:29.27,lon:82.18,rx_km:13.0,ry_km:9.0,cut_m:120.0},
    BasinSeed{name:"Terai alluvial trough",lat:26.90,lon:84.8,rx_km:390.0,ry_km:30.0,cut_m:95.0},
];

#[derive(Clone, Copy)]
struct PassSeed { name: &'static str, lat: f64, lon: f64, rx_km: f64, ry_km: f64, cut_m: f32 }
const PASSES: &[PassSeed] = &[
    PassSeed{name:"Thorong La",lat:28.7936,lon:83.9372,rx_km:3.0,ry_km:2.0,cut_m:190.0},
    PassSeed{name:"Kora La",lat:29.3039,lon:83.9686,rx_km:3.5,ry_km:2.5,cut_m:130.0},
    PassSeed{name:"Larkya La",lat:28.6639,lon:84.5204,rx_km:2.8,ry_km:2.0,cut_m:180.0},
    PassSeed{name:"Kang La",lat:28.7489,lon:84.0553,rx_km:2.8,ry_km:2.0,cut_m:155.0},
    PassSeed{name:"Mesokanto La",lat:28.7350,lon:83.9000,rx_km:2.5,ry_km:1.8,cut_m:135.0},
    PassSeed{name:"Ganja La",lat:28.1620,lon:85.5700,rx_km:2.4,ry_km:1.7,cut_m:150.0},
    PassSeed{name:"Laurebina La",lat:28.1030,lon:85.4140,rx_km:2.2,ry_km:1.6,cut_m:125.0},
    PassSeed{name:"Tilman Pass",lat:28.1650,lon:85.8500,rx_km:2.3,ry_km:1.7,cut_m:175.0},
    PassSeed{name:"Tashi Lapcha",lat:27.9000,lon:86.5000,rx_km:2.4,ry_km:1.7,cut_m:180.0},
    PassSeed{name:"Nangpa La",lat:28.1200,lon:86.5800,rx_km:2.6,ry_km:1.8,cut_m:160.0},
    PassSeed{name:"Renjo La",lat:27.9580,lon:86.6960,rx_km:2.0,ry_km:1.5,cut_m:170.0},
    PassSeed{name:"Cho La",lat:27.9650,lon:86.7500,rx_km:2.0,ry_km:1.5,cut_m:185.0},
    PassSeed{name:"Kongma La",lat:27.9420,lon:86.8700,rx_km:2.0,ry_km:1.5,cut_m:165.0},
    PassSeed{name:"Mera La",lat:27.7350,lon:86.8800,rx_km:2.4,ry_km:1.7,cut_m:150.0},
    PassSeed{name:"Amphu Labtsa",lat:27.8800,lon:86.9300,rx_km:2.2,ry_km:1.6,cut_m:190.0},
    PassSeed{name:"Nyalu Lagna",lat:29.6500,lon:81.3500,rx_km:2.7,ry_km:1.8,cut_m:145.0},
    PassSeed{name:"Lumba Sumba",lat:27.7800,lon:87.7500,rx_km:2.6,ry_km:1.8,cut_m:160.0},
    PassSeed{name:"Chiyo Bhanjyang",lat:27.2400,lon:87.8300,rx_km:2.2,ry_km:1.6,cut_m:120.0},
];

#[derive(Clone, Copy)]
struct RiverPath { name: &'static str, order: u8, half_width_km: f64, valley_width_km: f64, valley_depth_m: f64, points: &'static [Point] }
const RIVER_PATHS: &[RiverPath] = &[
    RiverPath{name:"Mahakali",order:6,half_width_km:0.24,valley_width_km:5.0,valley_depth_m:300.0,points:&[
        Point{lat:30.35,lon:80.20},Point{lat:29.95,lon:80.15},Point{lat:29.55,lon:80.30},Point{lat:29.05,lon:80.18},Point{lat:28.72,lon:80.15},Point{lat:28.55,lon:80.18},]},
    RiverPath{name:"Karnali",order:7,half_width_km:0.34,valley_width_km:8.0,valley_depth_m:520.0,points:&[
        Point{lat:30.15,lon:81.65},Point{lat:29.65,lon:81.55},Point{lat:29.10,lon:81.55},Point{lat:28.70,lon:81.55},Point{lat:28.25,lon:81.25},Point{lat:27.85,lon:81.15},Point{lat:27.45,lon:81.20},]},
    RiverPath{name:"Bheri",order:5,half_width_km:0.22,valley_width_km:5.0,valley_depth_m:280.0,points:&[
        Point{lat:29.15,lon:82.70},Point{lat:28.85,lon:82.55},Point{lat:28.55,lon:82.25},Point{lat:28.28,lon:81.95},Point{lat:28.15,lon:81.65},]},
    RiverPath{name:"Seti west",order:4,half_width_km:0.16,valley_width_km:3.5,valley_depth_m:210.0,points:&[
        Point{lat:29.45,lon:81.25},Point{lat:29.00,lon:81.35},Point{lat:28.65,lon:81.45},Point{lat:28.25,lon:81.50},]},
    RiverPath{name:"Babai",order:4,half_width_km:0.18,valley_width_km:3.2,valley_depth_m:180.0,points:&[
        Point{lat:28.50,lon:82.20},Point{lat:28.25,lon:81.95},Point{lat:28.10,lon:81.68},Point{lat:28.15,lon:81.35},Point{lat:28.18,lon:81.18},]},
    RiverPath{name:"Rapti west",order:5,half_width_km:0.20,valley_width_km:4.0,valley_depth_m:250.0,points:&[
        Point{lat:28.30,lon:82.70},Point{lat:28.05,lon:82.55},Point{lat:27.85,lon:82.35},Point{lat:27.72,lon:82.05},]},
    RiverPath{name:"Rapti east",order:5,half_width_km:0.18,valley_width_km:4.0,valley_depth_m:225.0,points:&[
        Point{lat:27.95,lon:84.55},Point{lat:27.72,lon:84.45},Point{lat:27.48,lon:84.35},Point{lat:27.18,lon:84.25},]},
    RiverPath{name:"Gandaki",order:7,half_width_km:0.30,valley_width_km:7.0,valley_depth_m:480.0,points:&[
        Point{lat:28.75,lon:83.55},Point{lat:28.45,lon:83.70},Point{lat:28.20,lon:83.95},Point{lat:27.95,lon:84.15},Point{lat:27.65,lon:84.35},Point{lat:27.30,lon:84.40},]},
    RiverPath{name:"Kali Gandaki",order:6,half_width_km:0.22,valley_width_km:5.5,valley_depth_m:620.0,points:&[
        Point{lat:29.05,lon:83.75},Point{lat:28.80,lon:83.68},Point{lat:28.55,lon:83.62},Point{lat:28.30,lon:83.60},Point{lat:28.00,lon:83.58},Point{lat:27.72,lon:83.60},]},
    RiverPath{name:"Trishuli",order:6,half_width_km:0.22,valley_width_km:5.0,valley_depth_m:420.0,points:&[
        Point{lat:28.25,lon:85.45},Point{lat:28.05,lon:85.30},Point{lat:27.85,lon:85.20},Point{lat:27.65,lon:85.05},Point{lat:27.45,lon:84.95},]},
    RiverPath{name:"Marsyangdi",order:5,half_width_km:0.18,valley_width_km:4.0,valley_depth_m:350.0,points:&[
        Point{lat:28.80,lon:84.15},Point{lat:28.55,lon:84.15},Point{lat:28.30,lon:84.15},Point{lat:28.05,lon:84.20},Point{lat:27.80,lon:84.35},]},
    RiverPath{name:"Budhi Gandaki",order:5,half_width_km:0.18,valley_width_km:4.0,valley_depth_m:350.0,points:&[
        Point{lat:28.70,lon:84.75},Point{lat:28.45,lon:84.65},Point{lat:28.22,lon:84.55},Point{lat:28.05,lon:84.45},]},
    RiverPath{name:"Koshi",order:7,half_width_km:0.32,valley_width_km:7.5,valley_depth_m:470.0,points:&[
        Point{lat:28.70,lon:87.10},Point{lat:28.35,lon:87.00},Point{lat:28.00,lon:86.95},Point{lat:27.60,lon:86.95},Point{lat:27.10,lon:87.00},Point{lat:26.70,lon:87.00},]},
    RiverPath{name:"Arun",order:6,half_width_km:0.24,valley_width_km:5.5,valley_depth_m:560.0,points:&[
        Point{lat:29.05,lon:87.20},Point{lat:28.70,lon:87.20},Point{lat:28.35,lon:87.18},Point{lat:28.00,lon:87.15},Point{lat:27.60,lon:87.10},]},
    RiverPath{name:"Tamor",order:5,half_width_km:0.20,valley_width_km:4.3,valley_depth_m:400.0,points:&[
        Point{lat:27.95,lon:87.75},Point{lat:27.65,lon:87.55},Point{lat:27.35,lon:87.45},Point{lat:27.05,lon:87.35},]},
    RiverPath{name:"Mechi",order:4,half_width_km:0.16,valley_width_km:3.0,valley_depth_m:170.0,points:&[
        Point{lat:27.35,lon:88.05},Point{lat:27.10,lon:88.06},Point{lat:26.85,lon:88.08},Point{lat:26.60,lon:88.10},Point{lat:26.42,lon:88.10},]},
];

#[derive(Clone, Copy)]
struct RoadPath { name: &'static str, class: u8, points: &'static [Point] }
const ROAD_PATHS: &[RoadPath] = &[
    RoadPath{name:"Mahendra East-West Highway",class:1,points:&[
        Point{lat:28.75,lon:80.18},Point{lat:28.55,lon:81.10},Point{lat:28.15,lon:82.20},Point{lat:27.85,lon:83.45},Point{lat:27.60,lon:84.45},Point{lat:27.35,lon:85.10},Point{lat:26.95,lon:85.95},Point{lat:26.75,lon:86.50},Point{lat:26.55,lon:87.25},Point{lat:26.60,lon:88.05},]},
    RoadPath{name:"Prithvi Highway",class:1,points:&[Point{lat:27.72,lon:85.32},Point{lat:27.78,lon:85.02},Point{lat:27.83,lon:84.70},Point{lat:27.94,lon:84.43},Point{lat:28.05,lon:84.23},Point{lat:28.20,lon:83.98}]},
    RoadPath{name:"Araniko Highway",class:2,points:&[Point{lat:27.72,lon:85.32},Point{lat:27.63,lon:85.52},Point{lat:27.66,lon:85.78},Point{lat:27.73,lon:86.02},Point{lat:27.82,lon:86.28}]},
    RoadPath{name:"BP Highway",class:2,points:&[Point{lat:27.72,lon:85.32},Point{lat:27.45,lon:85.48},Point{lat:27.25,lon:85.62},Point{lat:27.10,lon:85.80},Point{lat:26.99,lon:85.92}]},
    RoadPath{name:"Tribhuvan Highway",class:2,points:&[Point{lat:27.72,lon:85.32},Point{lat:27.57,lon:85.16},Point{lat:27.43,lon:85.03},Point{lat:27.30,lon:84.95},Point{lat:27.43,lon:84.88}]},
    RoadPath{name:"Siddhartha Highway",class:2,points:&[Point{lat:28.20,lon:83.98},Point{lat:28.05,lon:83.75},Point{lat:27.88,lon:83.55},Point{lat:27.76,lon:83.48},Point{lat:27.60,lon:83.46},Point{lat:27.50,lon:83.45}]},
    RoadPath{name:"Karnali Highway",class:3,points:&[Point{lat:28.60,lon:81.63},Point{lat:28.82,lon:81.72},Point{lat:29.05,lon:81.92},Point{lat:29.27,lon:82.18}]},
    RoadPath{name:"Mid-Hill west",class:3,points:&[Point{lat:29.25,lon:80.60},Point{lat:28.95,lon:81.20},Point{lat:28.72,lon:82.10},Point{lat:28.55,lon:83.00},Point{lat:28.30,lon:83.70}]},
    RoadPath{name:"Mid-Hill east",class:3,points:&[Point{lat:28.30,lon:83.70},Point{lat:28.10,lon:84.50},Point{lat:27.95,lon:85.20},Point{lat:27.75,lon:86.00},Point{lat:27.55,lon:86.80},Point{lat:27.20,lon:87.50}]},
    RoadPath{name:"Pasang Lhamu Highway",class:3,points:&[Point{lat:27.72,lon:85.32},Point{lat:27.92,lon:85.18},Point{lat:28.10,lon:85.25},Point{lat:28.18,lon:85.40},Point{lat:28.25,lon:85.55}]},
    RoadPath{name:"Jumla-Rara road",class:4,points:&[Point{lat:29.27,lon:82.18},Point{lat:29.38,lon:82.10},Point{lat:29.48,lon:82.12},Point{lat:29.53,lon:82.09}]},
    RoadPath{name:"Surkhet-Dailekh road",class:4,points:&[Point{lat:28.60,lon:81.63},Point{lat:28.72,lon:81.68},Point{lat:28.84,lon:81.71}]},
    RoadPath{name:"Jomsom-Muktinath road",class:4,points:&[Point{lat:28.78,lon:83.72},Point{lat:28.83,lon:83.85},Point{lat:28.86,lon:83.92},Point{lat:28.82,lon:83.97}]},
    RoadPath{name:"Annapurna Circuit trail",class:5,points:&[Point{lat:28.23,lon:84.38},Point{lat:28.48,lon:84.25},Point{lat:28.66,lon:84.02},Point{lat:28.78,lon:83.72},Point{lat:28.88,lon:83.60},Point{lat:28.70,lon:83.95}]},
    RoadPath{name:"Everest approach trail",class:5,points:&[Point{lat:27.69,lon:86.73},Point{lat:27.75,lon:86.72},Point{lat:27.81,lon:86.71},Point{lat:27.88,lon:86.82},Point{lat:27.93,lon:86.84},Point{lat:27.99,lon:86.93}]},
    RoadPath{name:"Langtang valley trail",class:5,points:&[Point{lat:28.16,lon:85.36},Point{lat:28.18,lon:85.43},Point{lat:28.20,lon:85.50},Point{lat:28.23,lon:85.58},Point{lat:28.25,lon:85.62}]},
];

#[derive(Clone)]
struct AtlasFields {
    peak_relief_m: Vec<f32>, basin_cut_m: Vec<f32>, river_cut_m: Vec<f32>,
    settlement_strength: Vec<u8>, forest_density: Vec<u8>, cultivation: Vec<u8>, conservation: Vec<u8>, rain_delta_mm: Vec<i16>,
    temp_delta_x10: Vec<i8>, cold_snow_boost: Vec<u8>,
    lake_mask: Vec<u8>, lake_surface_m: Vec<u16>, lake_depth_m: Vec<u8>,
    river_dir: Vec<u8>, river_order: Vec<u8>, river_distance_m: Vec<u16>,
    road_mask: Vec<u8>, road_bearing: Vec<u8>, road_offset_q: Vec<i8>, road_class: Vec<u8>,
}

impl AtlasFields {
    fn new(count: usize) -> Self {
        Self {
            peak_relief_m: vec![0.0;count], basin_cut_m: vec![0.0;count], river_cut_m: vec![0.0;count],
            settlement_strength: vec![0;count], forest_density: vec![0;count], cultivation: vec![0;count], conservation: vec![0;count], rain_delta_mm: vec![0;count],
            temp_delta_x10: vec![0;count], cold_snow_boost: vec![0;count],
            lake_mask: vec![0;count], lake_surface_m: vec![0;count], lake_depth_m: vec![0;count],
            river_dir: vec![NO_FLOW;count], river_order: vec![0;count], river_distance_m: vec![u16::MAX;count],
            road_mask: vec![0;count], road_bearing: vec![0;count], road_offset_q: vec![0;count], road_class: vec![0;count],
        }
    }
}

#[inline]
fn progress(stage: &str, completed: usize, total: usize) {
    if total == 0 {
        return;
    }
    // The generation loops call this once per raster row. Throttle terminal
    // updates to roughly 1% increments to avoid excessive I/O overhead.
    let interval = (total / 100).max(1);
    if completed != total && completed % interval != 0 {
        return;
    }
    let percent = completed.saturating_mul(100) / total;
    print!("\r[WMAKE] {stage}: {percent:3}% ({completed}/{total})");
    let _ = std::io::stdout().flush();
}

fn feature_window(lat:f64,lon:f64,rx_km:f64,ry_km:f64,_min_lat:f64,max_lat:f64,min_lon:f64,_max_lon:f64,
    dlat:f64,dlon:f64,nx:usize,ny:usize)->(usize,usize,usize,usize) {
    let lat_pad=ry_km*3.0/111.132;
    let lon_pad=rx_km*3.0/(111.32*lat.to_radians().cos().abs().max(0.1));
    let c0=(((lon-lon_pad-min_lon)/dlon).floor() as isize).clamp(0,nx as isize-1) as usize;
    let c1=(((lon+lon_pad-min_lon)/dlon).ceil() as isize).clamp(0,nx as isize-1) as usize;
    let r0=(((max_lat-(lat+lat_pad))/dlat).floor() as isize).clamp(0,ny as isize-1) as usize;
    let r1=(((max_lat-(lat-lat_pad))/dlat).ceil() as isize).clamp(0,ny as isize-1) as usize;
    (r0.min(r1),r0.max(r1),c0.min(c1),c0.max(c1))
}

fn stamp_field(field:&mut [f32],nx:usize,ny:usize,min_lat:f64,max_lat:f64,min_lon:f64,dlat:f64,dlon:f64,
    lat:f64,lon:f64,rx:f64,ry:f64,amount:f32,additive:bool) {
    let (r0,r1,c0,c1)=feature_window(lat,lon,rx,ry,min_lat,max_lat,min_lon,min_lon+(nx as f64)*dlon,dlat,dlon,nx,ny);
    let cos_lat=lat.to_radians().cos().abs().max(0.1);
    for row in r0..=r1 {
        let plat=max_lat-(row as f64+0.5)*dlat;
        let dy=(plat-lat)*111.132;
        for col in c0..=c1 {
            let plon=min_lon+(col as f64+0.5)*dlon;
            let dx=(plon-lon)*111.32*cos_lat;
            let q=(dx/rx.max(0.25)).powi(2)+(dy/ry.max(0.25)).powi(2);
            if q>9.0 {continue;}
            let value=amount*(-0.5*q).exp() as f32;
            let slot=&mut field[row*nx+col];
            if additive {*slot+=value;} else {*slot=(*slot).max(value);}
        }
    }
}

#[inline]
fn stamp_u8_max(field:&mut [u8],nx:usize,ny:usize,min_lat:f64,max_lat:f64,min_lon:f64,dlat:f64,dlon:f64,
    lat:f64,lon:f64,rx:f64,ry:f64,amount:f32) {
    let (r0,r1,c0,c1)=feature_window(lat,lon,rx,ry,min_lat,max_lat,min_lon,min_lon+nx as f64*dlon,dlat,dlon,nx,ny);
    let cos=lat.to_radians().cos().abs().max(0.1);
    for row in r0..=r1 {
        let dy=(max_lat-(row as f64+0.5)*dlat-lat)*111.132;
        for col in c0..=c1 {
            let dx=(min_lon+(col as f64+0.5)*dlon-lon)*111.32*cos;
            let q=(dx/rx.max(0.25)).powi(2)+(dy/ry.max(0.25)).powi(2);
            if q>9.0 {continue;}
            let v=(amount*((-0.5*q).exp() as f32)).round().clamp(0.0,255.0) as u8;
            let slot=&mut field[row*nx+col]; *slot=(*slot).max(v);
        }
    }
}

fn stamp_i16_add(field:&mut [i16],nx:usize,ny:usize,min_lat:f64,max_lat:f64,min_lon:f64,dlat:f64,dlon:f64,
    lat:f64,lon:f64,rx:f64,ry:f64,amount:f32) {
    let (r0,r1,c0,c1)=feature_window(lat,lon,rx,ry,min_lat,max_lat,min_lon,min_lon+nx as f64*dlon,dlat,dlon,nx,ny);
    let cos=lat.to_radians().cos().abs().max(0.1);
    for row in r0..=r1 {
        let dy=(max_lat-(row as f64+0.5)*dlat-lat)*111.132;
        for col in c0..=c1 {
            let dx=(min_lon+(col as f64+0.5)*dlon-lon)*111.32*cos;
            let q=(dx/rx.max(0.25)).powi(2)+(dy/ry.max(0.25)).powi(2);
            if q>9.0 {continue;}
            let v=(amount*((-0.5*q).exp() as f32)).round().clamp(-1200.0,1200.0) as i16;
            let slot=&mut field[row*nx+col]; *slot=(*slot).saturating_add(v);
        }
    }
}

fn stamp_i8_add(field:&mut [i8],nx:usize,ny:usize,min_lat:f64,max_lat:f64,min_lon:f64,dlat:f64,dlon:f64,
    lat:f64,lon:f64,rx:f64,ry:f64,amount:f32) {
    let (r0,r1,c0,c1)=feature_window(lat,lon,rx,ry,min_lat,max_lat,min_lon,min_lon+nx as f64*dlon,dlat,dlon,nx,ny);
    let cos=lat.to_radians().cos().abs().max(0.1);
    for row in r0..=r1 {
        let dy=(max_lat-(row as f64+0.5)*dlat-lat)*111.132;
        for col in c0..=c1 {
            let dx=(min_lon+(col as f64+0.5)*dlon-lon)*111.32*cos;
            let q=(dx/rx.max(0.25)).powi(2)+(dy/ry.max(0.25)).powi(2);
            if q>9.0 {continue;}
            let v=(amount*((-0.5*q).exp() as f32)).round().clamp(-100.0,100.0) as i8;
            let slot=&mut field[row*nx+col]; *slot=(*slot).saturating_add(v);
        }
    }
}

fn local_xz(lat:f64,lon:f64,ref_lat:f64)->(f64,f64) {
    (lon*111.32*ref_lat.to_radians().cos(),-lat*111.132)
}

#[inline]
fn segment_metrics(px:f64,pz:f64,ax:f64,az:f64,bx:f64,bz:f64)->(f64,f64,f64,f64) {
    let vx=bx-ax; let vz=bz-az; let wx=px-ax; let wz=pz-az;
    let denom=vx*vx+vz*vz;
    let t=if denom>1.0e-12 {((wx*vx+wz*vz)/denom).clamp(0.0,1.0)} else {0.0};
    let qx=ax+vx*t; let qz=az+vz*t;
    let inv=if denom>1.0e-12 {denom.sqrt().recip()} else {0.0};
    let nx=-vz*inv; let nz=vx*inv;
    ((px-qx).hypot(pz-qz),(px-qx)*nx+(pz-qz)*nz,vx,vz)
}

fn d8_from_vector(vx:f64,vz:f64)->u8 {
    let norm=vx.hypot(vz).max(1.0e-9);
    let mut best=(f64::NEG_INFINITY,NO_FLOW);
    for (i,(dx,dz)) in D8.iter().copied().enumerate() {
        let dn=if dx!=0 && dz!=0 {std::f64::consts::SQRT_2} else {1.0};
        let score=(vx*dx as f64+vz*dz as f64)/(norm*dn);
        if score>best.0 {best=(score,i as u8);}
    }
    best.1
}

fn rasterize_rivers(atlas:&mut AtlasFields,nx:usize,ny:usize,max_lat:f64,min_lon:f64,dlat:f64,dlon:f64,cell_m:f64) {
    for path in RIVER_PATHS {
        for pair in path.points.windows(2) {
            let a=pair[0]; let b=pair[1]; let ref_lat=(a.lat+b.lat)*0.5;
            let (ax,az)=local_xz(a.lat,a.lon,ref_lat); let (bx,bz)=local_xz(b.lat,b.lon,ref_lat);
            let pad=path.valley_width_km+cell_m/1000.0*1.5;
            let lat_pad=pad/111.132; let lon_pad=pad/(111.32*ref_lat.to_radians().cos().abs().max(0.1));
            let c0=(((a.lon.min(b.lon)-lon_pad-min_lon)/dlon).floor() as isize).clamp(0,nx as isize-1) as usize;
            let c1=(((a.lon.max(b.lon)+lon_pad-min_lon)/dlon).ceil() as isize).clamp(0,nx as isize-1) as usize;
            let r0=(((max_lat-(a.lat.max(b.lat)+lat_pad))/dlat).floor() as isize).clamp(0,ny as isize-1) as usize;
            let r1=(((max_lat-(a.lat.min(b.lat)-lat_pad))/dlat).ceil() as isize).clamp(0,ny as isize-1) as usize;
            let dir=d8_from_vector(bx-ax,bz-az);
            for row in r0.min(r1)..=r0.max(r1) {
                let lat=max_lat-(row as f64+0.5)*dlat;
                for col in c0.min(c1)..=c0.max(c1) {
                    let lon=min_lon+(col as f64+0.5)*dlon;
                    let (px,pz)=local_xz(lat,lon,ref_lat);
                    let (dist,_,_,_)=segment_metrics(px,pz,ax,az,bx,bz);
                    if dist>pad {continue;}
                    let i=row*nx+col;
                    let cut=path.valley_depth_m*(-dist/path.valley_width_km.max(0.1)*1.15).exp();
                    atlas.river_cut_m[i]=atlas.river_cut_m[i].max(cut as f32);
                    let core=path.half_width_km.max(cell_m/1000.0*0.72);
                    if dist<=core {
                        atlas.river_distance_m[i]=atlas.river_distance_m[i].min((dist*1000.0).round().clamp(0.0,65535.0) as u16);
                        atlas.river_dir[i]=dir;
                        atlas.river_order[i]=atlas.river_order[i].max(path.order);
                    }
                }
            }
        }
    }
}

fn rasterize_roads(atlas:&mut AtlasFields,nx:usize,ny:usize,max_lat:f64,min_lon:f64,dlat:f64,dlon:f64,cell_m:f64) {
    let corridor_km=(cell_m*1.45/1000.0).max(0.45);
    for path in ROAD_PATHS {
        for pair in path.points.windows(2) {
            let a=pair[0]; let b=pair[1]; let ref_lat=(a.lat+b.lat)*0.5;
            let (ax,az)=local_xz(a.lat,a.lon,ref_lat); let (bx,bz)=local_xz(b.lat,b.lon,ref_lat);
            let lat_pad=corridor_km/111.132; let lon_pad=corridor_km/(111.32*ref_lat.to_radians().cos().abs().max(0.1));
            let c0=(((a.lon.min(b.lon)-lon_pad-min_lon)/dlon).floor() as isize).clamp(0,nx as isize-1) as usize;
            let c1=(((a.lon.max(b.lon)+lon_pad-min_lon)/dlon).ceil() as isize).clamp(0,nx as isize-1) as usize;
            let r0=(((max_lat-(a.lat.max(b.lat)+lat_pad))/dlat).floor() as isize).clamp(0,ny as isize-1) as usize;
            let r1=(((max_lat-(a.lat.min(b.lat)-lat_pad))/dlat).ceil() as isize).clamp(0,ny as isize-1) as usize;
            let vx=bx-ax; let vz=bz-az;
            let bearing=(((vz.atan2(vx)+std::f64::consts::TAU)%std::f64::consts::TAU)/std::f64::consts::TAU*255.0).round() as u8;
            for row in r0.min(r1)..=r0.max(r1) {
                let lat=max_lat-(row as f64+0.5)*dlat;
                for col in c0.min(c1)..=c0.max(c1) {
                    let lon=min_lon+(col as f64+0.5)*dlon;
                    let (px,pz)=local_xz(lat,lon,ref_lat);
                    let (dist,signed,_,_)=segment_metrics(px,pz,ax,az,bx,bz);
                    if dist>corridor_km {continue;}
                    let i=row*nx+col;
                    let old_distance=(atlas.road_offset_q[i] as f64).abs()*0.005;
                    if atlas.road_mask[i]==0 || dist<old_distance {
                        atlas.road_mask[i]=1;
                        atlas.road_bearing[i]=bearing;
                        atlas.road_offset_q[i]=(signed*200.0).round().clamp(-127.0,127.0) as i8;
                        atlas.road_class[i]=if atlas.road_class[i]==0 {path.class} else {atlas.road_class[i].min(path.class)};
                    }
                }
            }
        }
    }
}

fn expand_nepal_atlas(nx:usize,ny:usize,min_lat:f64,max_lat:f64,min_lon:f64,dlat:f64,dlon:f64,cell_m:f64)->AtlasFields {
    let count=nx*ny; let mut a=AtlasFields::new(count);
    for s in MOUNTAIN_SYSTEMS {
        stamp_field(&mut a.peak_relief_m,nx,ny,min_lat,max_lat,min_lon,dlat,dlon,s.lat,s.lon,s.rx_km,s.ry_km,s.strength,false);
    }
    for s in SETTLEMENTS {
        stamp_u8_max(&mut a.settlement_strength,nx,ny,min_lat,max_lat,min_lon,dlat,dlon,
            s.lat,s.lon,s.rx_km,s.ry_km,s.strength*255.0);
    }
    for s in FORESTS {
        stamp_u8_max(&mut a.forest_density,nx,ny,min_lat,max_lat,min_lon,dlat,dlon,
            s.lat,s.lon,s.rx_km,s.ry_km,s.strength*255.0);
    }
    for s in AGRICULTURE_ZONES {
        stamp_u8_max(&mut a.cultivation,nx,ny,min_lat,max_lat,min_lon,dlat,dlon,
            s.lat,s.lon,s.rx_km,s.ry_km,s.strength*255.0);
    }
    for s in PROTECTED_AREAS {
        stamp_u8_max(&mut a.conservation,nx,ny,min_lat,max_lat,min_lon,dlat,dlon,
            s.lat,s.lon,s.rx_km,s.ry_km,s.strength*255.0);
    }
    for s in BASINS {
        stamp_field(&mut a.basin_cut_m,nx,ny,min_lat,max_lat,min_lon,dlat,dlon,s.lat,s.lon,s.rx_km,s.ry_km,s.cut_m,false);
    }
    for s in PASSES {
        stamp_field(&mut a.basin_cut_m,nx,ny,min_lat,max_lat,min_lon,dlat,dlon,s.lat,s.lon,s.rx_km,s.ry_km,s.cut_m,true);
    }
    for s in CLIMATE_SEEDS {
        stamp_i16_add(&mut a.rain_delta_mm,nx,ny,min_lat,max_lat,min_lon,dlat,dlon,
            s.lat,s.lon,s.rx_km,s.ry_km,s.rain_delta_mm);
        stamp_i8_add(&mut a.temp_delta_x10,nx,ny,min_lat,max_lat,min_lon,dlat,dlon,
            s.lat,s.lon,s.rx_km,s.ry_km,s.temp_delta_c*10.0);
        stamp_u8_max(&mut a.cold_snow_boost,nx,ny,min_lat,max_lat,min_lon,dlat,dlon,
            s.lat,s.lon,s.rx_km,s.ry_km,s.snow_boost*255.0);
    }
    for lake in LAKES {
        let (r0,r1,c0,c1)=feature_window(lake.lat,lake.lon,lake.rx_km,lake.ry_km,min_lat,max_lat,min_lon,min_lon+nx as f64*dlon,dlat,dlon,nx,ny);
        let cos=lake.lat.to_radians().cos().abs().max(0.1);
        for row in r0..=r1 {
            let lat=max_lat-(row as f64+0.5)*dlat;
            let dy=(lat-lake.lat)*111.132/lake.ry_km.max(0.25);
            for col in c0..=c1 {
                let lon=min_lon+(col as f64+0.5)*dlon;
                let dx=(lon-lake.lon)*111.32*cos/lake.rx_km.max(0.25);
                let irregular=0.91+value_noise(lon*90.0,lat*90.0,PROFILE_SEED^0x1A6E)*0.08;
                if dx*dx+dy*dy>irregular*irregular {continue;}
                let i=row*nx+col; a.lake_mask[i]=1; a.lake_surface_m[i]=lake.surface_m; a.lake_depth_m[i]=lake.depth_m;
            }
        }
    }
    rasterize_rivers(&mut a,nx,ny,max_lat,min_lon,dlat,dlon,cell_m);
    rasterize_roads(&mut a,nx,ny,max_lat,min_lon,dlat,dlon,cell_m);
    let settlements=a.settlement_strength.iter().filter(|&&v|v>24).count();
    let forests=a.forest_density.iter().filter(|&&v|v>32).count();
    let cultivated=a.cultivation.iter().filter(|&&v|v>40).count();
    let protected=a.conservation.iter().filter(|&&v|v>40).count();
    let lakes=a.lake_mask.iter().filter(|&&v|v!=0).count();
    let rivers=a.river_dir.iter().filter(|&&v|v!=NO_FLOW).count();
    let roads=a.road_mask.iter().filter(|&&v|v!=0).count();
    println!("[ATLAS] {} mountain controls, {} settlement anchors, {} lake/wetland seeds, {} forest zones, {} cultivated zones, {} protected landscapes, {} climate pockets, {} basins, {} passes, {} river corridors and {} road/trail corridors.",
        MOUNTAIN_SYSTEMS.len()+PEAKS.len(),SETTLEMENTS.len(),LAKES.len(),FORESTS.len(),AGRICULTURE_ZONES.len(),PROTECTED_AREAS.len(),CLIMATE_SEEDS.len(),BASINS.len(),PASSES.len(),RIVER_PATHS.len(),ROAD_PATHS.len());
    println!("[ATLAS] Expanded fields: {settlements} settlement cells, {forests} forest cells, {cultivated} cultivated cells, {protected} conservation cells, {lakes} water cells, {rivers} seeded river cells and {roads} road cells.");
    a
}

#[derive(Clone, Copy)]
struct Cell {
    elevation: u16,
    biome: u8,
    climate: u8,
    moisture: u8,
    slope: u8,
    settlement: u8,
    geology: u8,
    flags: u8,
    landform: u8,
    roughness: u8,
    aspect: u8,
    stream_distance_m: u16,
    precipitation_mm: u16,
    temperature_x10: i16,
    snow_persistence: u8,
    vegetation: u8,
    flow_log2: u8,
    flow_dir: u8,
    river_order: u8,
    soil: u8,
    curvature: i8,
    tpi: i8,
    tectonic_zone: u8,
    erosion: u8,
    flow_accumulation: u32,
    road_bearing: u8,
    road_offset_q: i8,
    road_class: u8,
    water_depth_m: u8,
}

impl Cell {
    fn outside() -> Self {
        Self {
            elevation: 0,
            biome: biome::OUTSIDE,
            climate: 0,
            moisture: 0,
            slope: 0,
            settlement: 0,
            geology: 0,
            flags: 0,
            landform: landform::UNKNOWN,
            roughness: 0,
            aspect: 255,
            stream_distance_m: u16::MAX,
            precipitation_mm: 0,
            temperature_x10: 0,
            snow_persistence: 0,
            vegetation: 0,
            flow_log2: 0,
            flow_dir: NO_FLOW,
            river_order: 0,
            soil: 0,
            curvature: 0,
            tpi: 0,
            tectonic_zone: 0,
            erosion: 0,
            flow_accumulation: 0,
            road_bearing: 0,
            road_offset_q: 0,
            road_class: 0,
            water_depth_m: 0,
        }
    }

    fn write(self, out: &mut [u8; RECORD_SIZE]) {
        out[0..2].copy_from_slice(&self.elevation.to_le_bytes());
        out[2] = self.biome;
        out[3] = self.climate;
        out[4] = self.moisture;
        out[5] = self.slope;
        out[6] = self.settlement;
        out[7] = self.geology;
        out[8] = self.flags;
        out[9] = self.landform;
        out[10] = self.roughness;
        out[11] = if self.flags & FLAG_ROAD != 0 { self.road_bearing } else { self.aspect };
        out[12..14].copy_from_slice(&self.stream_distance_m.to_le_bytes());
        out[14..16].copy_from_slice(&self.precipitation_mm.to_le_bytes());
        out[16..18].copy_from_slice(&self.temperature_x10.to_le_bytes());
        out[18] = self.snow_persistence;
        out[19] = self.vegetation;
        out[20] = self.flow_log2;
        out[21] = self.flow_dir;
        out[22] = self.river_order;
        out[23] = if self.flags & FLAG_WATERBODY != 0 { self.water_depth_m } else { self.soil };
        out[24] = if self.flags & FLAG_ROAD != 0 { self.road_offset_q as u8 } else { self.curvature as u8 };
        out[25] = if self.flags & FLAG_ROAD != 0 { self.road_class } else { self.tpi as u8 };
        out[26] = self.tectonic_zone;
        out[27] = self.erosion;
        out[28..32].copy_from_slice(&self.flow_accumulation.to_le_bytes());
    }
}

/// Entry point used by `main.rs` for `--wmake <country>`.
pub fn build_country(country: &str) -> Result<PathBuf, Box<dyn Error>> {
    match country.trim().to_ascii_lowercase().as_str() {
        "nepal" | "np" => build_nepal(),
        other => Err(format!(
            "WMAKE has no profile for '{other}'. Available profiles: Nepal"
        )
        .into()),
    }
}

fn build_nepal() -> Result<PathBuf, Box<dyn Error>> {
    const MIN_LAT: f64 = 26.30;
    const MAX_LAT: f64 = 30.50;
    const MIN_LON: f64 = 80.00;
    const MAX_LON: f64 = 88.25;

    let mean_lat = (MIN_LAT + MAX_LAT) * 0.5;
    let metres_per_degree_lon = 111_320.0 * mean_lat.to_radians().cos();
    let width_m = (MAX_LON - MIN_LON) * metres_per_degree_lon;
    let height_m = (MAX_LAT - MIN_LAT) * 111_132.0;
    let nx = (width_m / CELL_METERS).ceil() as usize;
    let ny = (height_m / CELL_METERS).ceil() as usize;
    let count = nx.checked_mul(ny).ok_or("grid dimensions overflow")?;
    if count as u64 > MAX_RASTER_CELLS {
        return Err(format!("grid has {count} cells; limit is {MAX_RASTER_CELLS}").into());
    }

    let dlat = (MAX_LAT - MIN_LAT) / ny as f64;
    let dlon = (MAX_LON - MIN_LON) / nx as f64;
    let cell_x_m = dlon * metres_per_degree_lon;
    let cell_y_m = dlat * 111_132.0;
    let cell_m = (cell_x_m + cell_y_m) * 0.5;

    println!("[WMAKE] v5 OFFLINE NEPAL ATLAS + PROCEDURAL EXPANSION ENGINE");
    println!("[WMAKE] No downloads, no network, no Python, no GDAL, no external datasets.");
    println!("[WMAKE] Grid: {nx} x {ny} = {count} cells at {:.0} m nominal resolution.", cell_m);
    println!("[WMAKE] No source downloads, no network, no external GIS files. Every anchor is embedded in Rust.");
    println!("[WMAKE] Expanding named settlements, mountain systems, lake basins, forest belts, local climates, rivers, roads and passes...");

    // PASS 1: expand the embedded atlas into influence fields, then synthesize terrain.
    let atlas = expand_nepal_atlas(nx, ny, MIN_LAT, MAX_LAT, MIN_LON, dlat, dlon, cell_m);
    let mut cells = Vec::with_capacity(count);
    let mut inside_count = 0_u64;
    let mut min_elev = u16::MAX;
    let mut max_elev = 0_u16;
    for row in 0..ny {
        let lat = MAX_LAT - (row as f64 + 0.5) * dlat;
        for col in 0..nx {
            let lon = MIN_LON + (col as f64 + 0.5) * dlon;
            let cell = synthesize_base_cell(lat, lon, mean_lat, row * nx + col, &atlas);
            if cell.flags & FLAG_INSIDE != 0 {
                inside_count += 1;
                min_elev = min_elev.min(cell.elevation);
                max_elev = max_elev.max(cell.elevation);
            }
            cells.push(cell);
        }
        progress("terrain", row + 1, ny);
    }
    println!();
    if inside_count == 0 {
        return Err("embedded Nepal boundary generated no interior cells".into());
    }
    println!("[WMAKE] Embedded mask: {inside_count} cells; synthetic elevation range {min_elev}..{max_elev} m");

    // PASS 2: depression-aware flow routing. All drainage is inferred from
    // the generated elevation surface; no river files or external vectors.
    println!("[WMAKE] Pass 3/6: priority-flood + D8 drainage + Strahler ordering...");
    let (filled, flow_dir) = priority_flood(&cells, nx, ny)?;
    let (flow_accum, stream_order) = accumulate_flow(&cells, &filled, &flow_dir, nx, ny);
    let cell_area_m2 = cell_x_m * cell_y_m;
    let stream_threshold = (8_000_000.0 / cell_area_m2).ceil().max(1.0) as u32;
    let major_threshold = (256_000_000.0 / cell_area_m2).ceil().max(1.0) as u32;
    let mut channel = vec![false; count];
    let mut major_channel = vec![false; count];
    for i in 0..count {
        if cells[i].flags & FLAG_INSIDE == 0 { continue; }
        channel[i] = flow_accum[i] >= stream_threshold || cells[i].flags & FLAG_CHANNEL != 0;
        major_channel[i] = flow_accum[i] >= major_threshold || stream_order[i] >= 4
            || cells[i].flags & FLAG_MAJOR_CHANNEL != 0;
    }
    println!("[WMAKE] Derived {} channel cells; main-channel threshold {:.1} km².",
        channel.iter().filter(|&&v| v).count(), major_threshold as f64 * cell_area_m2 / 1_000_000.0);

    // PASS 3: channel distance, floodplain context and valley proximity.
    println!("[WMAKE] Pass 4/6: channel-distance field and floodplain context...");
    let stream_distance = distance_to_channels(&cells, &channel, nx, ny, cell_m as u32);

    // PASS 4: terrain derivatives and ecological/climate inference.
    println!("[WMAKE] Pass 5/6: slope/aspect/curvature/TPI + climate + biomes + soils...");
    for row in 0..ny {
        for col in 0..nx {
            let i = row * nx + col;
            if cells[i].flags & FLAG_INSIDE == 0 { continue; }
            let mut derived = cells[i];
            derive_cell(
                &mut derived, i, row, col, nx, ny, &cells, &filled, &flow_dir,
                &flow_accum, &stream_order, &stream_distance, &channel,
                &major_channel, cell_m, &atlas,
            );
            cells[i] = derived;
        }
        progress("world systems", row + 1, ny);
    }
    println!();

    drop(filled);
    drop(flow_dir);
    drop(flow_accum);
    drop(stream_order);
    drop(stream_distance);
    drop(channel);
    drop(major_channel);
    drop(atlas);

    // PASS 5: atomic single-file BMAP output.
    println!("[WMAKE] Pass 6/6: writing BMAP v2...");
    let output = PathBuf::from("Nepal.bmap");
    let temp = output.with_extension("bmap.tmp");
    let file = File::create(&temp)?;
    let mut writer = BufWriter::with_capacity(2 * 1024 * 1024, file);
    let flags = (1 << 0) | (1 << 1) | (1 << 4); // synthetic + derived hydrology + inferred systems
    write_header(
        &mut writer, MIN_LAT, MAX_LAT, MIN_LON, MAX_LON,
        nx as u32, ny as u32, inside_count, cell_m as f32,
        flags, "NEPAL-ATLAS-v5",
    )?;

    let mut record = [0_u8; RECORD_SIZE];
    for (i, cell) in cells.into_iter().enumerate() {
        cell.write(&mut record);
        writer.write_all(&record)?;
        if (i + 1) % (nx * 64) == 0 || i + 1 == count {
            print!("\r[WMAKE] writing {:6.2}%", (i + 1) as f64 * 100.0 / count as f64);
            std::io::stdout().flush()?;
        }
    }
    writer.flush()?;
    let file = writer.into_inner().map_err(|e| e.into_error())?;
    file.sync_all()?;
    drop(file);
    fs::rename(&temp, &output)?;

    let bytes = fs::metadata(&output)?.len();
    println!("\n[WMAKE] Created {} ({:.2} MiB)", output.display(), bytes as f64 / 1_048_576.0);
    println!("[WMAKE] Entire world profile generated from embedded constants and deterministic Rust engines.");
    println!("[WMAKE] No source data was downloaded or read from disk.");
    println!("[WMAKE] BMAP v2 compatibility: 128-byte header, 32-byte records.");
    println!("[WMAKE] Reminder: procedural geographic approximation, not surveyed Nepal elevations.");
    Ok(output)
}

fn synthesize_base_cell(lat: f64, lon: f64, mean_lat: f64, index: usize, atlas: &AtlasFields) -> Cell {
    if !inside_polygon(lat, lon, NEPAL_BORDER) {
        return Cell::outside();
    }

    // A local metric coordinate system makes noise wavelength independent of
    // latitude/longitude degrees and keeps east-west features at sane scales.
    let x_km = (lon - 80.0) * 111.32 * mean_lat.to_radians().cos();
    let y_km = (30.5 - lat) * 111.132;
    let north_edge = 30.42 - (lon - 80.05) * 0.33 + 0.075 * ((lon - 83.0) * 1.15).sin();
    let south_edge = 26.34 + 0.035 * ((lon - 84.0) * 0.9).sin();
    let northness = ((lat - south_edge) / (north_edge - south_edge).max(0.8)).clamp(0.0, 1.0);
    let eastness = ((lon - 80.0) / 8.25).clamp(0.0, 1.0);

    // Domain warp bends the range grain instead of producing straight noise bands.
    let warp_x = fbm(x_km * 0.010, y_km * 0.010, PROFILE_SEED ^ 0x10A, 3) * 22.0;
    let warp_y = fbm(x_km * 0.010, y_km * 0.010, PROFILE_SEED ^ 0x10B, 3) * 15.0;
    let wx = x_km + warp_x;
    let wy = y_km + warp_y;
    let broad = fbm(wx * 0.0045, wy * 0.0045, PROFILE_SEED ^ 0x201, 5);
    let medium = fbm(wx * 0.017, wy * 0.017, PROFILE_SEED ^ 0x302, 5);
    let fine = fbm(wx * 0.065, wy * 0.065, PROFILE_SEED ^ 0x403, 4);
    let micro = fbm(wx * 0.19, wy * 0.19, PROFILE_SEED ^ 0x504, 3);
    let ridges = ridged_fbm(wx * 0.012, wy * 0.012, PROFILE_SEED ^ 0x605, 5);

    // Nepal's broad south-to-north physiographic transition.  Separate
    // structural bands avoid treating the whole country as one mountain ramp.
    let belt_base = if northness < 0.105 {
        105.0 + northness * 1_050.0 + broad * 35.0
    } else if northness < 0.205 {
        let t = smooth((northness - 0.105) / 0.10);
        220.0 + t * 1_050.0 + broad * 100.0 + medium * 65.0
    } else if northness < 0.405 {
        let t = smooth((northness - 0.205) / 0.20);
        650.0 + t * 1_700.0 + broad * 260.0 + medium * 140.0
    } else if northness < 0.635 {
        let t = smooth((northness - 0.405) / 0.23);
        1_500.0 + t * 1_550.0 + broad * 390.0 + medium * 190.0
    } else if northness < 0.835 {
        let t = smooth((northness - 0.635) / 0.20);
        2_850.0 + t * 2_350.0 + broad * 600.0 + medium * 300.0
    } else {
        let t = smooth((northness - 0.835) / 0.165);
        4_300.0 + t * 700.0 + broad * 650.0 + medium * 320.0
    };

    // Longitudinal high-Himalayan crest zone, with a slightly irregular arc.
    let crest_lat = south_edge + (north_edge - south_edge) * 0.86
        + 0.10 * (lon * 2.7).sin() + 0.045 * (lon * 6.9).sin();
    let crest_km = (lat - crest_lat).abs() * 111.132;
    let great_himalaya = (-(crest_km / 18.0).powi(2)).exp();
    let lesser_himalaya = (-( ((northness - 0.48) / 0.105).powi(2) )).exp();
    let siwalik_ridges = (-( ((northness - 0.155) / 0.035).powi(2) )).exp();

    let mut elevation = belt_base
        + great_himalaya * (1_250.0 + ridges.max(0.0) * 1_350.0)
        + lesser_himalaya * ridges.max(0.0) * 560.0
        + siwalik_ridges * ridges.max(0.0) * 240.0
        + broad * (70.0 + northness * 250.0)
        + medium * (24.0 + northness * 145.0)
        + fine * (8.0 + northness * 75.0)
        + micro * (2.0 + northness * 18.0);

    // Regional highlands and basins: broad, softened influences rather than
    // point-shaped mountains.  Their purpose is to establish regional relief.
    elevation += gaussian_geo(lat, lon, 29.15, 82.95, 0.62, 0.38) * 620.0; // Dolpo
    elevation += gaussian_geo(lat, lon, 29.25, 84.05, 0.52, 0.34) * 560.0; // Mustang
    elevation += gaussian_geo(lat, lon, 27.95, 82.25, 0.65, 0.34) * 360.0; // west highlands
    elevation += gaussian_geo(lat, lon, 27.95, 86.15, 0.42, 0.30) * 380.0; // east highlands

    // Kathmandu and Pokhara basins are broad topographic depressions inside
    // otherwise mountainous terrain; this is not a literal basin DEM.
    elevation -= gaussian_geo(lat, lon, 27.72, 85.32, 0.105, 0.075) * 440.0;
    elevation -= gaussian_geo(lat, lon, 28.21, 83.99, 0.12, 0.075) * 280.0;
    elevation -= gaussian_geo(lat, lon, 28.66, 83.58, 0.17, 0.09) * 220.0; // Kali Gandaki corridor

    // Hand-set summit controls, softly blended into the surrounding range.
    for peak in PEAKS {
        let km_per_degree_lon = 111.32 * peak.lat.to_radians().cos().abs().max(0.1);
        elevation += gaussian_geo(
            lat, lon, peak.lat, peak.lon,
            peak.radius_x_km / km_per_degree_lon,
            peak.radius_y_km / 111.0,
        ) * peak.amplitude_m;
    }

    elevation += atlas.peak_relief_m[index] as f64;
    elevation -= atlas.basin_cut_m[index] as f64;
    elevation -= atlas.river_cut_m[index] as f64;

    // Orographic valley cuts use a small set of broad corridors.  The later
    // hydrology pass independently discovers a denser drainage network.
    let gorge = gaussian_geo(lat, lon, 28.65, 83.60, 0.085, 0.28);
    let arun = gaussian_geo(lat, lon, 27.55, 87.15, 0.09, 0.28);
    let karnali = gaussian_geo(lat, lon, 28.10, 81.30, 0.10, 0.33);
    let gandaki = gaussian_geo(lat, lon, 27.85, 84.05, 0.095, 0.32);
    elevation -= (gorge * 180.0 + arun * 110.0 + karnali * 90.0 + gandaki * 85.0)
        * (0.45 + northness * 0.55);

    // A subdued west-to-east tectonic/monsoon modulation adds geographic
    // asymmetry so the ridges do not repeat as identical east-west stripes.
    elevation += (eastness - 0.5) * northness * 180.0;
    elevation = elevation.clamp(65.0, 8_848.0);

    let tectonic_zone = if northness < 0.105 { 0 }       // Terai alluvium
        else if northness < 0.205 { 1 }                 // Siwalik / Churia
        else if northness < 0.635 { 2 }                 // Lesser Himalaya
        else if northness < 0.835 { 3 }                 // Higher Himalaya
        else { 4 };                                     // Tethyan / trans-Himalayan

    let geology = if elevation > 5_400.0 { 6 }
        else if tectonic_zone == 0 { 1 }
        else if tectonic_zone == 1 { 2 }
        else if tectonic_zone == 2 { 3 }
        else if tectonic_zone == 3 { 4 }
        else { 5 };

    let mut cell = Cell::outside();
    cell.elevation = elevation.round() as u16;
    cell.flags = FLAG_INSIDE;
    cell.geology = geology;
    cell.tectonic_zone = tectonic_zone;
    cell.flow_dir = NO_FLOW;
    cell.stream_distance_m = u16::MAX;
    if atlas.lake_mask[index] != 0 {
        cell.flags |= FLAG_WATERBODY;
        cell.elevation = atlas.lake_surface_m[index];
        cell.water_depth_m = atlas.lake_depth_m[index];
    }
    if atlas.river_dir[index] != NO_FLOW {
        cell.flags |= FLAG_CHANNEL;
        if atlas.river_order[index] >= 5 { cell.flags |= FLAG_MAJOR_CHANNEL; }
        cell.flow_dir = atlas.river_dir[index];
        cell.river_order = atlas.river_order[index];
        cell.stream_distance_m = atlas.river_distance_m[index];
    }
    if atlas.road_mask[index] != 0 && cell.flags & FLAG_WATERBODY == 0 {
        cell.flags |= FLAG_ROAD;
        cell.road_bearing = atlas.road_bearing[index];
        cell.road_offset_q = atlas.road_offset_q[index];
        cell.road_class = atlas.road_class[index];
    }
    cell
}

fn derive_cell(
    cell: &mut Cell,
    index: usize,
    row: usize,
    col: usize,
    nx: usize,
    ny: usize,
    cells: &[Cell],
    filled: &[u16],
    flow_dir: &[u8],
    flow_accum: &[u32],
    stream_order: &[u8],
    stream_distance: &[u32],
    channel: &[bool],
    major_channel: &[bool],
    cell_m: f64,
    atlas: &AtlasFields,
) {
    let z = cell.elevation as f64;
    // Horn's 3x3 weighted finite-difference operator is less sensitive to
    // single-pixel noise than a two-sample central difference, especially on
    // steep Himalayan slopes.
    let z00 = neighbor_elevation(cells, nx, ny, row as isize - 1, col as isize - 1, z);
    let z01 = neighbor_elevation(cells, nx, ny, row as isize - 1, col as isize, z);
    let z02 = neighbor_elevation(cells, nx, ny, row as isize - 1, col as isize + 1, z);
    let z10 = neighbor_elevation(cells, nx, ny, row as isize, col as isize - 1, z);
    let z12 = neighbor_elevation(cells, nx, ny, row as isize, col as isize + 1, z);
    let z20 = neighbor_elevation(cells, nx, ny, row as isize + 1, col as isize - 1, z);
    let z21 = neighbor_elevation(cells, nx, ny, row as isize + 1, col as isize, z);
    let z22 = neighbor_elevation(cells, nx, ny, row as isize + 1, col as isize + 1, z);
    let gx = ((z02 + 2.0 * z12 + z22) - (z00 + 2.0 * z10 + z20)) / (8.0 * cell_m);
    let gy = ((z20 + 2.0 * z21 + z22) - (z00 + 2.0 * z01 + z02)) / (8.0 * cell_m);
    let left = neighbor_elevation(cells, nx, ny, row as isize, col as isize - 1, z);
    let right = neighbor_elevation(cells, nx, ny, row as isize, col as isize + 1, z);
    let north = z01;
    let south = z21;
    let slope_rad = (gx * gx + gy * gy).sqrt().atan();
    let slope_deg = slope_rad.to_degrees().clamp(0.0, 89.0);
    cell.slope = slope_deg.round() as u8;
    let aspect_angle = (-gx).atan2(-gy);
    cell.aspect = if slope_deg < 0.75 {
        255
    } else {
        (((aspect_angle + std::f64::consts::TAU) % std::f64::consts::TAU)
            / std::f64::consts::TAU * 255.0) as u8
    };

    let mut min_z = z;
    let mut max_z = z;
    let mut sum_z = 0.0;
    let mut count = 0.0;
    for oy in -2..=2 {
        for ox in -2..=2 {
            let zz = neighbor_elevation(cells, nx, ny, row as isize + oy, col as isize + ox, z);
            min_z = min_z.min(zz);
            max_z = max_z.max(zz);
            sum_z += zz;
            count += 1.0;
        }
    }
    let mean_z = sum_z / count;
    let tpi_m = z - mean_z;
    cell.tpi = (tpi_m / 5.0).round().clamp(-127.0, 127.0) as i8;
    cell.roughness = ((max_z - min_z) / 8.0).round().clamp(0.0, 255.0) as u8;
    let curvature_m = (left + right + north + south - 4.0 * z) / (cell_m * cell_m) * 10_000.0;
    cell.curvature = curvature_m.round().clamp(-127.0, 127.0) as i8;

    let acc = flow_accum[index];
    let order = stream_order[index];
    let is_channel = channel[index];
    let is_major = major_channel[index];
    let dist = stream_distance[index].min(u16::MAX as u32) as u16;
    cell.stream_distance_m = dist;
    cell.flow_accumulation = acc;
    cell.flow_log2 = if acc == 0 { 0 } else { (31 - acc.leading_zeros()) as u8 };
    cell.flow_dir = flow_dir[index];
    cell.river_order = order;
    if atlas.river_dir[index] != NO_FLOW {
        cell.flow_dir = atlas.river_dir[index];
        cell.river_order = cell.river_order.max(atlas.river_order[index]);
        cell.stream_distance_m = cell.stream_distance_m.min(atlas.river_distance_m[index]);
    }
    if is_channel { cell.flags |= FLAG_CHANNEL; }
    if is_major { cell.flags |= FLAG_MAJOR_CHANNEL; }
    if filled[index] > cell.elevation.saturating_add(1) { cell.flags |= FLAG_FILLED_SINK; }

    let cell_area = cell_m * cell_m;
    let minimum_flood_accumulation = (2_000_000.0 / cell_area).ceil().max(4.0) as u32;
    let floodplain = dist < 1_000 && cell.slope < 6 && acc >= minimum_flood_accumulation;
    if floodplain { cell.flags |= FLAG_FLOODPLAIN; }

    // Rainfall model: monsoon access, middle-elevation orographic lift and a
    // strong but smooth rain-shadow reduction north of the main crest.
    let north_edge = 30.42 - ((80.0 + (col as f64 / nx as f64) * 8.25) - 80.05) * 0.33;
    let south_edge = 26.34;
    let n = ((30.5 - row as f64 * ((30.5 - 26.3) / ny as f64) - south_edge)
        / (north_edge - south_edge).max(0.8)).clamp(0.0, 1.0);
    let east = col as f64 / nx as f64;
    let mid_slope_orographic = (-( ((n - 0.48) / 0.25).powi(2) )).exp();
    let monsoon_access = (0.35 + east * 0.62 + 0.08 * (east * 12.0).sin()).clamp(0.0, 1.0);
    let windward = (1.0 - n * 0.62).clamp(0.20, 1.0);
    let rain_shadow = if n > 0.78 { 1.0 - ((n - 0.78) / 0.22) * 0.48 } else { 1.0 };
    let aspect_wet = if cell.aspect == 255 { 0.0 } else {
        let a = cell.aspect as f64 / 255.0 * std::f64::consts::TAU;
        ((-a.cos() * 0.5 + 0.5) * 0.18).clamp(0.0, 0.18)
    };
    let precip = (420.0 + monsoon_access * 1_350.0
        + mid_slope_orographic * windward * 2_300.0
        + aspect_wet * 1_000.0) * rain_shadow
        + atlas.rain_delta_mm[index] as f64;
    let precip = precip.clamp(120.0, 6_500.0);
    cell.precipitation_mm = precip.round() as u16;
    let forest_seed = atlas.forest_density[index] as f64 / 255.0;
    let cultivation_seed = atlas.cultivation[index] as f64 / 255.0;
    let conservation_seed = atlas.conservation[index] as f64 / 255.0;
    let moisture = (((precip - 120.0) / 4_800.0).clamp(0.0, 1.0)
        * 0.72 + (1.0 - (dist as f64 / 12_000.0).clamp(0.0, 1.0)) * 0.18
        + forest_seed * 0.10).clamp(0.0, 1.0);
    cell.moisture = (moisture.clamp(0.0, 1.0) * 255.0) as u8;

    let lat_fraction = ((row as f64 / ny as f64) - 0.5).abs();
    let temp_c = 24.0 - cell.elevation as f64 * 0.0060 - lat_fraction * 3.0
        + atlas.temp_delta_x10[index] as f64 * 0.1;
    cell.temperature_x10 = (temp_c * 10.0).round().clamp(i16::MIN as f64, i16::MAX as f64) as i16;
    let base_snow = ((cell.elevation as f64 - (4_550.0 + precip * 0.12)) / 2_700.0).clamp(0.0, 1.0);
    let regional_winter_snow = atlas.cold_snow_boost[index] as f64 / 255.0 * 0.78;
    let snow = base_snow.max(regional_winter_snow).clamp(0.0, 1.0);
    cell.snow_persistence = (snow * 255.0) as u8;
    if cell.snow_persistence > 220 { cell.flags |= FLAG_SNOW_ICE; }

    cell.climate = if temp_c < -8.0 { 5 }
        else if temp_c < 0.0 { 4 }
        else if temp_c < 7.0 { 3 }
        else if temp_c < 14.0 { 2 }
        else if temp_c < 20.0 { 1 }
        else { 0 };

    let slope = cell.slope as f64;
    let moisture = cell.moisture as f64 / 255.0;
    let elevation = cell.elevation as f64;
    let tpi = cell.tpi as f64 * 5.0;
    let rough = cell.roughness as f64;
    cell.landform = if elevation > 5_000.0 && slope > 18.0 {
        landform::HIGH_MOUNTAIN
    } else if slope < 3.5 && tpi < -35.0 {
        landform::VALLEY_FLOOR
    } else if slope < 5.0 && elevation < 1_500.0 {
        landform::PLAIN
    } else if tpi > 85.0 && slope < 18.0 {
        landform::SUMMIT
    } else if tpi > 45.0 && slope > 12.0 {
        landform::RIDGE
    } else if slope > 42.0 && tpi < -20.0 {
        landform::CANYON
    } else if slope < 8.0 && elevation > 2_800.0 {
        landform::PLATEAU
    } else if tpi < -55.0 && slope < 12.0 {
        landform::ALLUVIAL_FAN
    } else if slope > 24.0 || rough > 75.0 {
        landform::STEEP_SLOPE
    } else {
        landform::LOWER_SLOPE
    };

    // Soil classes: broad material/process families for runtime surface detail.
    cell.soil = if cell.tectonic_zone == 0 || floodplain { 1 } // deep alluvium
        else if cell.tectonic_zone == 1 { 2 }                  // coarse Siwalik
        else if cell.tectonic_zone == 2 && moisture > 0.55 { 3 } // leached hill soil
        else if cell.tectonic_zone == 2 { 4 }                  // thin hill soil
        else if cell.tectonic_zone == 3 && elevation < 4_800.0 { 5 } // alpine mineral
        else if cell.flags & FLAG_SNOW_ICE != 0 { 7 }           // cryosol/glacial
        else { 6 };                                             // rocky highland

    let biome_id = if is_channel && (is_major || dist <= 500) {
        biome::RIVER
    } else if floodplain && moisture > 0.68 {
        biome::WETLAND
    } else if cell.flags & FLAG_SNOW_ICE != 0 {
        biome::SNOW_ICE
    } else if elevation > 4_700.0 {
        if moisture < 0.30 { biome::ROCK } else { biome::ALPINE_MEADOW }
    } else if elevation > 3_700.0 {
        if moisture < 0.28 { biome::ROCK } else { biome::SUBALPINE_SCRUB }
    } else if elevation > 2_600.0 {
        if cultivation_seed > 0.48 && slope < 24.0 { biome::CROPLAND }
        else if moisture > 0.36 || forest_seed > 0.52 { biome::MONTANE_FOREST } else { biome::DRY_SHRUBLAND }
    } else if elevation > 1_500.0 {
        if cultivation_seed > 0.24 && slope < 28.0 { biome::CROPLAND }
        else if moisture > 0.40 || forest_seed > 0.48 { biome::TEMPERATE_FOREST } else { biome::CROPLAND }
    } else if elevation > 500.0 {
        if cultivation_seed > 0.22 && slope < 24.0 { biome::CROPLAND }
        else if moisture > 0.48 || forest_seed > 0.52 { biome::SUBTROPICAL_FOREST } else { biome::CROPLAND }
    } else if cultivation_seed > 0.18 && slope < 12.0 {
        biome::CROPLAND
    } else if moisture > 0.78 && dist < 1_800 {
        biome::WETLAND
    } else if moisture > 0.38 {
        biome::CROPLAND
    } else {
        biome::TERAI_GRASSLAND
    };

    let veg = if cell.flags & FLAG_SNOW_ICE != 0 || elevation > 5_000.0 {
        0.0
    } else {
        (moisture * 0.54 + (1.0 - (elevation / 5_500.0).clamp(0.0, 1.0)) * 0.30
            + forest_seed * 0.38 + conservation_seed * 0.12).clamp(0.0, 1.0)
    };
    cell.vegetation = (veg * 255.0) as u8;

    // Settlement suitability, not town placement.  Penalize steep slopes,
    // cold/high terrain, excessive flood exposure and very dry conditions.
    let elev_suit = (1.0 - ((elevation - 500.0).max(0.0) / 3_000.0)).clamp(0.0, 1.0);
    let slope_suit = (1.0 - slope / 28.0).clamp(0.0, 1.0);
    let water_suit = (1.0 - (dist as f64 / 8_000.0)).clamp(0.0, 1.0);
    let access_suit = if dist < 250 { 0.25 } else if dist < 900 { 1.0 } else { water_suit * 0.72 + 0.28 };
    let climate_suit = (1.0 - ((temp_c - 17.0).abs() / 32.0)).clamp(0.0, 1.0);
    let flood_penalty = if floodplain { 0.58 } else { 1.0 };
    let road_access = if cell.flags & FLAG_ROAD != 0 { 0.18 } else { 0.0 };
    let seeded_settlement = atlas.settlement_strength[index] as f64 / 255.0;
    let settlement = (elev_suit * 0.20 + slope_suit * 0.25 + access_suit.max(road_access) * 0.18
        + climate_suit * 0.14 + moisture * 0.10 + seeded_settlement * 0.38)
        * flood_penalty * (1.0 - conservation_seed * 0.22);
    cell.settlement = (settlement.clamp(0.0, 1.0) * 255.0) as u8;
    if (cell.settlement > 225 || seeded_settlement > 0.62) && elevation < 3_300.0 && slope < 18.0 && !floodplain
        && biome_id != biome::RIVER && cell.flags & FLAG_WATERBODY == 0
    {
        cell.biome = biome::SETTLEMENT_CANDIDATE;
    } else {
        cell.biome = biome_id;
    }

    let erosive = (slope / 55.0 * 0.52 + (acc as f64).ln_1p() / 18.0 * 0.28
        + (1.0 - moisture) * 0.20).clamp(0.0, 1.0);
    cell.erosion = (erosive * 255.0) as u8;
    if cell.flags & FLAG_WATERBODY != 0 {
        cell.biome = biome::WETLAND;
        cell.vegetation = 0;
        cell.settlement = 0;
    }
}

fn neighbor_elevation(
    cells: &[Cell], nx: usize, ny: usize, row: isize, col: isize, fallback: f64,
) -> f64 {
    if row < 0 || col < 0 || row >= ny as isize || col >= nx as isize {
        return fallback;
    }
    let cell = cells[row as usize * nx + col as usize];
    if cell.flags & FLAG_INSIDE != 0 { cell.elevation as f64 } else { fallback }
}

const D8: [(isize, isize); 8] = [
    (1, 0),   // east
    (1, -1),  // northeast
    (0, -1),  // north
    (-1, -1), // northwest
    (-1, 0),  // west
    (-1, 1),  // southwest
    (0, 1),  // south
    (1, 1),  // southeast
];

fn priority_flood(cells: &[Cell], nx: usize, ny: usize) -> Result<(Vec<u16>, Vec<u8>), Box<dyn Error>> {
    let count = cells.len();
    let mut filled = vec![0_u16; count];
    let mut visited = vec![0_u8; count];
    let mut heap: BinaryHeap<Reverse<(u16, u32)>> = BinaryHeap::new();

    // Every cell adjacent to the outside is an outlet.  This allows border
    // catchments to drain outward rather than creating artificial closed lakes.
    for row in 0..ny {
        for col in 0..nx {
            let i = row * nx + col;
            if cells[i].flags & FLAG_INSIDE == 0 { continue; }
            let mut edge = false;
            for (dx, dy) in D8 {
                let x = col as isize + dx;
                let y = row as isize + dy;
                if x < 0 || y < 0 || x >= nx as isize || y >= ny as isize
                    || cells[y as usize * nx + x as usize].flags & FLAG_INSIDE == 0
                {
                    edge = true;
                    break;
                }
            }
            if edge {
                let z = cells[i].elevation;
                visited[i] = 1;
                filled[i] = z;
                heap.push(Reverse((z, i as u32)));
            }
        }
    }

    while let Some(Reverse((z, idx))) = heap.pop() {
        let i = idx as usize;
        let row = i / nx;
        let col = i % nx;
        for (dx, dy) in D8 {
            let x = col as isize + dx;
            let y = row as isize + dy;
            if x < 0 || y < 0 || x >= nx as isize || y >= ny as isize { continue; }
            let ni = y as usize * nx + x as usize;
            if visited[ni] != 0 || cells[ni].flags & FLAG_INSIDE == 0 { continue; }
            visited[ni] = 1;
            // A one-metre epsilon resolves flats and guarantees an acyclic
            // downstream ordering.  It is only used for routing, not output DEM.
            let spill = z.saturating_add(1);
            let new_z = cells[ni].elevation.max(spill);
            filled[ni] = new_z;
            heap.push(Reverse((new_z, ni as u32)));
        }
    }

    let mut flow_dir = vec![NO_FLOW; count];
    for row in 0..ny {
        for col in 0..nx {
            let i = row * nx + col;
            if cells[i].flags & FLAG_INSIDE == 0 { continue; }
            let here = filled[i] as f64;
            let mut best_drop = 0.0_f64;
            let mut best_dir = NO_FLOW;
            for (dir, (dx, dy)) in D8.iter().copied().enumerate() {
                let x = col as isize + dx;
                let y = row as isize + dy;
                if x < 0 || y < 0 || x >= nx as isize || y >= ny as isize { continue; }
                let ni = y as usize * nx + x as usize;
                if cells[ni].flags & FLAG_INSIDE == 0 { continue; }
                let drop = here - filled[ni] as f64;
                let distance = if dx != 0 && dy != 0 { std::f64::consts::SQRT_2 } else { 1.0 };
                let gradient = drop / distance;
                if gradient > best_drop {
                    best_drop = gradient;
                    best_dir = dir as u8;
                }
            }
            flow_dir[i] = best_dir;
        }
    }
    Ok((filled, flow_dir))
}

fn accumulate_flow(
    cells: &[Cell],
    filled: &[u16],
    flow_dir: &[u8],
    nx: usize,
    ny: usize,
) -> (Vec<u32>, Vec<u8>) {
    let count = cells.len();
    let mut accumulation = vec![0_u32; count];
    let mut max_upstream_order = vec![0_u8; count];
    let mut equal_order_count = vec![0_u8; count];
    let mut order = vec![1_u8; count];
    let mut indices: Vec<u32> = (0..count)
        .filter(|&i| cells[i].flags & FLAG_INSIDE != 0)
        .map(|i| i as u32)
        .collect();
    for &i in &indices {
        accumulation[i as usize] = 1;
    }
    indices.sort_unstable_by_key(|&i| Reverse(filled[i as usize]));

    for &idx in &indices {
        let i = idx as usize;
        let upstream_max = max_upstream_order[i];
        let my_order = if upstream_max == 0 { 1 }
            else if equal_order_count[i] >= 2 { upstream_max.saturating_add(1) }
            else { upstream_max };
        order[i] = my_order;

        let dir = flow_dir[i];
        if dir == NO_FLOW { continue; }
        let row = i / nx;
        let col = i % nx;
        let (dx, dy) = D8[dir as usize];
        let x = col as isize + dx;
        let y = row as isize + dy;
        if x < 0 || y < 0 || x >= nx as isize || y >= ny as isize { continue; }
        let downstream = y as usize * nx + x as usize;
        if cells[downstream].flags & FLAG_INSIDE == 0 { continue; }
        accumulation[downstream] = accumulation[downstream].saturating_add(accumulation[i]);

        if my_order > max_upstream_order[downstream] {
            max_upstream_order[downstream] = my_order;
            equal_order_count[downstream] = 1;
        } else if my_order == max_upstream_order[downstream] {
            equal_order_count[downstream] = equal_order_count[downstream].saturating_add(1);
        }
    }
    (accumulation, order)
}

fn distance_to_channels(cells: &[Cell], channels: &[bool], nx: usize, ny: usize, cell_m: u32) -> Vec<u32> {
    // Two-pass 8-neighbour chamfer transform.  This provides a compact and fast
    // approximate distance field; it is not a surveyed channel buffer.
    let inf = u32::MAX / 4;
    let mut dist = vec![inf; cells.len()];
    let diagonal = ((cell_m as f64) * std::f64::consts::SQRT_2).round() as u32;
    for i in 0..cells.len() {
        if cells[i].flags & FLAG_INSIDE != 0 && channels[i] { dist[i] = 0; }
    }
    for row in 0..ny {
        for col in 0..nx {
            let i = row * nx + col;
            if cells[i].flags & FLAG_INSIDE == 0 { continue; }
            relax(&mut dist, cells, i, row, col, nx, ny, -1, 0, cell_m);
            relax(&mut dist, cells, i, row, col, nx, ny, 0, -1, cell_m);
            relax(&mut dist, cells, i, row, col, nx, ny, -1, -1, diagonal);
            relax(&mut dist, cells, i, row, col, nx, ny, 1, -1, diagonal);
        }
    }
    for row in (0..ny).rev() {
        for col in (0..nx).rev() {
            let i = row * nx + col;
            if cells[i].flags & FLAG_INSIDE == 0 { continue; }
            relax(&mut dist, cells, i, row, col, nx, ny, 1, 0, cell_m);
            relax(&mut dist, cells, i, row, col, nx, ny, 0, 1, cell_m);
            relax(&mut dist, cells, i, row, col, nx, ny, 1, 1, diagonal);
            relax(&mut dist, cells, i, row, col, nx, ny, -1, 1, diagonal);
        }
    }
    dist
}

fn relax(
    dist: &mut [u32], cells: &[Cell], i: usize, row: usize, col: usize,
    nx: usize, ny: usize, dx: isize, dy: isize, cost: u32,
) {
    let x = col as isize + dx;
    let y = row as isize + dy;
    if x < 0 || y < 0 || x >= nx as isize || y >= ny as isize { return; }
    let ni = y as usize * nx + x as usize;
    if cells[ni].flags & FLAG_INSIDE != 0 && dist[ni] < u32::MAX / 8 {
        dist[i] = dist[i].min(dist[ni].saturating_add(cost));
    }
}

fn inside_polygon(lat: f64, lon: f64, polygon: &[Point]) -> bool {
    let mut inside = false;
    let mut j = polygon.len() - 1;
    for i in 0..polygon.len() {
        let a = polygon[i];
        let b = polygon[j];
        if (a.lat > lat) != (b.lat > lat) {
            let cross_lon = (b.lon - a.lon) * (lat - a.lat) / (b.lat - a.lat) + a.lon;
            if lon < cross_lon { inside = !inside; }
        }
        j = i;
    }
    inside
}

fn gaussian_geo(lat: f64, lon: f64, center_lat: f64, center_lon: f64, rx_deg: f64, ry_deg: f64) -> f64 {
    let dx = (lon - center_lon) / rx_deg;
    let dy = (lat - center_lat) / ry_deg;
    (-0.5 * (dx * dx + dy * dy)).exp()
}

fn hash2(x: i64, y: i64, seed: u64) -> f64 {
    let mut h = seed
        ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h as u32) as f64 / u32::MAX as f64 * 2.0 - 1.0
}

fn smooth(t: f64) -> f64 { t * t * (3.0 - 2.0 * t) }

fn value_noise(x: f64, y: f64, seed: u64) -> f64 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let tx = smooth(x - ix as f64);
    let ty = smooth(y - iy as f64);
    let a = hash2(ix, iy, seed);
    let b = hash2(ix + 1, iy, seed);
    let c = hash2(ix, iy + 1, seed);
    let d = hash2(ix + 1, iy + 1, seed);
    let ab = a + (b - a) * tx;
    let cd = c + (d - c) * tx;
    ab + (cd - ab) * ty
}

fn fbm(mut x: f64, mut y: f64, seed: u64, octaves: u32) -> f64 {
    let mut sum = 0.0;
    let mut amplitude = 0.5;
    let mut normalizer = 0.0;
    for octave in 0..octaves {
        sum += value_noise(x, y, seed ^ (octave as u64).wrapping_mul(0x9E37_79B9)) * amplitude;
        normalizer += amplitude;
        x = x * 2.03 + 0.173;
        y = y * 2.01 - 0.217;
        amplitude *= 0.5;
    }
    if normalizer > 0.0 { sum / normalizer } else { 0.0 }
}

fn ridged_fbm(mut x: f64, mut y: f64, seed: u64, octaves: u32) -> f64 {
    let mut sum = 0.0;
    let mut amplitude = 0.55;
    let mut normalizer = 0.0;
    let mut previous = 1.0;
    for octave in 0..octaves {
        let n = value_noise(x, y, seed ^ (octave as u64).wrapping_mul(0xA24B_1C62));
        let ridge = (1.0 - n.abs()).powi(2) * previous;
        sum += ridge * amplitude;
        normalizer += amplitude;
        previous = (ridge * 1.7).clamp(0.0, 1.0);
        x = x * 2.07 + 0.113;
        y = y * 2.03 - 0.191;
        amplitude *= 0.52;
    }
    if normalizer > 0.0 { (sum / normalizer) * 2.0 - 1.0 } else { 0.0 }
}


/// Write the 128-byte BMAP v2 header consumed by `world::bmap::BmapWorld`.
fn write_header<W: Write>(
    writer: &mut W, min_lat: f64, max_lat: f64, min_lon: f64, max_lon: f64,
    nx: u32, ny: u32, valid_cells: u64, cell_m: f32, flags: u32, provenance: &str,
) -> Result<(), Box<dyn Error>> {
    let mut h = [0_u8; HEADER_SIZE as usize];
    h[0..4].copy_from_slice(b"BMAP");
    h[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    h[6..8].copy_from_slice(&HEADER_SIZE.to_le_bytes());
    h[8..12].copy_from_slice(&flags.to_le_bytes());
    h[12..17].copy_from_slice(b"Nepal");
    h[28..36].copy_from_slice(&min_lat.to_le_bytes());
    h[36..44].copy_from_slice(&max_lat.to_le_bytes());
    h[44..52].copy_from_slice(&min_lon.to_le_bytes());
    h[52..60].copy_from_slice(&max_lon.to_le_bytes());
    h[60..64].copy_from_slice(&nx.to_le_bytes());
    h[64..68].copy_from_slice(&ny.to_le_bytes());
    h[68..72].copy_from_slice(&cell_m.to_le_bytes());
    h[72..80].copy_from_slice(&PROFILE_SEED.to_le_bytes());
    h[80..82].copy_from_slice(&(RECORD_SIZE as u16).to_le_bytes());
    h[84..92].copy_from_slice(&valid_cells.to_le_bytes());
    h[92..96].copy_from_slice(&ALGORITHM_REVISION.to_le_bytes());
    let b = provenance.as_bytes();
    let n = b.len().min(32);
    h[96..96+n].copy_from_slice(&b[..n]);
    writer.write_all(&h)?;
    Ok(())
}

/// Read and validate the BMAP v2 header, then print its dimensions.
pub fn inspect_header(path: impl AsRef<Path>) -> Result<(), Box<dyn Error>> {
    let mut file = File::open(path)?;
    let mut header = [0_u8; HEADER_SIZE as usize];
    file.read_exact(&mut header)?;
    if &header[0..4] != b"BMAP" { return Err("not a BMAP file".into()); }
    let version = u16::from_le_bytes([header[4], header[5]]);
    let header_size = u16::from_le_bytes([header[6], header[7]]);
    let record_size = u16::from_le_bytes([header[80], header[81]]);
    if version != FORMAT_VERSION || header_size != HEADER_SIZE || record_size as usize != RECORD_SIZE {
        return Err(format!("unsupported BMAP layout: version={version}, header={header_size}, record={record_size}").into());
    }
    let nx = u32::from_le_bytes(header[60..64].try_into()?);
    let ny = u32::from_le_bytes(header[64..68].try_into()?);
    let valid = u64::from_le_bytes(header[84..92].try_into()?);
    let expected = HEADER_SIZE as u64 + nx as u64 * ny as u64 * record_size as u64;
    let actual = file.metadata()?.len();
    if actual != expected {
        return Err(format!("BMAP length mismatch: expected {expected} bytes, got {actual}").into());
    }
    println!("BMAP v{version}: {nx} x {ny} cells, {record_size} bytes/cell, {valid} in-country cells");
    Ok(())
}
