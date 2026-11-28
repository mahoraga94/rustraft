//! OpenStreetMap PBF -> Rustraft voxel world.
//!
//! The PBF is imported once, then converted to compact, spatially indexed
//! polylines/polygons. Chunk workers only query features touching their local
//! 256 m index cells. Geometry is deterministic and independent of chunk load
//! order. Coordinates use a local equirectangular projection centred on the
//! extract bounds (1 world block ~= 1 metre).

use std::{
    collections::{HashMap, HashSet},
    error::Error,
    path::Path,
};

use osmpbf::{Element, ElementReader, RelMemberType};

use super::{
    generator::{PAD, PADDED_SIDE},
    mesh,
    ChunkCoord, GeneratedChunk, CHUNK_AREA, CHUNK_HEIGHT, CHUNK_SIZE,
    WORLD_MAX_Y, WORLD_MIN_Y,
    AIR, ANDESITE, CALCITE, CLAY, CRYSTAL, DEEPSLATE, DIRT, GRASS,
    GRAVEL, ICE, LEAVES, MOSSY_STONE, MUD, PODZOL,
    PRISMARINE, SAND, SANDSTONE, STONE, UMBER, WATER, WOOD,
};

const BIN_METERS: f32 = 256.0;
const MAX_INDEX_BINS_PER_FEATURE: i64 = 512;
const VERTEX_PAD: i32 = PAD as i32;
const PAD_AREA: usize = PADDED_SIDE * PADDED_SIDE;
const PAD_VOLUME: usize = PAD_AREA * CHUNK_HEIGHT;

#[derive(Clone, Copy, Debug, Default)]
struct P2 {
    x: f32,
    z: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Bounds {
    min_x: f32,
    min_z: f32,
    max_x: f32,
    max_z: f32,
}

impl Bounds {
    fn from_points(points: &[P2]) -> Self {
        let mut b = Self {
            min_x: f32::INFINITY,
            min_z: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            max_z: f32::NEG_INFINITY,
        };
        for p in points {
            b.min_x = b.min_x.min(p.x);
            b.min_z = b.min_z.min(p.z);
            b.max_x = b.max_x.max(p.x);
            b.max_z = b.max_z.max(p.z);
        }
        b
    }

    #[inline]
    fn overlaps(&self, min_x: f32, min_z: f32, max_x: f32, max_z: f32) -> bool {
        self.max_x >= min_x && self.min_x <= max_x
            && self.max_z >= min_z && self.min_z <= max_z
    }

    #[inline]
    fn contains(&self, x: f32, z: f32) -> bool {
        x >= self.min_x && x <= self.max_x && z >= self.min_z && z <= self.max_z
    }

    #[inline]
    fn include(&mut self, other: Self) {
        self.min_x = self.min_x.min(other.min_x);
        self.min_z = self.min_z.min(other.min_z);
        self.max_x = self.max_x.max(other.max_x);
        self.max_z = self.max_z.max(other.max_z);
    }
}

#[derive(Clone, Copy, Debug)]
enum FeatureKind {
    Building { height: i32, floors: i32, wall: u8, roof: u8 },
    Road { width: f32, material: u8, bridge: bool, layer: i32 },
    Waterway { width: f32 },
    WaterArea,
    Land { surface: u8, forest: bool, orchard: bool },
    Railway,
    Barrier,
    Contour { elevation_m: f32 },
    Cliff,
}

#[derive(Clone, Debug)]
struct Feature {
    /// Outer ring for polygon features, or the complete line for linear features.
    points: Vec<P2>,
    /// Inner rings are holes in OSM multipolygons (lakes inside parks, courtyards, etc.).
    holes: Vec<Vec<P2>>,
    bounds: Bounds,
    kind: FeatureKind,
    closed: bool,
}

// Long OSM polylines used to be scanned from their first vertex to their last
// vertex for every single terrain column. The BVHs below turn those operations
// into local segment queries. Long source segments are split into collinear
// pieces at import time, keeping exact geometry while producing tighter bounds.
#[derive(Clone, Copy, Debug)]
struct IndexedSegment {
    a: P2,
    b: P2,
    feature: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct BvhNode {
    bounds: Bounds,
    left: u32,
    right: u32,
    start: u32,
    count: u16,
}

#[derive(Clone, Copy)]
enum SegmentClass {
    Contour,
    Road,
    Waterway,
}

#[derive(Default)]
struct SegmentBvh {
    segments: Vec<IndexedSegment>,
    nodes: Vec<BvhNode>,
}

impl SegmentBvh {
    fn from_features(features: &[Feature], class: SegmentClass) -> Self {
        const MAX_SEGMENT_METERS: f32 = 128.0;
        let mut segments = Vec::new();

        for (feature_index, feature) in features.iter().enumerate() {
            let include = match (class, feature.kind) {
                (SegmentClass::Contour, FeatureKind::Contour { .. }) => true,
                (SegmentClass::Road, FeatureKind::Road { .. } | FeatureKind::Railway
                    | FeatureKind::Barrier | FeatureKind::Cliff) => true,
                (SegmentClass::Waterway, FeatureKind::Waterway { .. }) => true,
                _ => false,
            };
            if !include { continue; }

            for pair in feature.points.windows(2) {
                let a = pair[0];
                let b = pair[1];
                let dx = b.x - a.x;
                let dz = b.z - a.z;
                let length = (dx * dx + dz * dz).sqrt();
                let pieces = (length / MAX_SEGMENT_METERS).ceil().max(1.0) as usize;

                for piece in 0..pieces {
                    let t0 = piece as f32 / pieces as f32;
                    let t1 = (piece + 1) as f32 / pieces as f32;
                    let p0 = P2 { x: a.x + dx * t0, z: a.z + dz * t0 };
                    let p1 = P2 { x: a.x + dx * t1, z: a.z + dz * t1 };
                    segments.push(IndexedSegment {
                        a: p0,
                        b: p1,
                        feature: feature_index as u32,
                    });
                }
            }
        }

        let node_capacity = segments.len().div_ceil(4).max(1);
        let mut bvh = Self { segments, nodes: Vec::with_capacity(node_capacity) };
        if !bvh.segments.is_empty() {
            let len = bvh.segments.len();
            bvh.build_range(0, len);
        }
        bvh
    }

    fn build_range(&mut self, start: usize, end: usize) -> u32 {
        let mut bounds = Bounds {
            min_x: f32::INFINITY,
            min_z: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            max_z: f32::NEG_INFINITY,
        };
        for segment in &self.segments[start..end] {
            bounds.include(Bounds {
                min_x: segment.a.x.min(segment.b.x),
                min_z: segment.a.z.min(segment.b.z),
                max_x: segment.a.x.max(segment.b.x),
                max_z: segment.a.z.max(segment.b.z),
            });
        }

        let node_index = self.nodes.len() as u32;
        self.nodes.push(BvhNode::default());
        let count = end - start;
        if count <= 8 {
            self.nodes[node_index as usize] = BvhNode {
                bounds,
                left: 0,
                right: 0,
                start: start as u32,
                count: count as u16,
            };
            return node_index;
        }

        let split_x = (bounds.max_x - bounds.min_x) >= (bounds.max_z - bounds.min_z);
        let mid = start + count / 2;
        self.segments[start..end].select_nth_unstable_by(mid - start, |a, b| {
            let ca = if split_x { (a.a.x + a.b.x) * 0.5 }
                     else { (a.a.z + a.b.z) * 0.5 };
            let cb = if split_x { (b.a.x + b.b.x) * 0.5 }
                     else { (b.a.z + b.b.z) * 0.5 };
            ca.total_cmp(&cb)
        });

        let left = self.build_range(start, mid);
        let right = self.build_range(mid, end);
        self.nodes[node_index as usize] = BvhNode {
            bounds,
            left,
            right,
            start: 0,
            count: 0,
        };
        node_index
    }

    #[inline]
    fn bounds_distance_sq(bounds: Bounds, x: f32, z: f32) -> f32 {
        let dx = if x < bounds.min_x { bounds.min_x - x }
                 else if x > bounds.max_x { x - bounds.max_x } else { 0.0 };
        let dz = if z < bounds.min_z { bounds.min_z - z }
                 else if z > bounds.max_z { z - bounds.max_z } else { 0.0 };
        dx * dx + dz * dz
    }

    // Four distinct contour ways are retained, matching the previous terrain
    // interpolation while examining only nearby polyline segments.
    fn nearest_contours(&self, x: f32, z: f32) -> [(f32, usize); 4] {
        const MAX_D2: f32 = 900.0 * 900.0;
        let mut best = [(f32::INFINITY, usize::MAX); 4];
        if self.nodes.is_empty() { return best; }

        let mut stack = [0usize; 128];
        let mut stack_d2 = [0.0f32; 128];
        let mut top = 1usize;
        stack[0] = 0;
        stack_d2[0] = Self::bounds_distance_sq(self.nodes[0].bounds, x, z);

        while top != 0 {
            top -= 1;
            let node_index = stack[top];
            let node_d2 = stack_d2[top];
            let limit = best[3].0.min(MAX_D2);
            if node_d2 > limit { continue; }
            let node = self.nodes[node_index];

            if node.count != 0 {
                let start = node.start as usize;
                let end = start + node.count as usize;
                for segment in &self.segments[start..end] {
                    let d2 = point_segment_distance_sq(x, z, segment.a, segment.b);
                    if d2 > best[3].0.min(MAX_D2) { continue; }
                    insert_contour_hit(&mut best, d2, segment.feature as usize);
                }
            } else {
                let left = node.left as usize;
                let right = node.right as usize;
                let dl = Self::bounds_distance_sq(self.nodes[left].bounds, x, z);
                let dr = Self::bounds_distance_sq(self.nodes[right].bounds, x, z);
                let limit = best[3].0.min(MAX_D2);
                if dl <= limit && dr <= limit && top + 2 <= stack.len() {
                    if dl < dr {
                        stack[top] = right; stack_d2[top] = dr; top += 1;
                        stack[top] = left; stack_d2[top] = dl; top += 1;
                    } else {
                        stack[top] = left; stack_d2[top] = dl; top += 1;
                        stack[top] = right; stack_d2[top] = dr; top += 1;
                    }
                } else if dl <= limit && top < stack.len() {
                    stack[top] = left; stack_d2[top] = dl; top += 1;
                } else if dr <= limit && top < stack.len() {
                    stack[top] = right; stack_d2[top] = dr; top += 1;
                }
            }
        }
        best
    }

    // Returns the nearest qualifying way. Per-way width is checked at the leaf,
    // and the current best distance tightens the BVH traversal as it improves.
    fn nearest_line(
        &self,
        x: f32,
        z: f32,
        features: &[Feature],
        max_radius: f32,
    ) -> Option<(usize, f32)> {
        if self.nodes.is_empty() { return None; }
        let max_d2 = max_radius * max_radius;
        let mut best = (usize::MAX, f32::INFINITY);
        let mut stack = [0usize; 128];
        let mut stack_d2 = [0.0f32; 128];
        let mut top = 1usize;
        stack[0] = 0;
        stack_d2[0] = Self::bounds_distance_sq(self.nodes[0].bounds, x, z);

        while top != 0 {
            top -= 1;
            let node_index = stack[top];
            let node_d2 = stack_d2[top];
            if node_d2 > max_d2.min(best.1) { continue; }
            let node = self.nodes[node_index];

            if node.count != 0 {
                let start = node.start as usize;
                let end = start + node.count as usize;
                for segment in &self.segments[start..end] {
                    let d2 = point_segment_distance_sq(x, z, segment.a, segment.b);
                    if d2 >= best.1 || d2 > max_d2 { continue; }
                    let feature = &features[segment.feature as usize];
                    let half_width = match feature.kind {
                        FeatureKind::Road { width, .. } | FeatureKind::Waterway { width } => width * 0.5,
                        FeatureKind::Railway => 1.5,
                        FeatureKind::Barrier => 0.5,
                        FeatureKind::Cliff => 1.0,
                        _ => 0.0,
                    };
                    if d2 <= half_width * half_width {
                        best = (segment.feature as usize, d2);
                    }
                }
            } else {
                let left = node.left as usize;
                let right = node.right as usize;
                let dl = Self::bounds_distance_sq(self.nodes[left].bounds, x, z);
                let dr = Self::bounds_distance_sq(self.nodes[right].bounds, x, z);
                let limit = max_d2.min(best.1);
                if dl <= limit && dr <= limit && top + 2 <= stack.len() {
                    if dl < dr {
                        stack[top] = right; stack_d2[top] = dr; top += 1;
                        stack[top] = left; stack_d2[top] = dl; top += 1;
                    } else {
                        stack[top] = left; stack_d2[top] = dl; top += 1;
                        stack[top] = right; stack_d2[top] = dr; top += 1;
                    }
                } else if dl <= limit && top < stack.len() {
                    stack[top] = left; stack_d2[top] = dl; top += 1;
                } else if dr <= limit && top < stack.len() {
                    stack[top] = right; stack_d2[top] = dr; top += 1;
                }
            }
        }

        (best.0 != usize::MAX).then_some(best)
    }
}

#[inline]
fn insert_contour_hit(best: &mut [(f32, usize); 4], d2: f32, feature: usize) {
    if let Some(existing) = best.iter().position(|hit| hit.1 == feature) {
        if d2 >= best[existing].0 { return; }
        best[existing].0 = d2;
    } else {
        let Some(slot) = best.iter().position(|hit| d2 < hit.0) else { return; };
        for i in (slot + 1..4).rev() { best[i] = best[i - 1]; }
        best[slot] = (d2, feature);
    }
    for i in 1..4 {
        let mut j = i;
        while j > 0 && best[j].0 < best[j - 1].0 {
            best.swap(j, j - 1);
            j -= 1;
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum PoiKind {
    Peak,
    Tower,
    Tree,
    Worship,
    Generic,
}

#[derive(Clone, Copy, Debug)]
struct Poi {
    p: P2,
    elevation_m: Option<f32>,
    kind: PoiKind,
    seed: u64,
}

/// An imported, immutable OSM map. Share one Arc with all chunk generation
/// workers; the parser and spatial index are not repeated for each chunk.
pub struct OsmWorld {
    pub source: String,
    origin_lat: f64,
    origin_lon: f64,
    min_x: f32,
    min_z: f32,
    max_x: f32,
    max_z: f32,
    elevation_min: Option<f32>,
    elevation_max: Option<f32>,
    features: Vec<Feature>,
    pois: Vec<Poi>,
    bins: HashMap<(i32, i32), Vec<usize>>,
    poi_bins: HashMap<(i32, i32), Vec<usize>>,
    global: Vec<usize>,
    contour_index: SegmentBvh,
    road_index: SegmentBvh,
    waterway_index: SegmentBvh,
    spawn_x: f32,
    spawn_z: f32,
    spawn_y: i32,
}

impl OsmWorld {
    /// Read a standard `.osm.pbf`. Nodes are indexed in pass one; tagged ways
    /// are resolved in pass two. This works with PBFs with or without the
    /// optional `LocationsOnWays` extension.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let path = path.as_ref();
        let source = path.display().to_string();
        println!("[OSM] Reading PBF nodes: {source}");

        // The PBF stores most ways as node IDs. Store coordinates compactly as
        // decimicrodegrees rather than f64 pairs to reduce import-time RAM.
        let mut nodes: HashMap<i64, [i32; 2]> = HashMap::new();
        let mut min_lat = i32::MAX;
        let mut max_lat = i32::MIN;
        let mut min_lon = i32::MAX;
        let mut max_lon = i32::MIN;
        let mut raw_pois: Vec<(i32, i32, Option<f32>, PoiKind, u64)> = Vec::new();
        let reader = ElementReader::from_path(path)?;
        reader.for_each(|element| {
            let (id, lat, lon, tags): (i64, i32, i32, Vec<(&str, &str)>) = match element {
                Element::Node(n) => (n.id(), n.decimicro_lat(), n.decimicro_lon(), n.tags().collect()),
                Element::DenseNode(n) => (n.id(), n.decimicro_lat(), n.decimicro_lon(), n.tags().collect()),
                _ => return,
            };
            min_lat = min_lat.min(lat);
            max_lat = max_lat.max(lat);
            min_lon = min_lon.min(lon);
            max_lon = max_lon.max(lon);
            nodes.insert(id, [lat, lon]);
            if let Some((kind, elevation)) = classify_poi(&tags) {
                raw_pois.push((lat, lon, elevation, kind, mix64(id as u64)));
            }
        })?;

        if nodes.len() < 2 || min_lat == i32::MAX || min_lon == i32::MAX {
            return Err("PBF contains no usable OSM nodes".into());
        }

        let origin_lat = (min_lat as f64 + max_lat as f64) * 0.5e-7;
        let origin_lon = (min_lon as f64 + max_lon as f64) * 0.5e-7;
        let cos_lat = origin_lat.to_radians().cos().max(0.01);
        let project = |lat: i32, lon: i32| -> P2 {
            P2 {
                x: ((lon as f64 * 1.0e-7 - origin_lon) * 111_319.490_793_273_58 * cos_lat) as f32,
                z: ((lat as f64 * 1.0e-7 - origin_lat) * 111_132.954 * -1.0) as f32,
            }
        };

        // The map's full node extent defines the imported world, including
        // untagged terrain between mapped features.
        let corner_a = project(min_lat, min_lon);
        let corner_b = project(max_lat, max_lon);
        let mut min_x = corner_a.x.min(corner_b.x);
        let mut min_z = corner_a.z.min(corner_b.z);
        let mut max_x = corner_a.x.max(corner_b.x);
        let mut max_z = corner_a.z.max(corner_b.z);
        let mut elevation_min: Option<f32> = None;
        let mut elevation_max: Option<f32> = None;

        let mut features = Vec::new();
        let mut pois = Vec::with_capacity(raw_pois.len());
        for (lat, lon, elevation_m, kind, poi_seed) in raw_pois {
            let p = project(lat, lon);
            if let Some(e) = elevation_m {
                elevation_min = Some(elevation_min.map_or(e, |v| v.min(e)));
                elevation_max = Some(elevation_max.map_or(e, |v| v.max(e)));
            }
            min_x = min_x.min(p.x); min_z = min_z.min(p.z);
            max_x = max_x.max(p.x); max_z = max_z.max(p.z);
            pois.push(Poi { p, elevation_m, kind, seed: poi_seed });
        }

        println!("[OSM] Resolving tagged ways ({} nodes indexed)...", nodes.len());
        let reader = ElementReader::from_path(path)?;
        reader.for_each(|element| {
            if let Element::Way(way) = element {
                let tags: HashMap<&str, &str> = way.tags().collect();
                let Some(kind) = classify_way(&tags) else { return; };
                let mut points = Vec::with_capacity(way.refs().size_hint().0);
                for id in way.refs() {
                    if let Some(ll) = nodes.get(&id) {
                        let p = project(ll[0], ll[1]);
                        if points.last().map_or(true, |last: &P2| {
                            (last.x - p.x).abs() > 0.01 || (last.z - p.z).abs() > 0.01
                        }) {
                            points.push(p);
                        }
                    }
                }
                if points.len() < 2 { return; }
                let closed = points.len() >= 4
                    && (points[0].x - points[points.len() - 1].x).abs() < 1.0
                    && (points[0].z - points[points.len() - 1].z).abs() < 1.0;
                if matches!(kind, FeatureKind::Building { .. } | FeatureKind::WaterArea | FeatureKind::Land { .. }) && !closed {
                    return;
                }
                let bounds = Bounds::from_points(&points);
                min_x = min_x.min(bounds.min_x);
                min_z = min_z.min(bounds.min_z);
                max_x = max_x.max(bounds.max_x);
                max_z = max_z.max(bounds.max_z);
                if let FeatureKind::Contour { elevation_m } = kind {
                    elevation_min = Some(elevation_min.map_or(elevation_m, |v| v.min(elevation_m)));
                    elevation_max = Some(elevation_max.map_or(elevation_m, |v| v.max(elevation_m)));
                }
                features.push(Feature { points, holes: Vec::new(), bounds, kind, closed });
            }
        })?;

        // Multipolygon relations commonly carry the tags for forests, parks,
        // reservoirs and large buildings while their member ways are untagged.
        // Resolve those relations in two bounded extra passes: first collect
        // only relevant member way IDs, then decode coordinates only for them.
        #[derive(Default)]
        struct PendingArea {
            kind: Option<FeatureKind>,
            outer: Vec<i64>,
            inner: Vec<i64>,
        }
        let mut pending_areas: Vec<PendingArea> = Vec::new();
        let mut needed_way_ids: HashSet<i64> = HashSet::new();
        println!("[OSM] Resolving multipolygon relations...");
        let relation_reader = ElementReader::from_path(path)?;
        relation_reader.for_each(|element| {
            let Element::Relation(relation) = element else { return; };
            let tags: HashMap<&str, &str> = relation.tags().collect();
            if !matches!(tags.get("type").copied(), Some("multipolygon" | "boundary")) {
                return;
            }
            let Some(kind) = classify_way(&tags) else { return; };
            if !matches!(kind, FeatureKind::Building { .. } | FeatureKind::WaterArea | FeatureKind::Land { .. }) {
                return;
            }
            let mut area = PendingArea { kind: Some(kind), ..PendingArea::default() };
            for member in relation.members() {
                if member.member_type != RelMemberType::Way { continue; }
                let role = member.role().unwrap_or("");
                if role == "inner" {
                    area.inner.push(member.member_id);
                    needed_way_ids.insert(member.member_id);
                } else if role == "outer" || role.is_empty() {
                    area.outer.push(member.member_id);
                    needed_way_ids.insert(member.member_id);
                }
            }
            if !area.outer.is_empty() {
                pending_areas.push(area);
            }
        })?;

        if !needed_way_ids.is_empty() {
            let mut member_way_nodes: HashMap<i64, Vec<i64>> = HashMap::with_capacity(needed_way_ids.len());
            println!("[OSM] Resolving {} multipolygon member ways...", needed_way_ids.len());
            let member_reader = ElementReader::from_path(path)?;
            member_reader.for_each(|element| {
                if let Element::Way(way) = element {
                    let id = way.id();
                    if needed_way_ids.contains(&id) {
                        member_way_nodes.insert(id, way.refs().collect());
                    }
                }
            })?;

            for area in pending_areas {
                let outer_segments: Vec<Vec<i64>> = area.outer.iter()
                    .filter_map(|id| member_way_nodes.get(id).cloned()).collect();
                let inner_segments: Vec<Vec<i64>> = area.inner.iter()
                    .filter_map(|id| member_way_nodes.get(id).cloned()).collect();
                let outer_rings = stitch_member_rings(outer_segments);
                let inner_rings = stitch_member_rings(inner_segments);
                let Some(kind) = area.kind else { continue; };
                for outer_ids in outer_rings {
                    let points: Vec<P2> = outer_ids.iter().filter_map(|id| nodes.get(id).map(|ll| project(ll[0], ll[1]))).collect();
                    if points.len() < 4 { continue; }
                    let bounds = Bounds::from_points(&points);
                    let holes: Vec<Vec<P2>> = inner_rings.iter().filter_map(|ring| {
                        let first = *ring.first()?;
                        let ll = nodes.get(&first)?;
                        let p = project(ll[0], ll[1]);
                        if point_in_polygon(p.x, p.z, &points) {
                            let hole: Vec<P2> = ring.iter().filter_map(|id| nodes.get(id).map(|ll| project(ll[0], ll[1]))).collect();
                            (hole.len() >= 4).then_some(hole)
                        } else { None }
                    }).collect();
                    min_x = min_x.min(bounds.min_x); min_z = min_z.min(bounds.min_z);
                    max_x = max_x.max(bounds.max_x); max_z = max_z.max(bounds.max_z);
                    features.push(Feature { points, holes, bounds, kind, closed: true });
                }
            }
        }

        if !min_x.is_finite() {
            min_x = -32.0; min_z = -32.0; max_x = 32.0; max_z = 32.0;
        }

        let mut world = Self {
            source,
            origin_lat,
            origin_lon,
            min_x, min_z, max_x, max_z,
            elevation_min,
            elevation_max,
            features,
            pois,
            bins: HashMap::new(),
            poi_bins: HashMap::new(),
            global: Vec::new(),
            contour_index: SegmentBvh::default(),
            road_index: SegmentBvh::default(),
            waterway_index: SegmentBvh::default(),
            spawn_x: 0.0,
            spawn_z: 0.0,
            spawn_y: 32,
        };
        world.build_spatial_index();
        let (sx, sz, sy) = world.choose_spawn();
        world.spawn_x = sx;
        world.spawn_z = sz;
        world.spawn_y = sy;
        println!(
            "[OSM] Loaded {} ways/features and {} point features; {:.2} km × {:.2} km; spawn {:.1},{:.1},{sy}",
            world.features.len(), world.pois.len(),
            (world.max_x - world.min_x) / 1000.0,
            (world.max_z - world.min_z) / 1000.0,
            sx, sz,
        );
        println!("[OSM] Projection origin: {:.7}, {:.7}", world.origin_lat, world.origin_lon);
        Ok(world)
    }

    fn build_spatial_index(&mut self) {
        for (index, feature) in self.features.iter().enumerate() {
            // Contours are queried through a segment BVH, not the coarse polygon/
            // feature bins. This avoids putting long contour bounding boxes into
            // hundreds of cells and then rescanning every vertex per column.
            if matches!(feature.kind, FeatureKind::Contour { .. }) {
                continue;
            }

            let x0 = (feature.bounds.min_x / BIN_METERS).floor() as i32;
            let z0 = (feature.bounds.min_z / BIN_METERS).floor() as i32;
            let x1 = (feature.bounds.max_x / BIN_METERS).floor() as i32;
            let z1 = (feature.bounds.max_z / BIN_METERS).floor() as i32;
            let bins = (x1 as i64 - x0 as i64 + 1) * (z1 as i64 - z0 as i64 + 1);
            if bins <= 0 || bins > MAX_INDEX_BINS_PER_FEATURE {
                self.global.push(index);
                continue;
            }
            for bz in z0..=z1 {
                for bx in x0..=x1 {
                    self.bins.entry((bx, bz)).or_default().push(index);
                }
            }
        }

        for (index, poi) in self.pois.iter().enumerate() {
            let bx = (poi.p.x / BIN_METERS).floor() as i32;
            let bz = (poi.p.z / BIN_METERS).floor() as i32;
            self.poi_bins.entry((bx, bz)).or_default().push(index);
        }

        self.contour_index = SegmentBvh::from_features(&self.features, SegmentClass::Contour);
        self.road_index = SegmentBvh::from_features(&self.features, SegmentClass::Road);
        self.waterway_index = SegmentBvh::from_features(&self.features, SegmentClass::Waterway);
    }

    fn features_near(&self, min_x: f32, min_z: f32, max_x: f32, max_z: f32) -> Vec<usize> {
        let x0 = ((min_x - 24.0) / BIN_METERS).floor() as i32;
        let z0 = ((min_z - 24.0) / BIN_METERS).floor() as i32;
        let x1 = ((max_x + 24.0) / BIN_METERS).floor() as i32;
        let z1 = ((max_z + 24.0) / BIN_METERS).floor() as i32;
        let mut ids = self.global.clone();
        for bz in z0..=z1 {
            for bx in x0..=x1 {
                if let Some(v) = self.bins.get(&(bx, bz)) { ids.extend_from_slice(v); }
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ids.retain(|&i| self.features[i].bounds.overlaps(
            min_x - 24.0, min_z - 24.0, max_x + 24.0, max_z + 24.0,
        ));
        ids
    }

    fn pois_near(&self, min_x: f32, min_z: f32, max_x: f32, max_z: f32) -> Vec<&Poi> {
        let x0 = (min_x / BIN_METERS).floor() as i32;
        let z0 = (min_z / BIN_METERS).floor() as i32;
        let x1 = (max_x / BIN_METERS).floor() as i32;
        let z1 = (max_z / BIN_METERS).floor() as i32;
        let mut result = Vec::new();
        for bz in z0..=z1 {
            for bx in x0..=x1 {
                if let Some(indices) = self.poi_bins.get(&(bx, bz)) {
                    for &index in indices {
                        let poi = &self.pois[index];
                        if poi.p.x >= min_x && poi.p.x < max_x && poi.p.z >= min_z && poi.p.z < max_z {
                            result.push(poi);
                        }
                    }
                }
            }
        }
        result
    }

    fn terrain_y(&self, x: f32, z: f32, seed: u64) -> i32 {
        let mut base = 34.0
            + value_noise2(x * 0.0018, z * 0.0018, seed ^ 0x2A7D_5A31) * 7.0
            + value_noise2((x + 211.0) * 0.009, (z - 97.0) * 0.009, seed ^ 0x81C3_77A9) * 1.7;

        // The BVH returns the nearest four distinct contour ways. Its leaves
        // contain short segments, so a sample no longer walks whole OSM lines.
        let nearest = self.contour_index.nearest_contours(x, z);
        if nearest[0].0.is_finite() {
            let min_e = self.elevation_min.unwrap_or_else(|| {
                match self.features[nearest[0].1].kind {
                    FeatureKind::Contour { elevation_m } => elevation_m,
                    _ => 0.0,
                }
            });
            let span = (self.elevation_max.unwrap_or(min_e + 500.0) - min_e).max(50.0);
            let vertical_scale = (420.0 / span).clamp(0.035, 0.18);
            let mut sum = 0.0;
            let mut weight = 0.0;
            for (d2, feature_index) in nearest {
                if !d2.is_finite() { continue; }
                let elevation = match self.features[feature_index].kind {
                    FeatureKind::Contour { elevation_m } => elevation_m,
                    _ => continue,
                };
                let w = 1.0 / (d2 + 64.0);
                sum += (elevation - min_e) * vertical_scale * w;
                weight += w;
            }
            if weight > 0.0 {
                let contour_h = 24.0 + sum / weight;
                let confidence = (weight * 520.0).clamp(0.0, 1.0);
                base = base * (1.0 - confidence) + contour_h * confidence;
            }
        }
        base.round().clamp((WORLD_MIN_Y + 32) as f32, (WORLD_MAX_Y - 128) as f32) as i32
    }

    fn is_water_at(&self, x: f32, z: f32, nearby: &[usize]) -> bool {
        for &index in nearby {
            let feature = &self.features[index];
            if !feature.bounds.contains(x, z) { continue; }
            match feature.kind {
                FeatureKind::WaterArea => {
                    if polygon_contains(x, z, feature) { return true; }
                }
                FeatureKind::Waterway { .. } if feature.closed => {
                    if polygon_contains(x, z, feature) { return true; }
                }
                _ => {}
            }
        }
        self.waterway_index.nearest_line(x, z, &self.features, 18.0).is_some()
    }

    fn choose_spawn(&self) -> (f32, f32, i32) {
        let mut best = (0.0_f32, 0.0_f32, 32_i32);
        let mut best_score = f32::NEG_INFINITY;
        // Search outward from the projected extract centre for a dry, walkable
        // position. A fixed 16 m lattice makes this startup-only operation cheap.
        for radius in (0..=512).step_by(16) {
            let r = radius as f32;
            for (dx, dz) in if radius == 0 { vec![(0.0, 0.0)] } else {
                vec![(r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r),
                     (r * 0.707, r * 0.707), (-r * 0.707, r * 0.707),
                     (r * 0.707, -r * 0.707), (-r * 0.707, -r * 0.707)]
            } {
                let nearby = self.features_near(dx - 12.0, dz - 12.0, dx + 12.0, dz + 12.0);
                if self.is_water_at(dx, dz, &nearby) { continue; }
                let y = self.terrain_y(dx, dz, 0x4F53_4D54_4F57_4F52);
                let mut score = 1000.0 - dx.hypot(dz) - (y.abs() as f32) * 0.08;
                if nearby.iter().any(|&index| {
                    let feature = &self.features[index];
                    matches!(feature.kind, FeatureKind::Building { .. })
                        && feature.bounds.contains(dx, dz)
                        && polygon_contains(dx, dz, feature)
                }) {
                    score -= 2000.0;
                }
                if score > best_score { best_score = score; best = (dx, dz, y); }
            }
            if best_score > 900.0 - radius as f32 { break; }
        }
        best
    }

    /// Spawn point in local projected world coordinates.
    pub fn spawn(&self) -> (f32, f32, i32) { (self.spawn_x, self.spawn_z, self.spawn_y) }
}

/// Join unordered OSM relation member ways into closed node-ID rings. Ways
/// are joined by shared endpoint IDs, not floating-point coordinate guesses.
fn stitch_member_rings(mut segments: Vec<Vec<i64>>) -> Vec<Vec<i64>> {
    segments.retain(|segment| segment.len() >= 2);
    let mut rings = Vec::new();
    while let Some(mut ring) = segments.pop() {
        let mut guard = 0usize;
        while ring.first() != ring.last() && guard <= segments.len() + 2 {
            guard += 1;
            let Some(&tail) = ring.last() else { break; };
            let found = segments.iter().position(|segment| {
                segment.first() == Some(&tail) || segment.last() == Some(&tail)
            });
            let Some(index) = found else { break; };
            let mut next = segments.swap_remove(index);
            if next.last() == Some(&tail) {
                next.reverse();
            }
            ring.extend(next.into_iter().skip(1));
        }
        if ring.len() >= 4 && ring.first() == ring.last() {
            rings.push(ring);
        }
    }
    rings
}

fn polygon_contains(x: f32, z: f32, feature: &Feature) -> bool {
    if !feature.closed || !feature.bounds.contains(x, z) || !point_in_polygon(x, z, &feature.points) {
        return false;
    }
    !feature.holes.iter().any(|hole| point_in_polygon(x, z, hole))
}

#[inline]
fn append_scanline_crossings(points: &[P2], z: f32, intersections: &mut Vec<f32>) {
    if points.len() < 4 { return; }
    let mut previous = points[points.len() - 1];
    for &current in points {
        if (current.z > z) != (previous.z > z) {
            let t = (z - current.z) / (previous.z - current.z);
            intersections.push(current.x + (previous.x - current.x) * t);
        }
        previous = current;
    }
}

// Rasterize one polygon onto the chunk's integer X/Z sample grid. This replaces
// a point-in-polygon edge walk for every voxel column with one edge walk per
// scanline, which is dramatically cheaper for detailed forests, parks, lakes
// and building footprints. Outer and inner rings are combined using even/odd
// parity, equivalent to the OSM outer-minus-holes representation.
fn rasterize_polygon(
    feature: &Feature,
    grid_min_x: f32,
    grid_min_z: f32,
    side: usize,
    intersections: &mut Vec<f32>,
    mut fill: impl FnMut(usize),
) {
    if !feature.closed || !feature.bounds.overlaps(
        grid_min_x, grid_min_z,
        grid_min_x + side as f32 - 1.0,
        grid_min_z + side as f32 - 1.0,
    ) {
        return;
    }

    for row in 0..side {
        let z = grid_min_z + row as f32;
        intersections.clear();
        append_scanline_crossings(&feature.points, z, intersections);
        for hole in &feature.holes {
            append_scanline_crossings(hole, z, intersections);
        }
        if intersections.len() < 2 { continue; }
        intersections.sort_unstable_by(|a, b| a.total_cmp(b));

        for pair in intersections.chunks_exact(2) {
            let x0 = ((pair[0] - grid_min_x).ceil() as i32).clamp(0, side as i32);
            let x1 = ((pair[1] - grid_min_x).ceil() as i32).clamp(0, side as i32);
            for column in x0..x1 {
                fill(row * side + column as usize);
            }
        }
    }
}

fn classify_way(tags: &HashMap<&str, &str>) -> Option<FeatureKind> {
    let get = |k: &str| tags.get(k).copied();
    let parse_i = |k: &str| get(k).and_then(|s| s.parse::<i32>().ok());
    let parse_f = |k: &str| get(k).and_then(parse_meters);

    if let Some(building) = get("building") {
        if building != "no" {
            let levels = parse_i("building:levels").unwrap_or_else(|| {
                if building == "apartments" || building == "commercial" { 4 } else { 2 }
            }).clamp(1, 80);
            let height = parse_f("height").map(|v| v.round() as i32)
                .unwrap_or(levels * 3).clamp(3, 240);
            let wall = match get("building:material").unwrap_or("") {
                "wood" | "timber" => WOOD,
                "stone" | "brick" => STONE,
                "concrete" => ANDESITE,
                _ => STONE,
            };
            let roof = match get("roof:material").unwrap_or("") {
                "wood" | "thatch" => UMBER,
                "metal" => ANDESITE,
                _ => UMBER,
            };
            return Some(FeatureKind::Building { height, floors: levels, wall, roof });
        }
    }

    if get("highway").is_some() {
        let highway = get("highway").unwrap_or("");
        let width = parse_f("width").unwrap_or(match highway {
            "motorway" | "motorway_link" => 14.0,
            "trunk" | "trunk_link" => 12.0,
            "primary" | "primary_link" => 10.0,
            "secondary" | "secondary_link" => 8.0,
            "tertiary" | "tertiary_link" => 7.0,
            "residential" | "unclassified" | "living_street" => 6.0,
            "service" => 4.0,
            "footway" | "pedestrian" | "cycleway" => 2.5,
            "path" | "track" | "bridleway" => 2.0,
            "steps" => 1.8,
            _ => 3.0,
        }).clamp(1.0, 28.0);
        let surface = match get("surface").unwrap_or("") {
            "gravel" | "fine_gravel" | "ground" | "dirt" => GRAVEL,
            "sand" => SAND,
            "grass" => GRASS,
            "paving_stones" | "concrete" | "asphalt" | "paved" => STONE,
            _ => if matches!(highway, "path" | "track" | "footway") { GRAVEL } else { ANDESITE },
        };
        let bridge = get("bridge").is_some_and(|v| v != "no") || parse_i("layer").unwrap_or(0) > 0;
        return Some(FeatureKind::Road { width, material: surface, bridge, layer: parse_i("layer").unwrap_or(0) });
    }

    if let Some(waterway) = get("waterway") {
        let width = parse_f("width").unwrap_or(match waterway {
            "river" => 9.0, "canal" => 6.0, "stream" => 2.0,
            "ditch" | "drain" => 1.5, "riverbank" => 14.0, _ => 3.0,
        }).clamp(1.0, 36.0);
        return Some(FeatureKind::Waterway { width });
    }

    if get("natural") == Some("water") || get("water").is_some()
        || matches!(get("landuse"), Some("reservoir" | "basin")) {
        return Some(FeatureKind::WaterArea);
    }

    if let Some(railway) = get("railway") {
        if matches!(railway, "rail" | "light_rail" | "subway" | "tram" | "narrow_gauge") {
            return Some(FeatureKind::Railway);
        }
    }

    if get("barrier").is_some() {
        return Some(FeatureKind::Barrier);
    }

    if let Some(ele) = get("ele").and_then(parse_meters) {
        if get("contour").is_some() || get("contour_ext").is_some() {
            return Some(FeatureKind::Contour { elevation_m: ele });
        }
    }
    if get("natural") == Some("cliff") || get("natural") == Some("ridge") {
        return Some(FeatureKind::Cliff);
    }

    let land = get("landuse").or_else(|| get("leisure")).or_else(|| get("natural"));
    land.map(|v| {
        let (surface, forest, orchard) = match v {
            "forest" | "wood" => (PODZOL, true, false),
            "scrub" | "heath" | "fell" => (PODZOL, false, false),
            "wetland" | "marsh" | "swamp" => (MUD, false, false),
            "farmland" | "meadow" | "grass" | "grassland" | "park" | "recreation_ground" => (GRASS, false, false),
            "orchard" | "vineyard" => (GRASS, false, true),
            "sand" | "beach" => (SAND, false, false),
            "quarry" | "industrial" | "construction" => (GRAVEL, false, false),
            "residential" | "commercial" | "retail" | "cemetery" => (GRASS, false, false),
            _ => (GRASS, false, false),
        };
        FeatureKind::Land { surface, forest, orchard }
    })
}

fn parse_meters(s: &str) -> Option<f32> {
    let trimmed = s.trim();
    let numeric: String = trimmed.chars().take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == '+').collect();
    let value = numeric.parse::<f32>().ok().filter(|v| v.is_finite())?;
    if trimmed[numeric.len()..].trim().starts_with("ft") { Some(value * 0.3048) } else { Some(value) }
}

fn classify_poi(tags: &[(&str, &str)]) -> Option<(PoiKind, Option<f32>)> {
    let get = |key: &str| tags.iter().find(|(k, _)| *k == key).map(|(_, v)| *v);
    let kind = if matches!(get("natural"), Some("peak" | "volcano")) {
        PoiKind::Peak
    } else if get("natural") == Some("tree") {
        PoiKind::Tree
    } else if matches!(get("man_made"), Some("tower" | "mast")) {
        PoiKind::Tower
    } else if get("amenity") == Some("place_of_worship") || get("tourism") == Some("viewpoint") {
        PoiKind::Worship
    } else if get("ele").is_some() {
        PoiKind::Generic
    } else { return None; };
    Some((kind, get("ele").and_then(parse_meters)))
}

#[inline]
fn point_in_polygon(x: f32, z: f32, points: &[P2]) -> bool {
    if points.len() < 4 { return false; }
    let mut inside = false;
    let mut j = points.len() - 1;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[j];
        if (a.z > z) != (b.z > z) {
            let lhs = (x - a.x) * (b.z - a.z);
            let rhs = (b.x - a.x) * (z - a.z);
            let crosses = if b.z > a.z { lhs < rhs } else { lhs > rhs };
            if crosses { inside = !inside; }
        }
        j = i;
    }
    inside
}

#[inline]
fn point_segment_distance_sq(x: f32, z: f32, a: P2, b: P2) -> f32 {
    let dx = b.x - a.x;
    let dz = b.z - a.z;
    let denom = dx * dx + dz * dz;
    let t = if denom > 1.0e-8 { (((x - a.x) * dx + (z - a.z) * dz) / denom).clamp(0.0, 1.0) } else { 0.0 };
    let qx = a.x + t * dx - x;
    let qz = a.z + t * dz - z;
    qx * qx + qz * qz
}


#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn lattice(x: i64, z: i64, seed: u64) -> f32 {
    let h = mix64(seed ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (z as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
    ((h >> 40) as f32 / 8_388_607.5) - 1.0
}

fn value_noise2(x: f32, z: f32, seed: u64) -> f32 {
    let ix = x.floor() as i64;
    let iz = z.floor() as i64;
    let tx = x - ix as f32;
    let tz = z - iz as f32;
    let fade = |t: f32| t * t * (3.0 - 2.0 * t);
    let tx = fade(tx);
    let tz = fade(tz);
    let a = lattice(ix, iz, seed) * (1.0 - tx) + lattice(ix + 1, iz, seed) * tx;
    let b = lattice(ix, iz + 1, seed) * (1.0 - tx) + lattice(ix + 1, iz + 1, seed) * tx;
    a * (1.0 - tz) + b * tz
}

#[inline(always)]
fn pidx(x: usize, y: usize, z: usize) -> usize { y * PAD_AREA + z * PADDED_SIDE + x }
#[inline(always)]
fn in_pad(x: i32, z: i32) -> bool { x >= 0 && z >= 0 && x < PADDED_SIDE as i32 && z < PADDED_SIDE as i32 }
#[inline(always)]
fn get(v: &[u8], x: i32, y: i32, z: i32) -> u8 {
    if !in_pad(x, z) || y < 0 || y >= CHUNK_HEIGHT as i32 { return AIR; }
    v[pidx(x as usize, y as usize, z as usize)]
}
#[inline(always)]
fn set(v: &mut [u8], x: i32, y: i32, z: i32, id: u8) {
    if in_pad(x, z) && y >= 0 && y < CHUNK_HEIGHT as i32 {
        v[pidx(x as usize, y as usize, z as usize)] = id;
    }
}

fn put_tree(v: &mut [u8], x: i32, z: i32, ground_y: i32, seed: u64, height: i32) {
    if !in_pad(x, z) || ground_y + height + 5 >= WORLD_MAX_Y { return; }
    let yi = ground_y - WORLD_MIN_Y;
    if get(v, x, yi, z) == AIR { return; }
    for dy in 1..=height {
        if get(v, x, yi + dy, z) != AIR { return; }
    }
    for dy in 1..=height { set(v, x, yi + dy, z, WOOD); }
    let radius = 3 + (seed as i32 & 1);
    for layer in 0..6 {
        let y = yi + height - 3 + layer;
        let r = (radius - layer / 2).max(1);
        for dz in -r..=r {
            for dx in -r..=r {
                if dx * dx + dz * dz <= r * r + 1
                    && mix64(seed ^ (dx as i64 as u64).rotate_left(9) ^ (dz as i64 as u64).rotate_left(21) ^ layer as u64) % 11 != 0
                    && get(v, x + dx, y, z + dz) == AIR
                {
                    set(v, x + dx, y, z + dz, LEAVES);
                }
            }
        }
    }
}

fn stamp_building(
    v: &mut [u8], x: i32, z: i32, ground: i32,
    base_x: i64, base_z: i64, f: &Feature, boundary: bool,
) {
    let FeatureKind::Building { height, floors, wall, roof } = f.kind else { return; };
    let world_x = (base_x + (x - VERTEX_PAD) as i64) as f32;
    let world_z = (base_z + (z - VERTEX_PAD) as i64) as f32;
    let top = (ground + height).min(WORLD_MAX_Y - 3);
    let floor_step = (height / floors.max(1)).clamp(3, 6);

    let center_x = (f.bounds.min_x + f.bounds.max_x) * 0.5;
    let front = world_z <= f.bounds.min_z + 1.5 && (world_x - center_x).abs() < 1.4;
    let base_i = ground - WORLD_MIN_Y;

    for y in ground + 1..=top {
        let local = y - ground;
        let is_floor = local % floor_step == 0;
        let is_roof = y == top;
        if boundary && front && local <= 2 { continue; }
        if boundary || is_floor || is_roof {
            let block = if is_roof { roof } else if boundary && local % floor_step == 2 && !front {
                ICE
            } else if boundary { wall } else { WOOD };
            set(v, x, y - WORLD_MIN_Y, z, block);
        } else if get(v, x, y - WORLD_MIN_Y, z) != AIR {
            set(v, x, y - WORLD_MIN_Y, z, AIR);
        }
    }

    // Keep interiors readable and occupied: deterministic tables, shelves and
    // bed-like furnishings, only inside sufficiently large building footprints.
    if !boundary && f.bounds.max_x - f.bounds.min_x > 7.0 && f.bounds.max_z - f.bounds.min_z > 7.0 {
        let h = mix64((world_x as i64 as u64).wrapping_mul(0x9E37_79B9) ^ (world_z as i64 as u64));
        if h & 7 == 0 && ground + 2 < top {
            set(v, x, base_i + 1, z, WOOD);
            set(v, x, base_i + 2, z, WOOD);
        }
        if h & 15 == 1 && ground + 2 < top {
            set(v, x, base_i + 1, z, UMBER);
        }
    }
}

/// Construct an OSM-derived chunk with the same voxel/mesh representation as
/// procedural chunks. The source features are immutable and shared by Arc.
pub(super) fn generate_chunk(seed: u64, coord: ChunkCoord, osm: &OsmWorld) -> GeneratedChunk {
    let mut padded = vec![AIR; PAD_VOLUME];
    let base_x = coord.x as i64 * CHUNK_SIZE as i64;
    let base_z = coord.z as i64 * CHUNK_SIZE as i64;
    let min_x = base_x as f32 - PAD as f32;
    let min_z = base_z as f32 - PAD as f32;
    let max_x = min_x + PADDED_SIDE as f32;
    let max_z = min_z + PADDED_SIDE as f32;
    let nearby = osm.features_near(min_x, min_z, max_x, max_z);
    let nearby_pois = osm.pois_near(min_x, min_z, max_x, max_z);

    let mut heights = vec![0_i32; PAD_AREA];
    let mut surfaces = vec![GRASS; PAD_AREA];
    let mut surface_priority = vec![0_u8; PAD_AREA];
    let mut water = vec![false; PAD_AREA];
    let mut roads = vec![None; PAD_AREA];
    let mut channels = vec![None; PAD_AREA];
    let mut buildings = vec![u32::MAX; PAD_AREA];
    let mut land_flags = vec![0_u8; PAD_AREA]; // bit 0 = forest, bit 1 = orchard
    let mut intersections = Vec::with_capacity(128);

    // Rasterize all polygon features once per scanline, preserving OSM feature
    // ordering for material priority and overlapping building selection.
    for &feature_index in &nearby {
        let feature = &osm.features[feature_index];
        match feature.kind {
            FeatureKind::Land { surface, forest, orchard } => {
                let priority = if surface == MUD || surface == SAND || surface == GRAVEL { 3 } else { 1 };
                rasterize_polygon(feature, min_x, min_z, PADDED_SIDE, &mut intersections, |i| {
                    if priority >= surface_priority[i] {
                        surfaces[i] = surface;
                        surface_priority[i] = priority;
                    }
                    if forest { land_flags[i] |= 1; }
                    if orchard { land_flags[i] |= 2; }
                });
            }
            FeatureKind::WaterArea | FeatureKind::Waterway { .. } if feature.closed => {
                rasterize_polygon(feature, min_x, min_z, PADDED_SIDE, &mut intersections, |i| {
                    water[i] = true;
                });
            }
            FeatureKind::Building { .. } => {
                let id = feature_index as u32;
                rasterize_polygon(feature, min_x, min_z, PADDED_SIDE, &mut intersections, |i| {
                    if buildings[i] == u32::MAX { buildings[i] = id; }
                });
            }
            _ => {}
        }
    }

    // Sample height and line features once per column. Each query uses a compact
    // segment BVH; no full OSM polyline is rescanned here.
    for z in 0..PADDED_SIDE {
        for x in 0..PADDED_SIDE {
            let wx = base_x as f32 + x as f32 - PAD as f32;
            let wz = base_z as f32 + z as f32 - PAD as f32;
            let i = z * PADDED_SIDE + x;
            heights[i] = osm.terrain_y(wx, wz, seed);

            roads[i] = osm.road_index.nearest_line(wx, wz, &osm.features, 14.0)
                .map(|(feature, d2)| (osm.features[feature].kind, d2));
            channels[i] = osm.waterway_index.nearest_line(wx, wz, &osm.features, 18.0)
                .map(|(feature, d2)| (osm.features[feature].kind, d2));
            if channels[i].is_some() { water[i] = true; }
        }
    }

    // Pass B: terrain fill. Storage is y-major, so each vertical slice is
    // written as one contiguous plane for cache-friendly generation.
    for yi in 0..CHUNK_HEIGHT {
        let wy = yi as i32 + WORLD_MIN_Y;
        let plane = &mut padded[yi * PAD_AREA..(yi + 1) * PAD_AREA];
        for i in 0..PAD_AREA {
            let top = heights[i];
            if wy > top { continue; }
            let depth = top - wy;
            let mut id = if depth == 0 { surfaces[i] }
                else if depth <= 3 { DIRT }
                else if depth <= 8 { SANDSTONE }
                else if wy < -180 { DEEPSLATE }
                else { STONE };
            if water[i] {
                if depth < 3 { id = WATER; }
                else if depth == 3 { id = CLAY; }
            }
            if let Some((FeatureKind::Waterway { .. }, _)) = channels[i] {
                if depth < 3 { id = WATER; }
                else if depth == 3 { id = GRAVEL; }
            }
            plane[i] = id;
        }
    }

    // Pass C: linear features: roads, rail and walls. Bridge decks are lifted
    // above the ground and supported periodically; ordinary roads follow the
    // terrain exactly instead of hovering over slopes.
    for z in 0..PADDED_SIDE {
        for x in 0..PADDED_SIDE {
            let i = z * PADDED_SIDE + x;
            let xi = x as i32;
            let zi = z as i32;
            let ground = heights[i];
            if let Some((kind, _)) = roads[i] {
                let (material, bridge, layer) = match kind {
                    FeatureKind::Road { material, bridge, layer, .. } => (material, bridge, layer),
                    FeatureKind::Railway => (STONE, false, 0),
                    FeatureKind::Barrier => (MOSSY_STONE, false, 0),
                    FeatureKind::Cliff => (MOSSY_STONE, false, 0),
                    _ => (GRAVEL, false, 0),
                };
                let deck_y = ground + if bridge { 4 + layer.max(0) } else { 1 };
                set(&mut padded, xi, deck_y - WORLD_MIN_Y, zi, material);
                if matches!(roads[i], Some((FeatureKind::Cliff, _))) {
                    let cliff_hash = mix64(seed ^ (base_x + x as i64) as u64
                        ^ ((base_z + z as i64) as u64).rotate_left(19));
                    let cliff_height = 3 + (cliff_hash % 6) as i32;
                    for dy in 1..=cliff_height {
                        set(&mut padded, xi, ground + dy - WORLD_MIN_Y, zi,
                            if dy == cliff_height { GRAVEL } else { MOSSY_STONE });
                    }
                }
                if bridge && mix64((base_x + x as i64) as u64 ^ ((base_z + z as i64) as u64).rotate_left(17)) % 9 == 0 {
                    for y in ground + 1..deck_y {
                        set(&mut padded, xi, y - WORLD_MIN_Y, zi, STONE);
                    }
                }
            }
            if let Some((FeatureKind::Waterway { .. }, _)) = channels[i] {
                let surface_y = ground;
                set(&mut padded, xi, surface_y - WORLD_MIN_Y, zi, WATER);
                if surface_y - WORLD_MIN_Y - 1 >= 0 {
                    set(&mut padded, xi, surface_y - WORLD_MIN_Y - 1, zi, WATER);
                }
            }
        }
    }

    // Pass D: building membership was cached in Pass A. Neighbour IDs provide
    // the wall/interior boundary without four extra polygon ray-casts per cell.
    for z in 0..PADDED_SIDE {
        for x in 0..PADDED_SIDE {
            let i = z * PADDED_SIDE + x;
            let building_id = buildings[i];
            if building_id == u32::MAX { continue; }

            let boundary = x == 0 || z == 0 || x + 1 == PADDED_SIDE || z + 1 == PADDED_SIDE
                || buildings[i - 1] != building_id
                || buildings[i + 1] != building_id
                || buildings[i - PADDED_SIDE] != building_id
                || buildings[i + PADDED_SIDE] != building_id;
            stamp_building(
                &mut padded, x as i32, z as i32, heights[i], base_x, base_z,
                &osm.features[building_id as usize], boundary,
            );
        }
    }

    // Pass E: forest/orchard canopy. Trees are selected on a world-coordinate
    // 8 m lattice; no chunk-local random stream and no leaf-only trees.
    let tree_cell = 8_i64;
    let gx0 = base_x - PAD as i64;
    let gz0 = base_z - PAD as i64;
    let cminx = gx0.div_euclid(tree_cell) - 1;
    let cmaxx = (base_x + CHUNK_SIZE as i64 + PAD as i64).div_euclid(tree_cell) + 1;
    let cminz = gz0.div_euclid(tree_cell) - 1;
    let cmaxz = (base_z + CHUNK_SIZE as i64 + PAD as i64).div_euclid(tree_cell) + 1;
    for cz in cminz..=cmaxz {
        for cx in cminx..=cmaxx {
            let h = mix64(seed ^ (cx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (cz as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
            if h % 100 >= 48 { continue; }
            let wx = cx * tree_cell + ((h >> 8) & 7) as i64;
            let wz = cz * tree_cell + ((h >> 16) & 7) as i64;
            let lx = wx - base_x + PAD as i64;
            let lz = wz - base_z + PAD as i64;
            if !in_pad(lx as i32, lz as i32) { continue; }
            let flags = land_flags[lz as usize * PADDED_SIDE + lx as usize];
            let near_forest = flags & 1 != 0;
            let near_orchard = flags & 2 != 0;
            if !near_forest && !near_orchard { continue; }
            let x = lx as usize;
            let z = lz as usize;
            let ground = heights[z * PADDED_SIDE + x];
            let kind = if near_orchard { 7 + ((h >> 23) & 3) as i32 } else { 10 + ((h >> 23) % 5) as i32 };
            put_tree(&mut padded, lx as i32, lz as i32, ground, h, kind);
        }
    }

    // Pass F: mapped point landmarks: summits, towers, individual trees and
    // worship/viewpoint markers. Every point is stamped only by its owner chunk.
    for poi in nearby_pois {
        if poi.p.x < base_x as f32 || poi.p.x >= (base_x + CHUNK_SIZE as i64) as f32
            || poi.p.z < base_z as f32 || poi.p.z >= (base_z + CHUNK_SIZE as i64) as f32 { continue; }
        let x = (poi.p.x.round() as i64 - base_x + PAD as i64) as i32;
        let z = (poi.p.z.round() as i64 - base_z + PAD as i64) as i32;
        if !in_pad(x, z) { continue; }
        let idx = z as usize * PADDED_SIDE + x as usize;
        let ground = heights[idx];
        let y = poi.elevation_m.map(|e| {
            let min_e = osm.elevation_min.unwrap_or(e);
            let span = (osm.elevation_max.unwrap_or(min_e + 500.0) - min_e).max(50.0);
            24 + ((e - min_e) * (420.0 / span).clamp(0.035, 0.18)).round() as i32
        }).unwrap_or(ground);
        match poi.kind {
            PoiKind::Peak => {
                for dy in 1..=5 { set(&mut padded, x, y + dy - WORLD_MIN_Y, z, if dy == 5 { CRYSTAL } else { STONE }); }
            }
            PoiKind::Tower => {
                for dy in 1..=16 {
                    set(&mut padded, x, ground + dy - WORLD_MIN_Y, z, if dy == 16 { CRYSTAL } else { STONE });
                }
            }
            PoiKind::Tree => put_tree(&mut padded, x, z, ground, poi.seed, 9),
            PoiKind::Worship => {
                for dy in 1..=8 {
                    set(&mut padded, x, ground + dy - WORLD_MIN_Y, z, if dy == 8 { PRISMARINE } else { STONE });
                }
            }
            PoiKind::Generic => { set(&mut padded, x, ground + 1 - WORLD_MIN_Y, z, CALCITE); }
        }
    }

    // Build the very same mesh and chunk voxel layout as the procedural path.
    let built_mesh = mesh::build_chunk(seed, coord, &padded);
    let mut voxels = vec![AIR; CHUNK_AREA * CHUNK_HEIGHT];
    for y in 0..CHUNK_HEIGHT {
        for z in 0..CHUNK_SIZE {
            let src = y * PAD_AREA + (z + PAD) * PADDED_SIDE + PAD;
            let dst = y * CHUNK_AREA + z * CHUNK_SIZE;
            voxels[dst..dst + CHUNK_SIZE].copy_from_slice(&padded[src..src + CHUNK_SIZE]);
        }
    }

    GeneratedChunk { coord, voxels, mesh: built_mesh }
}
