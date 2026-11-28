use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use crate::math::Vec3;
use super::ChunkCoord;

const MAGIC: &[u8; 4] = b"RWS3";
const LEGACY_V2_MAGIC: &[u8; 4] = b"RWS2";
const LEGACY_V1_MAGIC: &[u8; 4] = b"RWS1";
const SAVE_V1_SIZE: usize = 28;
const SAVE_V2_SIZE: usize = 32;
const SAVE_SIZE: usize = 36;

/// Bump whenever the world-generation topology changes enough that old
/// player coordinates may now be embedded in the new terrain.
pub const WORLD_GENERATION_VERSION: u32 = 4;

#[derive(Clone, Copy)]
pub struct SaveState {
    pub seed: u64,
    pub origin: ChunkCoord,
    pub position: Vec3,
    pub generator_version: u32,
    /// True when the loaded seed came from the legacy 32-bit save format.
    pub legacy_seed: bool,
}

#[inline]
fn read_array<const N: usize>(data: &[u8], offset: usize) -> Option<[u8; N]> {
    data.get(offset..offset + N)?.try_into().ok()
}

impl SaveState {
    pub fn new(seed: u64, origin: ChunkCoord, position: Vec3) -> Self {
        Self {
            seed,
            origin,
            position,
            generator_version: WORLD_GENERATION_VERSION,
            legacy_seed: false,
        }
    }

    fn path() -> Option<PathBuf> {
        let mut path = if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
            PathBuf::from(xdg)
        } else {
            PathBuf::from(std::env::var_os("HOME")?).join(".local/share")
        };
        path.push("rustraft");
        path.push("world.rws");
        Some(path)
    }

    pub fn load() -> Option<Self> {
        let path = Self::path()?;
        Self::load_from(path)
    }

    /// Load a separate save namespace (used by --pbf so imported maps do not
    /// overwrite the normal procedural-world save).
    pub fn load_from(path: impl AsRef<Path>) -> Option<Self> {
        let data = fs::read(path).ok()?;
        let magic = data.get(0..4)?;

        let (seed, origin_offset, position_offset, generator_version, legacy_seed) =
            if data.len() == SAVE_V1_SIZE && magic == LEGACY_V1_MAGIC {
                (u32::from_le_bytes(read_array::<4>(&data, 4)?) as u64, 8, 16, 1, true)
            } else if data.len() == SAVE_V2_SIZE && magic == LEGACY_V2_MAGIC {
                (u32::from_le_bytes(read_array::<4>(&data, 4)?) as u64,
                 8, 16, u32::from_le_bytes(read_array::<4>(&data, 28)?), true)
            } else if data.len() == SAVE_SIZE && magic == MAGIC {
                (u64::from_le_bytes(read_array::<8>(&data, 4)?),
                 12, 20, u32::from_le_bytes(read_array::<4>(&data, 32)?), false)
            } else {
                return None;
            };

        let origin_x = i32::from_le_bytes(read_array::<4>(&data, origin_offset)?);
        let origin_z = i32::from_le_bytes(read_array::<4>(&data, origin_offset + 4)?);
        let x = f32::from_le_bytes(read_array::<4>(&data, position_offset)?);
        let y = f32::from_le_bytes(read_array::<4>(&data, position_offset + 4)?);
        let z = f32::from_le_bytes(read_array::<4>(&data, position_offset + 8)?);
        if !x.is_finite() || !y.is_finite() || !z.is_finite() { return None; }

        Some(Self {
            seed,
            origin: ChunkCoord::new(origin_x, origin_z),
            position: Vec3::new(x, y, z),
            generator_version,
            legacy_seed,
        })
    }

    pub fn save(&self) -> io::Result<()> {
        let path = Self::path().ok_or_else(|| io::Error::new(
            io::ErrorKind::NotFound, "Home directory unavailable"))?;
        self.save_to(path)
    }

    /// Save to an explicit path. PBF worlds use a separate save from the
    /// default procedural world so changing maps cannot corrupt that save.
    pub fn save_to(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref().to_path_buf();
        let parent = path.parent().ok_or_else(|| io::Error::new(
            io::ErrorKind::InvalidInput, "Invalid save path"))?;
        fs::create_dir_all(parent)?;

        // RWS3, 36 bytes: magic[4], seed[8], origin[8], position[12], generator version[4].
        let mut data = Vec::with_capacity(SAVE_SIZE);
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&self.seed.to_le_bytes());
        data.extend_from_slice(&self.origin.x.to_le_bytes());
        data.extend_from_slice(&self.origin.z.to_le_bytes());
        data.extend_from_slice(&self.position.x.to_le_bytes());
        data.extend_from_slice(&self.position.y.to_le_bytes());
        data.extend_from_slice(&self.position.z.to_le_bytes());
        data.extend_from_slice(&self.generator_version.to_le_bytes());

        let temporary = path.with_extension("tmp");
        {
            let mut file = fs::File::create(&temporary)?;
            file.write_all(&data)?;
            file.sync_data()?;
        }
        fs::rename(temporary, path)?;
        Ok(())
    }
}
