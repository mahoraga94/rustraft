mod camera;
mod math;
mod render;
mod world;
mod wmake;

use std::{
    collections::HashMap,
    fs::File,
    io::Read,
    ffi::CStr,
    os::raw::c_void,
    ptr,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use glfw::{
    Action, Context, CursorMode, Key, MouseButton, WindowEvent,
};

use camera::{Player, PlayerInput};
use math::{Frustum, Vec3};
use render::Renderer;
use world::{osmtoworld::OsmWorld, save::{SaveState, WORLD_GENERATION_VERSION}, ChunkCoord, World};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

/// Auto-repeat interval while a mouse button is held.
const ACTION_REPEAT: f32 = 0.20;

#[inline]
fn gl_string(name: u32) -> String {
    unsafe {
        let pointer = gl::GetString(name);
        if pointer.is_null() {
            "Unavailable".to_owned()
        } else {
            CStr::from_ptr(pointer.cast()).to_string_lossy().into_owned()
        }
    }
}

#[inline(always)]
fn pressed(keys: &HashMap<Key, Action>, key: Key) -> bool {
    matches!(keys.get(&key), Some(&Action::Press) | Some(&Action::Repeat))
}

fn save_state(seed: u64, world: &World, player: &Player, separate_path: Option<&Path>) {
    let save = SaveState::new(seed, world.origin_chunk, player.position);
    let result = if let Some(path) = separate_path { save.save_to(path) } else { save.save() };
    if let Err(error) = result {
        eprintln!("[SAVE] Could not save player state: {error}");
    }
}

fn source_save_path(source: &Path, kind: &str) -> PathBuf {
    // Every imported source receives an independent save, stable across runs.
    let identity = source.canonicalize().unwrap_or_else(|_| source.to_path_buf());
    let identity_text = identity.to_string_lossy();
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for &byte in identity_text.as_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    if let Ok(metadata) = std::fs::metadata(source) {
        hash ^= metadata.len();
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        if let Ok(modified) = metadata.modified() {
            if let Ok(age) = modified.duration_since(UNIX_EPOCH) {
                hash ^= age.as_secs();
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
                hash ^= age.subsec_nanos() as u64;
            }
        }
    }
    let mut base = if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
        PathBuf::from(xdg)
    } else if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home).join(".local/share")
    } else {
        PathBuf::from(".")
    };
    base.push("rustraft");
    base.push(format!("world-{kind}-{hash:016x}.rws"));
    base
}

fn parse_cli() -> Result<(Option<PathBuf>, Option<PathBuf>), String> {
    let mut args = std::env::args_os().skip(1);
    let mut pbf = None;
    let mut bmap = None;
    while let Some(arg) = args.next() {
        if arg == "--pbf" {
            let path = args.next().ok_or_else(|| "--pbf requires a file path".to_owned())?;
            if pbf.replace(PathBuf::from(path)).is_some() {
                return Err("--pbf may only be supplied once".to_owned());
            }
        } else if arg == "--bmap" {
            let path = args.next().ok_or_else(|| "--bmap requires a BMAP v2 file path".to_owned())?;
            if bmap.replace(PathBuf::from(path)).is_some() {
                return Err("--bmap may only be supplied once".to_owned());
            }
        } else if arg == "--help" || arg == "-h" {
            println!("Rustraft usage:
  rustraft                       Start a procedural world
  rustraft --pbf file.pbf        Build a world from an OpenStreetMap PBF extract
  rustraft --bmap country.bmap   Build a finite country world from BMAP v2
  rustraft --wmake Nepal         Generate Nepal.bmap");
            std::process::exit(0);
        } else {
            return Err(format!("Unknown argument: {:?}
Use --help for usage", arg));
        }
    }
    if pbf.is_some() && bmap.is_some() {
        return Err("--pbf and --bmap are mutually exclusive world sources".to_owned());
    }
    Ok((pbf, bmap))
}

// SplitMix64 avalanche: decorrelates the OS entropy word before it becomes a
// deterministic world key. A uniform 64-bit seed repeats with probability
// 1 / 2^64 for any single independently generated pair of worlds.
#[inline]
fn mix_world_seed(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn create_world_seed() -> u64 {
    let mut bytes = [0_u8; 8];
    if let Ok(mut entropy) = File::open("/dev/urandom") {
        if entropy.read_exact(&mut bytes).is_ok() {
            return mix_world_seed(u64::from_le_bytes(bytes));
        }
    }
    // Portable fallback for systems without /dev/urandom. Linux/Arch uses the
    // OS entropy path above; this fallback is mixed with time and process ID.
    let time = SystemTime::now().duration_since(UNIX_EPOCH)
        .unwrap_or_default().as_nanos() as u64;
    mix_world_seed(time ^ (std::process::id() as u64).rotate_left(29)
        ^ 0x5255_5354_5241_4654)
}

fn main() {
    if std::env::args_os().nth(1).as_deref()
    == Some(std::ffi::OsStr::new("--wmake"))
{
    let Some(country) = std::env::args_os().nth(2) else {
        eprintln!("Usage: rustraft --wmake <country>");
        std::process::exit(2);
    };

    if let Err(error) =
        wmake::build_country(&country.to_string_lossy())
    {
        eprintln!("[WMAKE] Error: {error}");
        std::process::exit(1);
    }

    return;
}
    let (pbf_path, bmap_path) = match parse_cli() {
        Ok(paths) => paths,
        Err(error) => {
            eprintln!("[ARGS] {error}");
            std::process::exit(2);
        }
    };
    // Parse/import once before the render loop. The immutable result is shared
    // by the background chunk worker; no PBF file IO happens during gameplay.
    let osm_world = pbf_path.as_ref().map(|path| {
        Arc::new(OsmWorld::load(path).unwrap_or_else(|error| {
            eprintln!("[OSM] Failed to import {}: {error}", path.display());
            std::process::exit(1);
        }))
    });
    let bmap_world = bmap_path.as_ref().map(|path| {
        Arc::new(world::bmap::BmapWorld::load(path).unwrap_or_else(|error| {
            eprintln!("[BMAP] Failed to load {}: {error}", path.display());
            std::process::exit(1);
        }))
    });
    let pbf_save = pbf_path.as_ref().map(|path| source_save_path(path, "pbf"));
    let bmap_save = bmap_path.as_ref().map(|path| source_save_path(path, "bmap"));
    let separate_save = pbf_save.as_deref().or(bmap_save.as_deref());

    println!("========================================");
    println!("       RUSTRAFT WORLD ENGINE");
    println!("========================================");

    println!("[BOOT] Initializing GLFW...");
    let mut glfw = glfw::init_no_callbacks().expect("GLFW initialization failed");

    glfw.window_hint(glfw::WindowHint::ContextVersion(3, 3));
    glfw.window_hint(glfw::WindowHint::OpenGlProfile(glfw::OpenGlProfileHint::Core));
    glfw.window_hint(glfw::WindowHint::Resizable(true));

    let (mut window, events) = glfw
        .create_window(WIDTH, HEIGHT, "RUSTRAFT | Infinite Exploration",
            glfw::WindowMode::Windowed)
        .expect("Could not create GLFW window");

    window.make_current();
    window.set_key_polling(true);
    window.set_cursor_pos_polling(true);
    window.set_mouse_button_polling(true);
    window.set_framebuffer_size_polling(true);
    glfw.set_swap_interval(glfw::SwapInterval::Sync(1));

    println!("[BOOT] Loading OpenGL...");
    gl::load_with(|symbol| match window.get_proc_address(symbol) {
        glfw::GLProc::Some(function) => function as *const () as *const c_void,
        glfw::GLProc::None => ptr::null(),
    });

    println!();
    println!("------------- GPU ----------------");
    println!("Renderer : {}", gl_string(gl::RENDERER));
    println!("Vendor   : {}", gl_string(gl::VENDOR));
    println!("OpenGL   : {}", gl_string(gl::VERSION));
    println!("GLSL     : {}", gl_string(gl::SHADING_LANGUAGE_VERSION));
    println!("----------------------------------");

    // Keep imported-map player state separate from the default procedural world.
    let previous_save = if let Some(path) = separate_save {
        SaveState::load_from(path)
    } else {
        SaveState::load()
    };
    let seed = match previous_save {
        Some(saved) if saved.legacy_seed => {
            println!("[SAVE] Upgrading legacy 32-bit seed to fresh 64-bit world entropy.");
            create_world_seed()
        }
        Some(saved) => saved.seed,
        None => create_world_seed(),
    };
    let origin = previous_save.map_or_else(
        || {
            if let Some(ref map) = bmap_world {
                let (x, z) = map.spawn_chunk();
                ChunkCoord::new(x, z)
            } else {
                ChunkCoord::new(0, 0)
            }
        },
        |s| s.origin,
    );

    match previous_save {
        Some(saved) if saved.legacy_seed => {
            println!("[WORLD] Re-seeded legacy world as 0x{seed:016X}.");
        }
        Some(_) => println!("[SAVE] Existing 64-bit world seed retained: 0x{seed:016X}."),
        None => println!("[WORLD] Created random 64-bit world seed: 0x{seed:016X}"),
    }

    println!("[BOOT] Creating renderer...");
    let mut renderer = Renderer::new().expect("Renderer initialization failed");

    println!("[BOOT] Starting world streamer...");
    let mut world = if let Some(ref imported) = osm_world {
        World::new_osm(seed, origin, Arc::clone(imported))
    } else if let Some(ref map) = bmap_world {
        World::new_bmap(seed, origin, Arc::clone(map))
    } else {
        World::new(seed, origin)
    };

    let initial_position = match previous_save {
        Some(saved) if saved.generator_version >= WORLD_GENERATION_VERSION && !saved.legacy_seed => saved.position,
        Some(saved) => {
            println!(
                "[SAVE] Terrain generation updated (v{} -> v{}); moving old position to safe highland spawn.",
                saved.generator_version,
                WORLD_GENERATION_VERSION,
            );
            world.spawn_position
        }
        None => world.spawn_position,
    };
    let mut player = Player::new(initial_position, &world);

    // Persist a newly generated random seed before entering the game loop. A
    // crash during the first session must not silently create another world.
    save_state(seed, &world, &player, separate_save);
    world.update_streaming(player.position.x, player.position.z);

    let mut mouse_captured = true;
    window.set_cursor_mode(CursorMode::Disabled);

    let mut key_state: HashMap<Key, Action> = HashMap::with_capacity(32);

    // Mouse action state: (held, time until next auto-repeat).
    let mut break_held = false;
    let mut place_held = false;
    let mut break_timer = 0.0_f32;
    let mut place_timer = 0.0_f32;
    let mut break_now = false;
    let mut place_now = false;

    let (mut fb_width, mut fb_height) = window.get_framebuffer_size();
    if fb_width > 0 && fb_height > 0 {
        unsafe { gl::Viewport(0, 0, fb_width, fb_height); }
    }

    println!();
    println!("------------- CONTROLS -------------");
    println!("WASD        : Move / strafe");
    println!("MOUSE       : Look");
    println!("LEFT CLICK  : Break block");
    println!("RIGHT CLICK : Place the block you are pointing at");
    println!("MIDDLE      : Pick block (same as place)");
    println!("SPACE       : Jump / swim upward");
    println!("SHIFT       : Sprint  (L or R)");
    println!("CTRL        : Crouch / swim downward  (L or R)");
    println!("TAB         : Release / capture mouse");
    println!("ESC         : Exit");
    println!("------------------------------------");
    println!();

    let start = Instant::now();
    let mut last_frame = Instant::now();
    let mut last_save = Instant::now();
    let mut last_stats = Instant::now();
    let mut saved_origin = world.origin_chunk;
    let mut saved_position = player.position;

    println!("[ENGINE] Entering streaming game loop.");

    while !window.should_close() {
        glfw.poll_events();

        break_now = false;
        place_now = false;

        // ----------------------------------------------------
        // EVENTS
        // ----------------------------------------------------
        for (_, event) in glfw::flush_messages(&events) {
            match event {
                WindowEvent::Key(key, _, action, _) => {
                    key_state.insert(key, action);
                    if action == Action::Press {
                        match key {
                            Key::Escape => window.set_should_close(true),
                            Key::Tab => {
                                mouse_captured = !mouse_captured;
                                window.set_cursor_mode(if mouse_captured {
                                    CursorMode::Disabled
                                } else {
                                    CursorMode::Normal
                                });
                                player.reset_mouse();
                                break_held = false;
                                place_held = false;
                                println!("[INPUT] Mouse captured: {mouse_captured}");
                            }
                            _ => {}
                        }
                    }
                }
                WindowEvent::MouseButton(button, action, _) => {
                    if !mouse_captured {
                        continue;
                    }
                    let down = action == Action::Press;
                    match button {
                        MouseButton::Button1 => {
                            break_held = down;
                            if down {
                                break_now = true;
                                break_timer = ACTION_REPEAT;
                            }
                        }
                        MouseButton::Button2 | MouseButton::Button3 => {
                            place_held = down;
                            if down {
                                place_now = true;
                                place_timer = ACTION_REPEAT;
                            }
                        }
                        _ => {}
                    }
                }
                WindowEvent::CursorPos(x, y) => {
                    if mouse_captured {
                        player.mouse_motion(x, y);
                    }
                }
                WindowEvent::FramebufferSize(width, height) => {
                    fb_width = width;
                    fb_height = height;
                    if width > 0 && height > 0 {
                        unsafe { gl::Viewport(0, 0, width, height); }
                    }
                }
                _ => {}
            }
        }

        if fb_width <= 0 || fb_height <= 0 {
            std::thread::sleep(Duration::from_millis(40));
            last_frame = Instant::now();
            continue;
        }

        let now = Instant::now();
        let dt = (now - last_frame).as_secs_f32().clamp(0.0, 0.05);
        last_frame = now;

        let input = PlayerInput {
            forward: pressed(&key_state, Key::W),
            backward: pressed(&key_state, Key::S),
            left: pressed(&key_state, Key::A),
            right: pressed(&key_state, Key::D),
            jump: pressed(&key_state, Key::Space),
            sprint: pressed(&key_state, Key::LeftShift)
                || pressed(&key_state, Key::RightShift),
            crouch: pressed(&key_state, Key::LeftControl)
                || pressed(&key_state, Key::RightControl),
        };

        player.update(&world, input, dt);

        world.rebase_player(&mut player.position);
        world.update_streaming(player.position.x, player.position.z);

        // Publish the body box BEFORE any placement test.
        player.publish_body(&mut world);

        // ----------------------------------------------------
        // TARGETING
        // ----------------------------------------------------
        let eye = player.eye_position();
        let aim = player.forward();
        let hit = world.raycast(eye, aim, player.reach());

        let mut highlight = None;
        let mut ghost = None;
        let mut picked: u8 = world::AIR;

        if let Some(h) = hit {
            highlight = Some(Vec3::new(
                h.block[0] as f32, h.block[1] as f32, h.block[2] as f32,
            ));
            picked = world.block_at_world(
                h.block[0] as f32 + 0.5,
                h.block[1] as f32 + 0.5,
                h.block[2] as f32 + 0.5,
            );

            // Only show the green cell when placement is real.
            if h.normal != [0, 0, 0] {
                let cell = h.place_cell();
                if world.can_place(cell, picked) {
                    ghost = Some(Vec3::new(
                        cell[0] as f32, cell[1] as f32, cell[2] as f32,
                    ));
                }
            }
        }

        // ----------------------------------------------------
        // BREAK / PLACE (with hold-to-repeat)
        // ----------------------------------------------------
        if mouse_captured {
            if break_held {
                break_timer -= dt;
                if break_timer <= 0.0 {
                    break_now = true;
                    break_timer = ACTION_REPEAT;
                }
            }
            if place_held {
                place_timer -= dt;
                if place_timer <= 0.0 {
                    place_now = true;
                    place_timer = ACTION_REPEAT;
                }
            }

            if let Some(h) = hit {
                if break_now {
                    world.break_block(h.block);
                }
                if place_now && h.normal != [0, 0, 0] {
                    // Build with exactly the block we are pointing at.
                    world.place_block(h.place_cell(), picked);
                }
            }
        }

        // ----------------------------------------------------
        // STREAMING / REMESH
        // ----------------------------------------------------
        while let Some(coord) = world.take_evicted_chunk() {
            renderer.unload_chunk(coord);
        }

        // Edited chunks first, so feedback is immediate.
        if let Some(mesh) = world.take_remeshed_chunk() {
            renderer.upload_chunk(mesh);
        }
        for _ in 0..2 {
            if let Some(mesh) = world.take_ready_chunk() {
                renderer.upload_chunk(mesh);
            }
        }

        // ----------------------------------------------------
        // SAVE
        // ----------------------------------------------------
        let dx = player.position.x - saved_position.x;
        let dy = player.position.y - saved_position.y;
        let dz = player.position.z - saved_position.z;
        let moved_sq = dx * dx + dy * dy + dz * dz;
        let origin_changed = world.origin_chunk != saved_origin;

        if last_save.elapsed() >= Duration::from_secs(20)
            && (origin_changed || moved_sq > 9.0)
        {
            save_state(seed, &world, &player, separate_save);
            last_save = Instant::now();
            saved_origin = world.origin_chunk;
            saved_position = player.position;
        }

        // ----------------------------------------------------
        // RENDER
        // ----------------------------------------------------
        let aspect = fb_width as f32 / fb_height as f32;
        let view_projection = player.view_projection(aspect);
        let frustum = Frustum::from_view_projection(view_projection);
        let camera_position = player.eye_position();
        let elapsed = start.elapsed().as_secs_f32();

        let underwater = world.is_water_at_world(
            camera_position.x, camera_position.y, camera_position.z,
        );

        renderer.render(
            view_projection,
            &frustum,
            camera_position,
            world.origin_chunk,
            elapsed,
            underwater,
            fb_width,
            fb_height,
            highlight,
            ghost,
        );

        window.swap_buffers();

        if last_stats.elapsed() >= Duration::from_secs(3) {
            println!(
                "[STREAM] CPU: {} | pending: {} | GPU: {} | remesh: {}",
                world.loaded_count(),
                world.pending_count(),
                renderer.gpu_chunk_count(),
                world.remesh_pending(),
            );
            last_stats = Instant::now();
        }
    }

    println!("[SAVE] Saving player state...");
    save_state(seed, &world, &player, separate_save);

    println!("[ENGINE] Releasing GPU resources...");
    drop(renderer);

    println!("[ENGINE] Stopping terrain worker...");
    drop(world);

    println!("[ENGINE] Shutdown complete.");
}
