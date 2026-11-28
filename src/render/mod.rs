mod overlay;
mod shader;
pub mod texture;

use std::{
    collections::HashMap,
    ffi::CString,
    mem::size_of,
    os::raw::c_void,
    ptr,
};

use crate::{
    math::{Aabb, Frustum, Mat4, Vec3},
    world::{ChunkCoord, ChunkMesh, DrawRange, Vertex, CHUNK_SIZE, LOAD_RADIUS},
};

use overlay::Overlay;
use texture::TextureSet;

const VERTEX_STRIDE: i32 = size_of::<Vertex>() as i32;

// Target internal vertical resolution. Lower = chunkier + faster.
const PIXEL_HEIGHT: i32 = 360;

struct GpuSection {
    bounds: Aabb,
    opaque: DrawRange,
    grass: DrawRange,
    water: DrawRange,
}

struct GpuChunk {
    vao: u32,
    vbo: u32,
    sections: Vec<GpuSection>,
}

#[inline]
fn loc(program: u32, name: &str) -> i32 {
    let name = CString::new(name).unwrap();
    unsafe { gl::GetUniformLocation(program, name.as_ptr()) }
}

pub struct Renderer {
    program: u32,
    sky_program: u32,
    post_program: u32,
    overlay: Overlay,

    fbo: u32,
    color_tex: u32,
    depth_rbo: u32,
    internal_w: i32,
    internal_h: i32,
    sky_vao: u32,

    chunks: HashMap<ChunkCoord, GpuChunk>,
    water_order: Vec<(f32, ChunkCoord, usize)>,
    _textures: TextureSet,

    mvp_location: i32,
    model_location: i32,
    camera_location: i32,
    time_location: i32,
    underwater_location: i32,

    sky_time_location: i32,
    sky_camera_location: i32,
    sky_right_location: i32,
    sky_up_location: i32,
    sky_forward_location: i32,
    sky_view_params_location: i32,
    sky_underwater_location: i32,

    post_resolution_location: i32,
}

impl Renderer {
    pub fn new() -> Result<Self, String> {
        assert_eq!(size_of::<Vertex>(), 28, "Vertex layout must be 28 bytes");

        println!("[RENDER] Compiling retro shaders...");
        let program = shader::create_program()?;
        let sky_program = shader::create_sky_program()?;
        let post_program = shader::create_post_program()?;
        let overlay = Overlay::new()?;
        let textures = TextureSet::new();

        let mvp_location = loc(program, "u_mvp");
        let model_location = loc(program, "u_model");
        let camera_location = loc(program, "u_camera");
        let time_location = loc(program, "u_time");
        let underwater_location = loc(program, "u_underwater");
        let albedo_location = loc(program, "u_albedo_array");
        let normal_location = loc(program, "u_normal_array");
        let fog_range_location = loc(program, "u_fog_range");

        let sky_time_location = loc(sky_program, "u_time");
        let sky_camera_location = loc(sky_program, "u_camera");
        let sky_right_location = loc(sky_program, "u_right");
        let sky_up_location = loc(sky_program, "u_up");
        let sky_forward_location = loc(sky_program, "u_forward");
        let sky_view_params_location = loc(sky_program, "u_view_params");
        let sky_underwater_location = loc(sky_program, "u_underwater");

        let post_scene_location = loc(post_program, "u_scene");
        let post_resolution_location = loc(post_program, "u_resolution");

        let fog_end = LOAD_RADIUS as f32 * CHUNK_SIZE as f32 - 4.0;
        let fog_start = (fog_end - 30.0).max(8.0);

        unsafe {
            gl::UseProgram(program);
            gl::Uniform1i(albedo_location, 0);
            gl::Uniform1i(normal_location, 1);
            gl::Uniform2f(fog_range_location, fog_start, fog_end);
            gl::UseProgram(post_program);
            gl::Uniform1i(post_scene_location, 0);
            gl::UseProgram(0);

            gl::Enable(gl::DEPTH_TEST);
            gl::DepthFunc(gl::LESS);
            gl::Enable(gl::CULL_FACE);
            gl::CullFace(gl::BACK);
            gl::FrontFace(gl::CCW);
            gl::Disable(gl::BLEND);
            gl::DepthMask(gl::TRUE);
            gl::ClearColor(0.43, 0.60, 0.74, 1.0);
        }

        let mut sky_vao = 0;
        unsafe { gl::GenVertexArrays(1, &mut sky_vao); }
        textures.bind();

        println!("[RENDER] Retro pipeline + per-section culling.");
        println!("[RENDER] Fog veil: {fog_start:.0}..{fog_end:.0} blocks");
        println!("[RENDER] Vertex stride: {VERTEX_STRIDE} bytes");

        Ok(Self {
            program, sky_program, post_program, overlay,
            fbo: 0, color_tex: 0, depth_rbo: 0,
            internal_w: 0, internal_h: 0, sky_vao,
            chunks: HashMap::with_capacity(128),
            water_order: Vec::with_capacity(256),
            _textures: textures,
            mvp_location, model_location, camera_location,
            time_location, underwater_location,
            sky_time_location, sky_camera_location, sky_right_location,
            sky_up_location, sky_forward_location,
            sky_view_params_location, sky_underwater_location,
            post_resolution_location,
        })
    }

    // --------------------------------------------------------
    // LOW-RES TARGET (recreated on resize)
    // --------------------------------------------------------
    fn ensure_target(&mut self, fb_w: i32, fb_h: i32) {
        let scale = (fb_h / PIXEL_HEIGHT).max(1);
        let iw = (fb_w / scale).max(1);
        let ih = (fb_h / scale).max(1);
        if iw == self.internal_w && ih == self.internal_h && self.fbo != 0 {
            return;
        }
        unsafe {
            if self.fbo != 0 {
                gl::DeleteFramebuffers(1, &self.fbo);
                gl::DeleteTextures(1, &self.color_tex);
                gl::DeleteRenderbuffers(1, &self.depth_rbo);
            }
            gl::GenTextures(1, &mut self.color_tex);
            gl::BindTexture(gl::TEXTURE_2D, self.color_tex);
            gl::TexImage2D(
                gl::TEXTURE_2D, 0, gl::RGBA8 as i32, iw, ih, 0,
                gl::RGBA, gl::UNSIGNED_BYTE, ptr::null(),
            );
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MIN_FILTER, gl::NEAREST as i32);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_MAG_FILTER, gl::NEAREST as i32);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_S, gl::CLAMP_TO_EDGE as i32);
            gl::TexParameteri(gl::TEXTURE_2D, gl::TEXTURE_WRAP_T, gl::CLAMP_TO_EDGE as i32);

            gl::GenRenderbuffers(1, &mut self.depth_rbo);
            gl::BindRenderbuffer(gl::RENDERBUFFER, self.depth_rbo);
            gl::RenderbufferStorage(gl::RENDERBUFFER, gl::DEPTH_COMPONENT24, iw, ih);

            gl::GenFramebuffers(1, &mut self.fbo);
            gl::BindFramebuffer(gl::FRAMEBUFFER, self.fbo);
            gl::FramebufferTexture2D(
                gl::FRAMEBUFFER, gl::COLOR_ATTACHMENT0,
                gl::TEXTURE_2D, self.color_tex, 0,
            );
            gl::FramebufferRenderbuffer(
                gl::FRAMEBUFFER, gl::DEPTH_ATTACHMENT,
                gl::RENDERBUFFER, self.depth_rbo,
            );
            let status = gl::CheckFramebufferStatus(gl::FRAMEBUFFER);
            gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
            if status != gl::FRAMEBUFFER_COMPLETE {
                eprintln!("[RENDER] Low-res framebuffer incomplete: {status:#x}");
            }
        }
        self.internal_w = iw;
        self.internal_h = ih;
    }

    // --------------------------------------------------------
    // UPLOAD / UNLOAD
    // --------------------------------------------------------
    pub fn upload_chunk(&mut self, mesh: ChunkMesh) {
        let coord = mesh.coord;
        self.unload_chunk(coord);
        if mesh.vertices.is_empty() {
            return;
        }

        let mut vao = 0;
        let mut vbo = 0;
        unsafe {
            gl::GenVertexArrays(1, &mut vao);
            gl::GenBuffers(1, &mut vbo);
            gl::BindVertexArray(vao);
            gl::BindBuffer(gl::ARRAY_BUFFER, vbo);
            gl::BufferData(
                gl::ARRAY_BUFFER,
                (mesh.vertices.len() * size_of::<Vertex>()) as isize,
                mesh.vertices.as_ptr().cast(),
                gl::STATIC_DRAW,
            );
            setup_attributes();
            gl::BindVertexArray(0);
            gl::BindBuffer(gl::ARRAY_BUFFER, 0);
        }

        let sections = mesh
            .sections
            .into_iter()
            .map(|s| GpuSection {
                bounds: s.bounds,
                opaque: s.opaque,
                grass: s.grass,
                water: s.water,
            })
            .collect();

        self.chunks.insert(coord, GpuChunk { vao, vbo, sections });
    }

    pub fn unload_chunk(&mut self, coord: ChunkCoord) {
        if let Some(chunk) = self.chunks.remove(&coord) {
            unsafe {
                gl::DeleteBuffers(1, &chunk.vbo);
                gl::DeleteVertexArrays(1, &chunk.vao);
            }
        }
    }

    #[inline]
    pub fn gpu_chunk_count(&self) -> usize {
        self.chunks.len()
    }

    #[inline(always)]
    fn translation(coord: ChunkCoord, origin: ChunkCoord) -> Vec3 {
        Vec3::new(
            ((coord.x as i64 - origin.x as i64) * CHUNK_SIZE as i64) as f32,
            0.0,
            ((coord.z as i64 - origin.z as i64) * CHUNK_SIZE as i64) as f32,
        )
    }

    #[inline(always)]
    fn translated_bounds(bounds: Aabb, t: Vec3) -> Aabb {
        Aabb::new(bounds.center + t, bounds.half)
    }

    // --------------------------------------------------------
    // RENDER
    // --------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        view_projection: Mat4,
        frustum: &Frustum,
        camera: Vec3,
        origin: ChunkCoord,
        time: f32,
        underwater: bool,
        fb_width: i32,
        fb_height: i32,
        highlight: Option<Vec3>,
        ghost: Option<Vec3>,
    ) {
        self.ensure_target(fb_width, fb_height);

        // Recover camera basis from the column-major VP (roll-proof).
        let m = view_projection.0;
        let row0 = Vec3::new(m[0], m[4], m[8]);
        let row1 = Vec3::new(m[1], m[5], m[9]);
        let forward = Vec3::new(m[3], m[7], m[11]).normalized();
        let f = row1.dot(row1).sqrt();
        let right = row0.normalized();
        let up = row1 * (1.0 / f);
        let tan_half_fov = 1.0 / f;
        let aspect = f / row0.dot(row0).sqrt();

        unsafe {
            gl::BindFramebuffer(gl::FRAMEBUFFER, self.fbo);
            gl::Viewport(0, 0, self.internal_w, self.internal_h);
            gl::Clear(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT);

            // ---- SKY ----
            gl::Disable(gl::DEPTH_TEST);
            gl::DepthMask(gl::FALSE);
            gl::UseProgram(self.sky_program);
            gl::Uniform1f(self.sky_time_location, time);
            gl::Uniform3f(self.sky_camera_location, camera.x, camera.y, camera.z);
            gl::Uniform3f(self.sky_right_location, right.x, right.y, right.z);
            gl::Uniform3f(self.sky_up_location, up.x, up.y, up.z);
            gl::Uniform3f(self.sky_forward_location, forward.x, forward.y, forward.z);
            gl::Uniform2f(self.sky_view_params_location, tan_half_fov * aspect, tan_half_fov);
            gl::Uniform1i(self.sky_underwater_location, underwater as i32);
            gl::BindVertexArray(self.sky_vao);
            gl::DrawArrays(gl::TRIANGLES, 0, 3);

            // ---- TERRAIN ----
            gl::Enable(gl::DEPTH_TEST);
            gl::DepthMask(gl::TRUE);
            gl::UseProgram(self.program);
            self._textures.bind();
            gl::Uniform3f(self.camera_location, camera.x, camera.y, camera.z);
            gl::Uniform1f(self.time_location, time);
            gl::Uniform1i(self.underwater_location, underwater as i32);
        }

        self.water_order.clear();

        {
            let chunks = &self.chunks;
            let water_order = &mut self.water_order;

            for (&coord, chunk) in chunks {
                let t = Self::translation(coord, origin);
                let model = Mat4::translation(t);
                let mvp = view_projection.mul(model);
                let mut bound = false;

                for (si, section) in chunk.sections.iter().enumerate() {
                    let bounds = Self::translated_bounds(section.bounds, t);
                    if !frustum.intersects_aabb(bounds) {
                        continue;
                    }
                    if section.opaque.count == 0
                        && section.grass.count == 0
                        && section.water.count == 0
                    {
                        continue;
                    }

                    unsafe {
                        if !bound {
                            gl::UniformMatrix4fv(
                                self.mvp_location, 1, gl::FALSE, mvp.0.as_ptr(),
                            );
                            gl::UniformMatrix4fv(
                                self.model_location, 1, gl::FALSE, model.0.as_ptr(),
                            );
                            gl::BindVertexArray(chunk.vao);
                            bound = true;
                        }
                        if section.opaque.count > 0 {
                            gl::DrawArrays(
                                gl::TRIANGLES,
                                section.opaque.first,
                                section.opaque.count,
                            );
                        }
                        if section.grass.count > 0 {
                            gl::DrawArrays(
                                gl::TRIANGLES,
                                section.grass.first,
                                section.grass.count,
                            );
                        }
                    }

                    if section.water.count > 0 {
                        let dx = bounds.center.x - camera.x;
                        let dy = bounds.center.y - camera.y;
                        let dz = bounds.center.z - camera.z;
                        water_order.push((dx * dx + dy * dy + dz * dz, coord, si));
                    }
                }
            }
        }

        // ---- WATER (far to near, two-sided) ----
        self.water_order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        if !self.water_order.is_empty() {
            unsafe {
                gl::Enable(gl::BLEND);
                gl::BlendFunc(gl::SRC_ALPHA, gl::ONE_MINUS_SRC_ALPHA);
                gl::DepthMask(gl::FALSE);
                gl::Disable(gl::CULL_FACE);
            }

            for index in 0..self.water_order.len() {
                let (_, coord, si) = self.water_order[index];
                let Some(chunk) = self.chunks.get(&coord) else { continue };
                let section = &chunk.sections[si];
                if section.water.count <= 0 {
                    continue;
                }

                let t = Self::translation(coord, origin);
                let model = Mat4::translation(t);
                let mvp = view_projection.mul(model);

                unsafe {
                    gl::UniformMatrix4fv(
                        self.mvp_location, 1, gl::FALSE, mvp.0.as_ptr(),
                    );
                    gl::UniformMatrix4fv(
                        self.model_location, 1, gl::FALSE, model.0.as_ptr(),
                    );
                    gl::BindVertexArray(chunk.vao);
                    gl::DrawArrays(
                        gl::TRIANGLES,
                        section.water.first,
                        section.water.count,
                    );
                }
            }

            unsafe {
                gl::Enable(gl::CULL_FACE);
                gl::DepthMask(gl::TRUE);
                gl::Disable(gl::BLEND);
            }
        }

        // ---- SELECTION / PLACEMENT BOXES ----
        // Drawn into the low-res buffer so they get the same
        // dither + posterize as the world.
        self.overlay.draw(view_projection, highlight, ghost);

        // ---- POST TO SCREEN ----
        unsafe {
            gl::BindFramebuffer(gl::FRAMEBUFFER, 0);
            gl::Viewport(0, 0, fb_width, fb_height);
            gl::Disable(gl::DEPTH_TEST);
            gl::DepthMask(gl::FALSE);
            gl::UseProgram(self.post_program);
            gl::ActiveTexture(gl::TEXTURE0);
            gl::BindTexture(gl::TEXTURE_2D, self.color_tex);
            gl::Uniform2f(
                self.post_resolution_location,
                self.internal_w as f32,
                self.internal_h as f32,
            );
            gl::BindVertexArray(self.sky_vao);
            gl::DrawArrays(gl::TRIANGLES, 0, 3);

            gl::Enable(gl::DEPTH_TEST);
            gl::DepthMask(gl::TRUE);
            gl::BindVertexArray(0);
            gl::UseProgram(0);
        }
    }
}

// ------------------------------------------------------------
// VERTEX ATTRIBUTE LAYOUT (28 bytes)
// Position 0, Normal 12, Tint 15, Material 18, AO 19, UV 20.
// ------------------------------------------------------------
unsafe fn setup_attributes() {
    unsafe {
        gl::VertexAttribPointer(0, 3, gl::FLOAT, gl::FALSE, VERTEX_STRIDE, ptr::null());
        gl::EnableVertexAttribArray(0);
        gl::VertexAttribPointer(1, 3, gl::BYTE, gl::TRUE, VERTEX_STRIDE, 12usize as *const c_void);
        gl::EnableVertexAttribArray(1);
        gl::VertexAttribPointer(2, 3, gl::UNSIGNED_BYTE, gl::TRUE, VERTEX_STRIDE, 15usize as *const c_void);
        gl::EnableVertexAttribArray(2);
        gl::VertexAttribIPointer(3, 1, gl::UNSIGNED_BYTE, VERTEX_STRIDE, 18usize as *const c_void);
        gl::EnableVertexAttribArray(3);
        gl::VertexAttribPointer(4, 2, gl::FLOAT, gl::FALSE, VERTEX_STRIDE, 20usize as *const c_void);
        gl::EnableVertexAttribArray(4);
        gl::VertexAttribPointer(5, 1, gl::UNSIGNED_BYTE, gl::TRUE, VERTEX_STRIDE, 19usize as *const c_void);
        gl::EnableVertexAttribArray(5);
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            for chunk in self.chunks.values() {
                gl::DeleteBuffers(1, &chunk.vbo);
                gl::DeleteVertexArrays(1, &chunk.vao);
            }
            self.chunks.clear();
            if self.fbo != 0 {
                gl::DeleteFramebuffers(1, &self.fbo);
                gl::DeleteTextures(1, &self.color_tex);
                gl::DeleteRenderbuffers(1, &self.depth_rbo);
            }
            gl::DeleteVertexArrays(1, &self.sky_vao);
            gl::DeleteProgram(self.program);
            gl::DeleteProgram(self.sky_program);
            gl::DeleteProgram(self.post_program);
        }
    }
}