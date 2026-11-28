use std::{mem::size_of, ptr};

use crate::math::{Mat4, Vec3};

// ------------------------------------------------------------
// Two tiny line boxes:
//   white  = the block you are looking at (about to break)
//   green  = the cell a block would be placed into
// Depth-tested, slightly inflated so it never z-fights.
// ------------------------------------------------------------

const VS: &str = r#"
#version 330 core
layout(location = 0) in vec3 a_corner;
uniform mat4 u_mvp;
uniform vec3 u_origin;
void main() {
    gl_Position = u_mvp * vec4(u_origin + a_corner, 1.0);
}
"#;

const FS: &str = r#"
#version 330 core
uniform vec4 u_color;
out vec4 frag_color;
void main() { frag_color = u_color; }
"#;

// Unit cube corners, inflated outward by 0.004.
const E: f32 = 0.004;
const LO: f32 = -E;
const HI: f32 = 1.0 + E;

#[rustfmt::skip]
const CORNERS: [[f32; 3]; 8] = [
    [LO, LO, LO], // 0
    [HI, LO, LO], // 1
    [HI, LO, HI], // 2
    [LO, LO, HI], // 3
    [LO, HI, LO], // 4
    [HI, HI, LO], // 5
    [HI, HI, HI], // 6
    [LO, HI, HI], // 7
];

#[rustfmt::skip]
const EDGES: [u32; 24] = [
    0, 1, 1, 2, 2, 3, 3, 0, // bottom
    4, 5, 5, 6, 6, 7, 7, 4, // top
    0, 4, 1, 5, 2, 6, 3, 7, // verticals
];

fn compile(kind: u32, src: &str) -> Result<u32, String> {
    let c = std::ffi::CString::new(src).unwrap();
    unsafe {
        let s = gl::CreateShader(kind);
        gl::ShaderSource(s, 1, &c.as_ptr(), ptr::null());
        gl::CompileShader(s);
        let mut ok = 0;
        gl::GetShaderiv(s, gl::COMPILE_STATUS, &mut ok);
        if ok != gl::TRUE as i32 {
            let mut len = 0;
            gl::GetShaderiv(s, gl::INFO_LOG_LENGTH, &mut len);
            let mut buf = vec![0_i8; len.max(1) as usize];
            gl::GetShaderInfoLog(s, len, ptr::null_mut(), buf.as_mut_ptr());
            let log = std::ffi::CStr::from_ptr(buf.as_ptr())
                .to_string_lossy()
                .into_owned();
            gl::DeleteShader(s);
            return Err(format!("Overlay shader: {log}"));
        }
        Ok(s)
    }
}

pub struct Overlay {
    program: u32,
    vao: u32,
    vbo: u32,
    mvp_location: i32,
    origin_location: i32,
    color_location: i32,
}

impl Overlay {
    pub fn new() -> Result<Self, String> {
        let vs = compile(gl::VERTEX_SHADER, VS)?;
        let fs = match compile(gl::FRAGMENT_SHADER, FS) {
            Ok(s) => s,
            Err(e) => {
                unsafe { gl::DeleteShader(vs); }
                return Err(e);
            }
        };

        let program = unsafe { gl::CreateProgram() };
        unsafe {
            gl::AttachShader(program, vs);
            gl::AttachShader(program, fs);
            gl::LinkProgram(program);
            gl::DeleteShader(vs);
            gl::DeleteShader(fs);
        }

        let mut ok = 0;
        unsafe { gl::GetProgramiv(program, gl::LINK_STATUS, &mut ok); }
        if ok != gl::TRUE as i32 {
            unsafe { gl::DeleteProgram(program); }
            return Err("Overlay program link failed".to_owned());
        }

        let name = |n: &str| {
            let c = std::ffi::CString::new(n).unwrap();
            unsafe { gl::GetUniformLocation(program, c.as_ptr()) }
        };
        let mvp_location = name("u_mvp");
        let origin_location = name("u_origin");
        let color_location = name("u_color");

        let mut vao = 0;
        let mut vbo = 0;
        unsafe {
            gl::GenVertexArrays(1, &mut vao);
            gl::GenBuffers(1, &mut vbo);
            gl::BindVertexArray(vao);
            gl::BindBuffer(gl::ARRAY_BUFFER, vbo);
            gl::BufferData(
                gl::ARRAY_BUFFER,
                size_of::<[[f32; 3]; 8]>() as isize,
                CORNERS.as_ptr().cast(),
                gl::STATIC_DRAW,
            );
            gl::VertexAttribPointer(
                0, 3, gl::FLOAT, gl::FALSE,
                (size_of::<[f32; 3]>()) as i32, ptr::null(),
            );
            gl::EnableVertexAttribArray(0);

            // Element buffer is part of VAO state.
            let mut ebo = 0;
            gl::GenBuffers(1, &mut ebo);
            gl::BindBuffer(gl::ELEMENT_ARRAY_BUFFER, ebo);
            gl::BufferData(
                gl::ELEMENT_ARRAY_BUFFER,
                size_of::<[u32; 24]>() as isize,
                EDGES.as_ptr().cast(),
                gl::STATIC_DRAW,
            );
            // Intentionally leaked with the VAO; deleted in Drop via VAO.
            gl::BindVertexArray(0);
            gl::BindBuffer(gl::ARRAY_BUFFER, 0);
            Self::stash_ebo(ebo);
        }

        println!("[RENDER] Block highlight overlay ready.");

        Ok(Self {
            program,
            vao,
            vbo,
            mvp_location,
            origin_location,
            color_location,
        })
    }

    // Keep the index buffer id so Drop can free it.
    fn stash_ebo(ebo: u32) {
        EBO.with(|cell| cell.set(ebo));
    }

    fn draw_box(&self, vp: Mat4, cell: Vec3, color: [f32; 4]) {
        let mvp = vp.mul(Mat4::translation(cell));
        unsafe {
            gl::UniformMatrix4fv(
                self.mvp_location, 1, gl::FALSE, mvp.0.as_ptr(),
            );
            gl::Uniform3f(self.origin_location, 0.0, 0.0, 0.0);
            gl::Uniform4f(
                self.color_location, color[0], color[1], color[2], color[3],
            );
            gl::DrawElements(
                gl::LINES, 24, gl::UNSIGNED_INT, ptr::null(),
            );
        }
    }

    /// `target` = block under the crosshair.
    /// `place`  = adjacent cell, only when placement is legal.
    pub fn draw(
        &self,
        vp: Mat4,
        target: Option<Vec3>,
        place: Option<Vec3>,
    ) {
        if target.is_none() && place.is_none() {
            return;
        }

        unsafe {
            gl::UseProgram(self.program);
            gl::BindVertexArray(self.vao);
            gl::Enable(gl::BLEND);
            gl::BlendFunc(gl::SRC_ALPHA, gl::ONE_MINUS_SRC_ALPHA);
            gl::LineWidth(2.0);
        }

        if let Some(c) = place {
            self.draw_box(vp, c, [0.45, 1.00, 0.55, 0.55]);
        }
        if let Some(c) = target {
            self.draw_box(vp, c, [1.0, 1.0, 1.0, 0.90]);
        }

        unsafe {
            gl::LineWidth(1.0);
            gl::Disable(gl::BLEND);
            gl::BindVertexArray(0);
            gl::UseProgram(0);
        }
    }
}

thread_local! {
    static EBO: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

impl Drop for Overlay {
    fn drop(&mut self) {
        unsafe {
            let ebo = EBO.with(|c| c.get());
            if ebo != 0 {
                gl::DeleteBuffers(1, &ebo);
            }
            gl::DeleteBuffers(1, &self.vbo);
            gl::DeleteVertexArrays(1, &self.vao);
            gl::DeleteProgram(self.program);
        }
    }
}