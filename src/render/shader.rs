use std::{
    ffi::{CStr, CString},
    ptr,
};

// ============================================================
// SHARED DISPLAY TRANSFORM
// Compact filmic rolloff shared by terrain and sky.
// Work remains in linear space until this final transform.
// ============================================================
const GLSL_DISPLAY: &str = r#"
const float EXPOSURE = 1.20;
const vec3 SKY_HORIZON = vec3(0.66, 0.70, 0.67);
const vec3 SKY_ZENITH  = vec3(0.13, 0.23, 0.40);
const vec3 SUN_DIR     = vec3(-0.4490, 0.8182, 0.3592);
const vec3 SUN_TINT    = vec3(1.00, 0.82, 0.60);
const vec3 UNDER_DEEP  = vec3(0.008, 0.055, 0.095);

vec3 display(vec3 c) {
    c = max(c * EXPOSURE, vec3(0.0));
    // Reinhard: a few multiplies, no expensive filmic curve.
    c = c / (vec3(1.0) + c);
    return sqrt(c);
}
"#;

// ============================================================
// TERRAIN VERTEX
// Translation-only models are assumed, as in the original renderer.
// One larger, world-anchored wave keeps foliage motion inexpensive.
// ============================================================
pub const VERTEX_SHADER: &str = r#"
#version 330 core

layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec3 a_tint;
layout(location = 3) in uint a_material;
layout(location = 4) in vec2 a_uv;
layout(location = 5) in float a_ao;

uniform mat4 u_mvp;
uniform mat4 u_model;
uniform float u_time;

out vec3 v_world;
out vec3 v_normal;
out vec3 v_tint;
out vec2 v_uv;
out float v_ao;
flat out int v_material;

void main() {
    vec3 pos = a_position;

    if (a_material == 12u || a_material == 11u) {
        vec3 wp = (u_model * vec4(a_position, 1.0)).xyz;
        bool blade = (a_material == 12u);
        float heightWeight = blade
            ? clamp(fract(wp.y + 0.02), 0.0, 1.0)
            : 1.0;
        float amplitude = blade ? 0.060 : 0.022;
        float wind = sin(u_time * 0.94 + wp.x * 0.19 + wp.z * 0.16);
        float sway = wind * amplitude * heightWeight;
        pos.x += sway;
        pos.z += sway * 0.58;
    }

    vec4 world = u_model * vec4(pos, 1.0);
    v_world = world.xyz;
    v_normal = mat3(u_model) * a_normal;
    v_tint = a_tint;
    v_uv = a_uv;
    v_ao = a_ao;
    v_material = int(a_material);
    gl_Position = u_mvp * vec4(pos, 1.0);
}
"#;

// ============================================================
// TERRAIN FRAGMENT HEADER
// ============================================================
const TERRAIN_FS_HEAD: &str = r#"
#version 330 core
precision highp float;
precision highp int;

in vec3 v_world;
in vec3 v_normal;
in vec3 v_tint;
in vec2 v_uv;
in float v_ao;
flat in int v_material;

uniform vec3 u_camera;
uniform float u_time;
uniform sampler2DArray u_albedo_array;
uniform sampler2DArray u_normal_array;
uniform vec2 u_fog_range;
uniform int u_underwater;

out vec4 frag_color;

const int MAT_LEAVES      = 11;
const int MAT_GRASS_BLADE = 12;
const int MAT_CRYSTAL     = 14;
const int MAT_WATER       = 15;
const int MAT_SNOW        = 16;
const int MAT_OBSIDIAN    = 27;
const int MAT_MAGMA       = 28;
const int MAT_ICE         = 29;
const int MAT_PACKED_ICE  = 30;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
"#;

// ============================================================
// TERRAIN FRAGMENT MAIN
// One albedo lookup for opaque blocks. Flat foliage and water skip
// the normal-map lookup; fog uses squared distance to avoid sqrt on
// nearby geometry. Material-only effects remain behind flat branches.
// ============================================================
const TERRAIN_FS_MAIN: &str = r#"
void main() {
    bool water = (v_material == MAT_WATER);
    bool foliage = (v_material == MAT_LEAVES || v_material == MAT_GRASS_BLADE);
    bool shiny = (v_material == MAT_ICE || v_material == MAT_PACKED_ICE
               || v_material == MAT_OBSIDIAN || v_material == MAT_CRYSTAL);

    vec3 N0 = normalize(v_normal);
    vec3 N = N0;
    vec4 albedo = vec4(1.0);
    vec3 base = v_tint;

    if (!water) {
        vec3 layer = vec3(v_uv, float(v_material));
        // GL_SRGB8_ALPHA8 arrays are already decoded by the sampler.
        albedo = texture(u_albedo_array, layer);
        base = albedo.rgb * v_tint;

        // Leaves and grass use their geometric normal. Their normal map
        // would add a texture fetch without improving the block silhouette.
        if (!foliage) {
            vec3 T = abs(N0.x) > 0.5
                ? vec3(0.0, 0.0, 1.0)
                : vec3(1.0, 0.0, 0.0);
            vec3 B = abs(N0.y) > 0.5
                ? vec3(0.0, 0.0, 1.0)
                : vec3(0.0, 1.0, 0.0);
            vec3 tn = texture(u_normal_array, layer).xyz * 2.0 - 1.0;
            N = normalize(N0 + (T * tn.x + B * tn.y) * 0.34);
        }
    }

    float ndl = dot(N, SUN_DIR);
    float wrapped = clamp(ndl * 0.5 + 0.5, 0.0, 1.0);
    float sun = wrapped * wrapped;

    float ao = clamp(v_ao, 0.30, 1.0);
    vec3 groundBounce = vec3(0.22, 0.18, 0.13);
    vec3 skyBounce = vec3(0.31, 0.39, 0.50);
    vec3 ambient = mix(groundBounce, skyBounce, N0.y * 0.5 + 0.5);

    // Strong readable face lighting, but retain detail in shadowed faces.
    float faceTone = N0.y > 0.5 ? 1.07 : (N0.y < -0.5 ? 0.76 : 0.91);
    base *= faceTone;
    vec3 color = base * (ambient * (ao * ao)
               + vec3(1.32, 1.15, 0.91) * sun * mix(0.48, 1.0, ao));

    if (water) {
        // The mesher packs a downhill direction into water-vertex tint.
        // Rivers therefore animate along their own local fall line instead of
        // every stream mysteriously flowing toward the same compass bearing.
        vec2 encodedFlow = v_tint.rg * 2.0 - 1.0;
        float encodedLength = length(encodedFlow);
        float stillAngle = sin(v_world.x * 0.0027 + v_world.z * 0.0019) * 3.14159265
                         + cos(v_world.x * 0.0013 - v_world.z * 0.0022) * 0.7;
        vec2 flowDir = encodedLength > 0.12
            ? encodedFlow / encodedLength
            : normalize(vec2(cos(stillAngle), sin(stillAngle)));
        vec2 crossDir = vec2(-flowDir.y, flowDir.x);
        float flowSpeed = mix(0.14, 1.38, v_tint.b);
        float along = dot(v_world.xz, flowDir);
        float across = dot(v_world.xz, crossDir);
        float currentPhase = along * 1.62 - u_time * (0.42 + flowSpeed * 2.10)
                           + sin(across * 0.43 + u_time * 0.16) * 0.62;
        float crossPhase = across * 1.18 + u_time * (0.18 + flowSpeed * 0.56)
                         + sin(along * 0.31 - u_time * 0.28) * 0.35;
        vec2 wave = flowDir * (cos(currentPhase) * 0.095)
                  + crossDir * (cos(crossPhase) * 0.040);
        N = normalize(N0 + vec3(wave.x, 0.0, wave.y));
        vec3 V = normalize(u_camera - v_world);
        float fresnel = 1.0 - max(dot(N, V), 0.0);
        fresnel *= fresnel;
        fresnel *= fresnel;

        float waterLight = clamp(dot(N, SUN_DIR) * 0.5 + 0.5, 0.0, 1.0);
        vec3 deepWater = vec3(0.012, 0.075, 0.115);
        vec3 shallowWater = vec3(0.075, 0.30, 0.34);
        vec3 waterColor = mix(deepWater, shallowWater, waterLight);
        waterColor = mix(waterColor, SKY_HORIZON, fresnel * 0.72);

        // Thin moving highlights communicate current direction on flat rivers.
        float streamLines = sin(currentPhase * 1.75 + sin(crossPhase) * 0.55);
        float currentGlint = smoothstep(0.72, 0.97, streamLines) * 0.11;
        waterColor += vec3(0.20, 0.42, 0.44) * currentGlint;

        // Vertical water faces become falling sheets: streaks move down the
        // Y axis instead of using the horizontal river-wave pattern.
        if (abs(N0.y) < 0.52) {
            float fallPhase = v_world.y * 2.65 - u_time * (2.6 + flowSpeed * 2.2)
                            + across * 0.72 + sin(along * 0.31) * 0.42;
            float fallStreak = 0.5 + 0.5 * sin(fallPhase);
            float foam = smoothstep(0.76, 0.98, fallStreak);
            waterColor = mix(waterColor, vec3(0.28, 0.62, 0.65), foam * 0.34);
            waterColor += vec3(0.025, 0.075, 0.082) * (1.0 - fallStreak) * 0.18;
        }

        vec3 H = normalize(SUN_DIR + V);
        float glint = max(dot(N, H), 0.0);
        glint *= glint;
        glint *= glint;
        glint *= glint;
        waterColor += SUN_TINT * glint * 0.95;
        color = waterColor;
    } else {
        if (foliage) {
            float backlight = clamp(-ndl, 0.0, 1.0);
            color += base * vec3(0.76, 1.08, 0.47) * backlight * 0.30 * ao;
        }

        if (shiny) {
            vec3 V = normalize(u_camera - v_world);
            vec3 H = normalize(SUN_DIR + V);
            float fresnel = 1.0 - max(dot(N, V), 0.0);
            color += SKY_HORIZON * (fresnel * fresnel) * 0.20;
            float spec = max(dot(N, H), 0.0);
            spec *= spec;
            spec *= spec;
            spec *= spec;
            color += SUN_TINT * spec * 0.58;
        }

        if (v_material == MAT_CRYSTAL) {
            float pulse = 0.5 + 0.5 * sin(u_time * 1.15
                        + v_world.x * 0.52 + v_world.z * 0.39);
            color += vec3(0.16, 0.40, 0.82) * (0.28 + 0.62 * pulse);
        }

        if (v_material == MAT_MAGMA) {
            float glow = smoothstep(0.18, 0.72, albedo.r - albedo.b);
            float pulse = 0.88 + 0.12 * sin(u_time * 1.7 + v_world.x * 1.35);
            vec3 ember = mix(vec3(1.0, 0.19, 0.035),
                             vec3(1.0, 0.66, 0.22), glow);
            color += ember * glow * 1.25 * pulse;
        }

        if (v_material == MAT_SNOW) {
            vec2 cell = floor(v_world.xz * 11.0);
            float sparkle = hash12(cell);
            if (sparkle > 0.982) {
                float twinkle = 0.55 + 0.45 * sin(u_time * 2.2 + sparkle * 83.0);
                color += vec3(0.82, 0.91, 1.0) * twinkle * 0.27;
            }
        }
    }

    // Underwater fog uses true 3D distance. Atmospheric fog is mostly horizontal:
    // a city hundreds of blocks above the player should remain visible, while
    // the streamed-world edge still fades naturally in the XZ plane.
    vec3 ray = v_world - u_camera;
    float trueDistSq = dot(ray, ray);
    if (u_underwater == 1) {
        float waterFog = smoothstep(0.0, 484.0, trueDistSq);
        color = mix(color, UNDER_DEEP, waterFog);
    } else {
        float horizontalDistSq = dot(ray.xz, ray.xz);
        float fogDistSq = horizontalDistSq + ray.y * ray.y * 0.002;
        float fogStart = max(u_fog_range.x, 0.0);
        float fogEnd = max(u_fog_range.y, fogStart + 0.01);
        float fog = smoothstep(fogStart * fogStart, fogEnd * fogEnd, fogDistSq);
        if (fog > 0.001) {
            float invDist = inversesqrt(max(trueDistSq, 1e-4));
            float sunPath = max(dot(ray * invDist, SUN_DIR), 0.0);
            float scatter = sunPath * sunPath;
            scatter *= sunPath;
            vec3 fogColor = SKY_HORIZON
                          + vec3(0.24, 0.16, 0.075) * scatter;
            color = mix(color, fogColor, fog);
        }
    }

    frag_color = vec4(display(color), water ? 0.88 : 1.0);
}
"#;

// ============================================================
// SKY VERTEX
// Fullscreen triangle: no vertex buffer or per-frame geometry.
// ============================================================
pub const SKY_VERTEX_SHADER: &str = r#"
#version 330 core
out vec2 v_ndc;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_ndc = p * 2.0 - 1.0;
    gl_Position = vec4(v_ndc, 0.0, 1.0);
}
"#;

// ============================================================
// SKY FRAGMENT HEADER
// Single-octave value noise creates broad, soft cloud banks. It is
// evaluated only for upward-facing sky rays to keep the sky inexpensive.
// ============================================================
const SKY_FS_HEAD: &str = r#"
#version 330 core
precision highp float;
precision highp int;
in vec2 v_ndc;
uniform vec3 u_camera;
uniform float u_time;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_forward;
uniform vec2 u_view_params;
uniform int u_underwater;
out vec4 frag_color;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash12(i);
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
"#;

// ============================================================
// SKY FRAGMENT MAIN
// Pale blue-green atmosphere, warm sun bloom and wind-driven cloud
// banks. No ray marching, 3D noise, or additional render targets.
// ============================================================
const SKY_FS_MAIN: &str = r#"
void main() {
    vec3 rd = normalize(u_forward
        + u_right * v_ndc.x * u_view_params.x
        + u_up    * v_ndc.y * u_view_params.y);

    if (u_underwater == 1) {
        float depthTint = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
        vec3 underwaterSky = mix(UNDER_DEEP, vec3(0.035, 0.18, 0.23), depthTint);
        frag_color = vec4(display(underwaterSky), 1.0);
        return;
    }

    float h = clamp(rd.y, 0.0, 1.0);
    float skyCurve = h * (0.72 + 0.28 * h);
    vec3 color = mix(SKY_HORIZON, SKY_ZENITH, skyCurve);

    // Sun disc plus a broad, inexpensive atmospheric halo.
    float sunDot = max(dot(rd, SUN_DIR), 0.0);
    float sun2 = sunDot * sunDot;
    float halo = sun2 * sun2;
    color += SUN_TINT * (halo * 0.10 + sun2 * sun2 * sun2 * 0.055);
    color += SUN_TINT * smoothstep(0.99925, 0.99972, sunDot) * 2.6;

    // Project the view ray onto a distant cloud plane. Clamp the
    // horizon projection to avoid enormous coordinates near rd.y=0.
    if (rd.y > 0.035) {
        float planeT = clamp((112.0 - u_camera.y) / max(rd.y, 0.12), 0.0, 460.0);
        vec2 cloudWorld = u_camera.xz + rd.xz * planeT;
        vec2 drift = u_time * vec2(0.0036, 0.00135);
        // Elongated coordinates make wind-stretched cloud banks. One
        // four-corner noise evaluation is enough at the retro pixel scale.
        vec2 p = cloudWorld * vec2(0.0092, 0.0068) + drift;
        float cloudField = valueNoise(p);
        float cloud = smoothstep(0.485, 0.695, cloudField);
        float softEdge = smoothstep(0.46, 0.57, cloudField)
                       * (1.0 - smoothstep(0.67, 0.79, cloudField));
        cloud *= smoothstep(0.035, 0.19, rd.y);

        // Cool undersides and warm sunlit tops give the clouds depth
        // without volumetric integration or extra texture samples.
        float cloudSun = max(dot(rd, SUN_DIR), 0.0);
        vec3 cloudShadow = vec3(0.28, 0.34, 0.39);
        vec3 cloudTop = vec3(0.91, 0.89, 0.80);
        vec3 cloudColor = mix(cloudShadow, cloudTop,
                              0.48 + 0.42 * cloudSun + 0.10 * h);
        cloudColor += SUN_TINT * softEdge * cloudSun * 0.075;
        color = mix(color, cloudColor, cloud * 0.88);

        // A very light haze at the base of the cloud bank.
        float haze = smoothstep(0.035, 0.11, rd.y) * (1.0 - smoothstep(0.11, 0.25, rd.y));
        color = mix(color, SKY_HORIZON + vec3(0.055, 0.035, 0.012), haze * 0.18);
    }

    // Smoothly fade the sky into the same distant color used by terrain fog.
    color = mix(SKY_HORIZON, color, smoothstep(-0.14, 0.025, rd.y));
    frag_color = vec4(display(color), 1.0);
}
"#;

// ============================================================
// POST VERTEX
// ============================================================
pub const POST_VERTEX_SHADER: &str = r#"
#version 330 core
out vec2 v_uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    v_uv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"#;

// ============================================================
// POST FRAGMENT
// texelFetch guarantees crisp nearest-neighbour pixels even if the
// scene texture was accidentally configured with linear filtering.
// Bayer quantization keeps the PS1/retro palette without blur passes.
// ============================================================
pub const POST_FRAGMENT_SHADER: &str = r#"
#version 330 core
precision highp float;
precision highp int;
in vec2 v_uv;
uniform sampler2D u_scene;
uniform vec2 u_resolution; // Internal scene size, not window size.
out vec4 frag_color;

int bayer2(int x, int y) {
    return 2 * x + 3 * y - 4 * x * y;
}

float bayer4(ivec2 p) {
    int x = p.x & 3;
    int y = p.y & 3;
    int low = bayer2(x & 1, y & 1);
    int high = bayer2((x >> 1) & 1, (y >> 1) & 1);
    return float(low * 4 + high);
}

void main() {
    ivec2 size = max(ivec2(u_resolution), ivec2(1));
    ivec2 pixel = clamp(ivec2(v_uv * vec2(size)), ivec2(0), size - 1);
    vec3 color = texelFetch(u_scene, pixel, 0).rgb;

    // Cool shadows, pale warm highlights: deliberately restrained.
    float luminance = dot(color, vec3(0.299, 0.587, 0.114));
    vec3 shadowGrade = vec3(0.91, 0.98, 1.08);
    vec3 highlightGrade = vec3(1.075, 1.015, 0.91);
    color *= mix(shadowGrade, highlightGrade, smoothstep(0.18, 0.82, luminance));

    // Slight saturation and contrast, with a gentle lens vignette.
    float grey = dot(color, vec3(0.299, 0.587, 0.114));
    color = mix(vec3(grey), color, 1.10);
    color = (color - 0.5) * 1.035 + 0.5;
    vec2 q = v_uv - 0.5;
    color *= 1.0 - 0.25 * dot(q, q);

    float threshold = (bayer4(pixel) + 0.5) / 16.0;
    color = floor(clamp(color, 0.0, 1.0) * 31.0 + threshold) / 31.0;
    frag_color = vec4(color, 1.0);
}
"#;

// ============================================================
// LOGGING
// ============================================================
fn shader_log(shader: u32) -> String {
    let mut length = 0;
    unsafe { gl::GetShaderiv(shader, gl::INFO_LOG_LENGTH, &mut length); }
    let mut log = vec![0_i8; length.max(1) as usize];
    unsafe {
        gl::GetShaderInfoLog(shader, length, ptr::null_mut(), log.as_mut_ptr());
        CStr::from_ptr(log.as_ptr()).to_string_lossy().into_owned()
    }
}

fn program_log(program: u32) -> String {
    let mut length = 0;
    unsafe { gl::GetProgramiv(program, gl::INFO_LOG_LENGTH, &mut length); }
    let mut log = vec![0_i8; length.max(1) as usize];
    unsafe {
        gl::GetProgramInfoLog(program, length, ptr::null_mut(), log.as_mut_ptr());
        CStr::from_ptr(log.as_ptr()).to_string_lossy().into_owned()
    }
}

// ============================================================
// COMPILE / LINK
// ============================================================
fn compile(kind: u32, source: &str, name: &str) -> Result<u32, String> {
    let source = CString::new(source).map_err(|e| e.to_string())?;
    let shader = unsafe { gl::CreateShader(kind) };
    if shader == 0 {
        return Err(format!("Could not allocate {name} shader"));
    }
    unsafe {
        gl::ShaderSource(shader, 1, &source.as_ptr(), ptr::null());
        gl::CompileShader(shader);
    }
    let mut status = 0;
    unsafe { gl::GetShaderiv(shader, gl::COMPILE_STATUS, &mut status); }
    if status != gl::TRUE as i32 {
        let log = shader_log(shader);
        unsafe { gl::DeleteShader(shader); }
        return Err(format!("{name} compilation failed:\n{log}"));
    }
    Ok(shader)
}

fn link(vs: &str, fs: &str, name: &str) -> Result<u32, String> {
    let vertex = compile(gl::VERTEX_SHADER, vs, &format!("{name} vertex"))?;
    let fragment = match compile(gl::FRAGMENT_SHADER, fs, &format!("{name} fragment")) {
        Ok(s) => s,
        Err(e) => {
            unsafe { gl::DeleteShader(vertex); }
            return Err(e);
        }
    };
    let program = unsafe { gl::CreateProgram() };
    if program == 0 {
        unsafe {
            gl::DeleteShader(vertex);
            gl::DeleteShader(fragment);
        }
        return Err(format!("Could not allocate {name} program"));
    }
    unsafe {
        gl::AttachShader(program, vertex);
        gl::AttachShader(program, fragment);
        gl::LinkProgram(program);
        gl::DeleteShader(vertex);
        gl::DeleteShader(fragment);
    }
    let mut status = 0;
    unsafe { gl::GetProgramiv(program, gl::LINK_STATUS, &mut status); }
    if status != gl::TRUE as i32 {
        let log = program_log(program);
        unsafe { gl::DeleteProgram(program); }
        return Err(format!("{name} linking failed:\n{log}"));
    }
    println!("[SHADER] {name} program linked.");
    Ok(program)
}

pub fn create_program() -> Result<u32, String> {
    let fs = format!("{TERRAIN_FS_HEAD}\n{GLSL_DISPLAY}\n{TERRAIN_FS_MAIN}");
    link(VERTEX_SHADER, &fs, "Terrain")
}

pub fn create_sky_program() -> Result<u32, String> {
    let fs = format!("{SKY_FS_HEAD}\n{GLSL_DISPLAY}\n{SKY_FS_MAIN}");
    link(SKY_VERTEX_SHADER, &fs, "Sky")
}

pub fn create_post_program() -> Result<u32, String> {
    link(POST_VERTEX_SHADER, POST_FRAGMENT_SHADER, "Post")
}
