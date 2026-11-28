
use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline(always)]
    pub fn dot(self, r: Self) -> f32 {
        self.x * r.x + self.y * r.y + self.z * r.z
    }

    #[inline(always)]
    pub fn cross(self, r: Self) -> Self {
        Self::new(
            self.y * r.z - self.z * r.y,
            self.z * r.x - self.x * r.z,
            self.x * r.y - self.y * r.x,
        )
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let length_squared = self.dot(self);

        if length_squared > 1.0e-12 {
            self * length_squared.sqrt().recip()
        } else {
            Self::default()
        }
    }
}

impl Add for Vec3 {
    type Output = Self;

    #[inline(always)]
    fn add(self, r: Self) -> Self {
        Self::new(
            self.x + r.x,
            self.y + r.y,
            self.z + r.z,
        )
    }
}

impl Sub for Vec3 {
    type Output = Self;

    #[inline(always)]
    fn sub(self, r: Self) -> Self {
        Self::new(
            self.x - r.x,
            self.y - r.y,
            self.z - r.z,
        )
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;

    #[inline(always)]
    fn mul(self, s: f32) -> Self {
        Self::new(
            self.x * s,
            self.y * s,
            self.z * s,
        )
    }
}

// ------------------------------------------------------------
// OPENGL MATRIX
// Column-major representation.
// ------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct Mat4(pub [f32; 16]);

impl Mat4 {
    pub const fn identity() -> Self {
        Self([
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    pub fn mul(self, r: Self) -> Self {
        let mut result = [0.0; 16];

        for col in 0..4 {
            for row in 0..4 {
                let mut sum = 0.0;

                for k in 0..4 {
                    sum +=
                        self.0[k * 4 + row]
                        * r.0[col * 4 + k];
                }

                result[col * 4 + row] = sum;
            }
        }

        Self(result)
    }

    #[inline(always)]
    pub fn translation(v: Vec3) -> Self {
        let mut m = Self::identity();

        m.0[12] = v.x;
        m.0[13] = v.y;
        m.0[14] = v.z;

        m
    }

    #[inline(always)]
    pub fn scale_uniform(s: f32) -> Self {
        Self([
            s, 0.0, 0.0, 0.0,
            0.0, s, 0.0, 0.0,
            0.0, 0.0, s, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    pub fn rotation_x(a: f32) -> Self {
        let (s, c) = a.sin_cos();

        Self([
            1.0, 0.0, 0.0, 0.0,
            0.0, c, s, 0.0,
            0.0, -s, c, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    #[inline]
    pub fn rotation_y(a: f32) -> Self {
        let (s, c) = a.sin_cos();

        Self([
            c, 0.0, -s, 0.0,
            0.0, 1.0, 0.0, 0.0,
            s, 0.0, c, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    pub fn perspective(
        fov: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Self {
        let f = 1.0 / (fov * 0.5).tan();

        Self([
            f / aspect, 0.0, 0.0, 0.0,
            0.0, f, 0.0, 0.0,
            0.0, 0.0,
            (far + near) / (near - far), -1.0,
            0.0, 0.0,
            (2.0 * far * near) / (near - far), 0.0,
        ])
    }

    pub fn look_at(
        eye: Vec3,
        target: Vec3,
        up: Vec3,
    ) -> Self {
        let forward = (target - eye).normalized();
        let right = forward.cross(up).normalized();
        let actual_up = right.cross(forward);

        Self([
            right.x, actual_up.x, -forward.x, 0.0,
            right.y, actual_up.y, -forward.y, 0.0,
            right.z, actual_up.z, -forward.z, 0.0,
            -right.dot(eye),
            -actual_up.dot(eye),
            forward.dot(eye),
            1.0,
        ])
    }
}

// ------------------------------------------------------------
// AXIS-ALIGNED BOUNDING BOX
// ------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct Aabb {
    pub center: Vec3,
    pub half: Vec3,
}

impl Aabb {
    #[inline(always)]
    pub const fn new(center: Vec3, half: Vec3) -> Self {
        Self { center, half }
    }
}

// ------------------------------------------------------------
// VIEW FRUSTUM
// ------------------------------------------------------------

#[derive(Clone, Copy)]
struct Plane {
    normal: Vec3,
    distance: f32,
}

#[derive(Clone, Copy)]
pub struct Frustum {
    planes: [Plane; 6],
}

impl Frustum {
    pub fn from_view_projection(m: Mat4) -> Self {
        let m = m.0;

        // Extract matrix rows from column-major data.
        let r0 = [m[0], m[4], m[8], m[12]];
        let r1 = [m[1], m[5], m[9], m[13]];
        let r2 = [m[2], m[6], m[10], m[14]];
        let r3 = [m[3], m[7], m[11], m[15]];

        #[inline]
        fn make_plane(
            a: [f32; 4],
            b: [f32; 4],
            sign: f32,
        ) -> Plane {
            let x = a[0] + b[0] * sign;
            let y = a[1] + b[1] * sign;
            let z = a[2] + b[2] * sign;
            let d = a[3] + b[3] * sign;

            let inv = (x * x + y * y + z * z)
                .max(1.0e-12)
                .sqrt()
                .recip();

            Plane {
                normal: Vec3::new(
                    x * inv,
                    y * inv,
                    z * inv,
                ),
                distance: d * inv,
            }
        }

        Self {
            planes: [
                make_plane(r3, r0, 1.0),
                make_plane(r3, r0, -1.0),
                make_plane(r3, r1, 1.0),
                make_plane(r3, r1, -1.0),
                make_plane(r3, r2, 1.0),
                make_plane(r3, r2, -1.0),
            ],
        }
    }

    // Shared by chunks, cubes, trees, monsters and other objects.
    #[inline]
    pub fn intersects_aabb(&self, bounds: Aabb) -> bool {
        for plane in &self.planes {
            let n = plane.normal;

            let radius =
                n.x.abs() * bounds.half.x +
                n.y.abs() * bounds.half.y +
                n.z.abs() * bounds.half.z;

            let distance =
                n.dot(bounds.center) + plane.distance;

            if distance + radius < 0.0 {
                return false;
            }
        }

        true
    }
}
