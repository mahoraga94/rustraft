use std::f32::consts::{FRAC_PI_2, PI, TAU};

use crate::{
    math::{Mat4, Vec3},
    world::World,
};

// ------------------------------------------------------------
// MOVEMENT
// ------------------------------------------------------------
const WALK_SPEED: f32 = 6.5;
const SPRINT_SPEED: f32 = 14.0;
const CROUCH_SPEED: f32 = 3.0;

const GROUND_ACCEL: f32 = 34.0;
const AIR_ACCEL: f32 = 9.0;
const GROUND_FRICTION: f32 = 24.0;
const AIR_FRICTION: f32 = 1.2;

const GRAVITY: f32 = 26.0;
const FALL_GRAVITY_MULT: f32 = 1.22;
const JUMP_SPEED: f32 = 8.6;
const JUMP_CUT: f32 = 0.45;
const APEX_THRESHOLD: f32 = 1.6;
const APEX_GRAVITY_MULT: f32 = 0.72;
const TERMINAL_VELOCITY: f32 = 42.0;

const PLAYER_RADIUS: f32 = 0.29;
const STANDING_HEIGHT: f32 = 1.80;
const CROUCHED_HEIGHT: f32 = 1.20;
const HEIGHT_RATE: f32 = 18.0;

const MOUSE_SENSITIVITY: f32 = 0.0022;

const MAX_SUBSTEP: f32 = 0.10;
const MAX_SUBSTEPS: usize = 24;
const STEP_HEIGHT: f32 = 1.05;
const STEP_PROBE: f32 = 0.12;
const GROUND_PROBE: f32 = 0.05;
const EDGE_EPS: f32 = 0.02;

const COYOTE_TIME: f32 = 0.105;
const JUMP_BUFFER: f32 = 0.115;

const DOUBLE_TAP_WINDOW: f32 = 0.30;

const BOB_WALK_HZ: f32 = 2.0;
const BOB_SPRINT_HZ: f32 = 2.6;
const BOB_CROUCH_HZ: f32 = 1.4;
const BOB_WALK_AMP: f32 = 0.032;
const BOB_SPRINT_AMP: f32 = 0.068;
const BOB_CROUCH_AMP: f32 = 0.010;

const FOV_BASE: f32 = 72.0;
const FOV_SPRINT_BONUS: f32 = 6.5;
const FOV_RISE_RATE: f32 = 9.0;
const FOV_FALL_RATE: f32 = 5.5;

/// How far the player can break / build.
const REACH: f32 = 5.0;

#[derive(Clone, Copy, Default)]
pub struct PlayerInput {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub jump: bool,
    pub sprint: bool,
    pub crouch: bool,
}

pub struct Player {
    pub position: Vec3,
    velocity: Vec3,
    yaw: f32,
    pitch: f32,

    vertical_velocity: f32,
    grounded: bool,
    coyote_time: f32,
    jump_buffer: f32,

    crouched: bool,
    current_height: f32,

    bob_phase: f32,
    bob_amount: f32,
    strafe_amount: f32,
    current_fov: f32,

    first_mouse: bool,
    last_mouse_x: f64,
    last_mouse_y: f64,

    underwater: bool,

    toggle_sprint: bool,
    prev_forward: bool,
    last_forward_press: f32,
    time_alive: f32,
    prev_jump: bool,

    step_view_offset: f32,
}

impl Player {
    pub fn new(position: Vec3, world: &World) -> Self {
        let start = Self::resolve_spawn(world, position);
        Self {
            position: start,
            velocity: Vec3::default(),
            yaw: -FRAC_PI_2,
            pitch: -0.10,
            vertical_velocity: 0.0,
            grounded: false,
            coyote_time: 0.0,
            jump_buffer: 0.0,
            crouched: false,
            current_height: STANDING_HEIGHT,
            bob_phase: 0.0,
            bob_amount: 0.0,
            strafe_amount: 0.0,
            current_fov: FOV_BASE.to_radians(),
            first_mouse: true,
            last_mouse_x: 0.0,
            last_mouse_y: 0.0,
            underwater: false,
            toggle_sprint: false,
            prev_forward: false,
            last_forward_press: -10.0,
            time_alive: 0.0,
            prev_jump: false,
            step_view_offset: 0.0,
        }
    }

    fn resolve_spawn(world: &World, position: Vec3) -> Vec3 {
        // A loaded save may point into a cave carved by an older generator.
        // World chunks are streamed asynchronously, so collision probing here
        // cannot validate an unloaded chunk. Heightmap validation is immediate
        // and deterministic; buried saves restart at the selected surface peak.
        if world.position_is_below_surface(position) {
            eprintln!("[SPAWN] Saved position is underground; moving to the highest safe surface nearby.");
            world.spawn_position
        } else {
            position
        }
    }

    // --------------------------------------------------------
    // INTERACTION HELPERS
    // --------------------------------------------------------
    #[inline]
    pub fn reach(&self) -> f32 {
        REACH
    }

    /// Publish the body AABB so the world can reject placements
    /// that would trap the player.
    #[inline]
    pub fn publish_body(&self, world: &mut World) {
        world.set_player_box(self.position, PLAYER_RADIUS, self.current_height);
    }

    // --------------------------------------------------------
    // LOOK
    // --------------------------------------------------------
    pub fn mouse_motion(&mut self, x: f64, y: f64) {
        if self.first_mouse {
            self.last_mouse_x = x;
            self.last_mouse_y = y;
            self.first_mouse = false;
            return;
        }
        let dx = x - self.last_mouse_x;
        let dy = y - self.last_mouse_y;
        self.last_mouse_x = x;
        self.last_mouse_y = y;

        self.yaw += dx as f32 * MOUSE_SENSITIVITY;
        self.pitch -= dy as f32 * MOUSE_SENSITIVITY;
        self.yaw = (self.yaw + PI).rem_euclid(TAU) - PI;
        self.pitch = self.pitch.clamp(-1.52, 1.52);
    }

    pub fn reset_mouse(&mut self) {
        self.first_mouse = true;
    }

    #[inline]
    pub fn forward(&self) -> Vec3 {
        let cp = self.pitch.cos();
        Vec3::new(self.yaw.cos() * cp, self.pitch.sin(), self.yaw.sin() * cp)
            .normalized()
    }

    #[inline]
    pub fn eye_position(&self) -> Vec3 {
        let eye_height = self.current_height - 0.21;
        self.position
            + Vec3::new(0.0, eye_height + self.bob_amount + self.step_view_offset, 0.0)
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        let eye = self.eye_position();
        let forward = self.forward();

        let world_up = Vec3::new(0.0, 1.0, 0.0);
        let right = forward.cross(world_up).normalized();
        let up = right.cross(forward).normalized();

        let roll = self.strafe_amount * 0.055;
        let (s, c) = roll.sin_cos();
        let rolled_up = up * c + right * s;

        let view = Mat4::look_at(eye, eye + forward, rolled_up);
        let projection = Mat4::perspective(self.current_fov, aspect, 0.075, 520.0);
        projection.mul(view)
    }

    // --------------------------------------------------------
    // COLLISION PRIMITIVES
    // --------------------------------------------------------
    #[inline]
    fn collides(world: &World, position: Vec3, height: f32) -> bool {
        world.collides_player(position, PLAYER_RADIUS, height)
    }

    #[inline]
    fn supported(world: &World, p: Vec3) -> bool {
        let probe = Vec3::new(p.x, p.y - STEP_PROBE, p.z);
        world.collides_player(probe, PLAYER_RADIUS, STEP_PROBE + 0.01)
    }

    #[inline]
    fn fully_supported(world: &World, p: Vec3) -> bool {
        let r = (PLAYER_RADIUS - EDGE_EPS).max(0.05);
        let probe = Vec3::new(p.x, p.y - 0.06, p.z);
        world.collides_player(probe, r, 0.07)
    }

    #[inline]
    fn exp_blend(dt: f32, rate: f32) -> f32 {
        1.0 - (-dt * rate).exp()
    }

    fn sweep_horizontal(&mut self, world: &World, dx: f32, dz: f32, ledge_guard: bool) {
        let distance = dx.abs().max(dz.abs());
        if distance < 1.0e-6 {
            return;
        }
        let steps = ((distance / MAX_SUBSTEP).ceil() as usize).clamp(1, MAX_SUBSTEPS);
        let sx = dx / steps as f32;
        let sz = dz / steps as f32;
        let height = self.current_height;

        for _ in 0..steps {
            if sx.abs() > 1.0e-7 {
                let mut next = self.position;
                next.x += sx;
                if !Self::collides(world, next, height) {
                    if !ledge_guard || Self::fully_supported(world, next) {
                        self.position.x = next.x;
                    } else {
                        self.velocity.x = 0.0;
                    }
                } else if self.grounded && !self.crouched {
                    let mut raised = next;
                    raised.y += STEP_HEIGHT;
                    if !Self::collides(world, raised, height)
                        && Self::supported(world, raised)
                    {
                        self.step_view_offset -= raised.y - self.position.y;
                        self.position = raised;
                    } else {
                        self.velocity.x = 0.0;
                    }
                } else {
                    self.velocity.x = 0.0;
                }
            }

            if sz.abs() > 1.0e-7 {
                let mut next = self.position;
                next.z += sz;
                if !Self::collides(world, next, self.current_height) {
                    if !ledge_guard || Self::fully_supported(world, next) {
                        self.position.z = next.z;
                    } else {
                        self.velocity.z = 0.0;
                    }
                } else if self.grounded && !self.crouched {
                    let mut raised = next;
                    raised.y += STEP_HEIGHT;
                    if !Self::collides(world, raised, self.current_height)
                        && Self::supported(world, raised)
                    {
                        self.step_view_offset -= raised.y - self.position.y;
                        self.position = raised;
                    } else {
                        self.velocity.z = 0.0;
                    }
                } else {
                    self.velocity.z = 0.0;
                }
            }
        }
        self.step_view_offset = self.step_view_offset.clamp(-STEP_HEIGHT, 0.0);
    }

    fn sweep_vertical(&mut self, world: &World, dy: f32) {
        if dy.abs() < 1.0e-7 {
            return;
        }
        let height = self.current_height;
        let mut next = self.position;
        next.y += dy;

        if !Self::collides(world, next, height) {
            self.position.y = next.y;
            self.grounded = false;
            return;
        }

        let mut low = 0.0_f32;
        let mut high = 1.0_f32;
        for _ in 0..12 {
            let mid = (low + high) * 0.5;
            let mut test = self.position;
            test.y += dy * mid;
            if Self::collides(world, test, height) {
                high = mid;
            } else {
                low = mid;
            }
        }
        self.position.y += dy * low;
        if dy < 0.0 {
            self.grounded = true;
        }
        self.vertical_velocity = 0.0;
    }

    // --------------------------------------------------------
    // MAIN UPDATE
    // --------------------------------------------------------
    pub fn update(&mut self, world: &World, input: PlayerInput, delta_time: f32) {
        let dt = delta_time.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }
        self.time_alive += dt;

        // ---- sprint ----
        let forward_edge = input.forward && !self.prev_forward;
        self.prev_forward = input.forward;
        if forward_edge {
            if self.time_alive - self.last_forward_press < DOUBLE_TAP_WINDOW {
                self.toggle_sprint = true;
            }
            self.last_forward_press = self.time_alive;
        }
        if !input.forward || input.backward || input.crouch || self.underwater {
            self.toggle_sprint = false;
        }
        let sprinting = (self.toggle_sprint || input.sprint)
            && input.forward
            && !input.backward
            && !input.crouch
            && !self.underwater;

        // ---- crouch height ----
        let target_height = if input.crouch { CROUCHED_HEIGHT } else { STANDING_HEIGHT };
        if target_height <= self.current_height {
            let blend = Self::exp_blend(dt, HEIGHT_RATE);
            self.current_height += (target_height - self.current_height) * blend;
            self.crouched = input.crouch;
        } else if !Self::collides(world, self.position, target_height) {
            let blend = Self::exp_blend(dt, HEIGHT_RATE);
            self.current_height += (target_height - self.current_height) * blend;
            self.crouched = false;
        } else {
            self.crouched = true;
        }

        // ---- water ----
        let head_y = self.position.y + self.current_height - 0.10;
        let feet_in_water = world.is_water_at_world(
            self.position.x, self.position.y + 0.20, self.position.z,
        );
        self.underwater =
            world.is_water_at_world(self.position.x, head_y, self.position.z);

        // ---- wish direction ----
        let flat_forward = Vec3::new(self.yaw.cos(), 0.0, self.yaw.sin());
        let flat_right = Vec3::new(-flat_forward.z, 0.0, flat_forward.x);
        let mut wish = Vec3::default();
        if input.forward { wish = wish + flat_forward; }
        if input.backward { wish = wish - flat_forward; }
        if input.right { wish = wish + flat_right; }
        if input.left { wish = wish - flat_right; }
        let moving = wish.dot(wish) > 1.0e-4;
        if moving { wish = wish.normalized(); }

        // ---- speed ----
        let mut speed = if self.crouched {
            CROUCH_SPEED
        } else if sprinting {
            SPRINT_SPEED
        } else {
            WALK_SPEED
        };
        if self.underwater { speed *= 0.55; }
        else if feet_in_water { speed *= 0.85; }

        // ---- accel / friction ----
        if moving {
            let rate = if self.grounded { GROUND_ACCEL } else { AIR_ACCEL };
            let blend = Self::exp_blend(dt, rate);
            self.velocity.x += (wish.x * speed - self.velocity.x) * blend;
            self.velocity.z += (wish.z * speed - self.velocity.z) * blend;
        } else {
            let rate = if self.grounded { GROUND_FRICTION } else { AIR_FRICTION };
            let factor = (-rate * dt).exp();
            self.velocity.x *= factor;
            self.velocity.z *= factor;
        }
        if self.underwater {
            let f = (-1.7 * dt).exp();
            self.velocity.x *= f;
            self.velocity.z *= f;
        } else if feet_in_water {
            let f = (-0.9 * dt).exp();
            self.velocity.x *= f;
            self.velocity.z *= f;
        }
        if self.velocity.x.abs() < 0.002 { self.velocity.x = 0.0; }
        if self.velocity.z.abs() < 0.002 { self.velocity.z = 0.0; }

        // ---- horizontal ----
        let ledge_guard =
            self.crouched && self.grounded && !self.underwater && !feet_in_water;
        self.sweep_horizontal(world, self.velocity.x * dt, self.velocity.z * dt, ledge_guard);

        if self.step_view_offset < 0.0 {
            self.step_view_offset *= (-16.0 * dt).exp();
            if self.step_view_offset > -0.002 {
                self.step_view_offset = 0.0;
            }
        }

        // ---- jump ----
        if self.grounded { self.coyote_time = COYOTE_TIME; }
        else { self.coyote_time = (self.coyote_time - dt).max(0.0); }
        if input.jump { self.jump_buffer = JUMP_BUFFER; }
        else { self.jump_buffer = (self.jump_buffer - dt).max(0.0); }

        if self.jump_buffer > 0.0 && self.coyote_time > 0.0 && !self.underwater {
            self.vertical_velocity = JUMP_SPEED;
            self.grounded = false;
            self.coyote_time = 0.0;
            self.jump_buffer = 0.0;
            self.step_view_offset = 0.0;
        }
        if !input.jump && self.prev_jump && self.vertical_velocity > 0.0 {
            self.vertical_velocity *= JUMP_CUT;
        }
        self.prev_jump = input.jump;

        // ---- gravity ----
        if self.underwater {
            self.vertical_velocity -= GRAVITY * 0.10 * dt;
            if input.jump { self.vertical_velocity += 20.0 * dt; }
            if input.crouch { self.vertical_velocity -= 13.0 * dt; }
            self.vertical_velocity *= (-1.6 * dt).exp();
        } else if feet_in_water {
            self.vertical_velocity -= GRAVITY * 0.55 * dt;
            self.vertical_velocity *= (-1.2 * dt).exp();
            if input.jump { self.vertical_velocity += 16.0 * dt; }
        } else {
            let mut g = if self.vertical_velocity > 0.0 {
                GRAVITY
            } else {
                GRAVITY * FALL_GRAVITY_MULT
            };
            if self.vertical_velocity.abs() < APEX_THRESHOLD && !self.grounded {
                g *= APEX_GRAVITY_MULT;
            }
            self.vertical_velocity -= g * dt;
        }
        self.vertical_velocity = self.vertical_velocity.clamp(-TERMINAL_VELOCITY, 16.0);

        // ---- vertical ----
        let dy = self.vertical_velocity * dt;
        let vsteps = ((dy.abs() / MAX_SUBSTEP).ceil() as usize).clamp(1, MAX_SUBSTEPS);
        let sv = dy / vsteps as f32;
        for _ in 0..vsteps {
            let before = self.vertical_velocity;
            self.sweep_vertical(world, sv);
            if self.vertical_velocity == 0.0 && before != 0.0 {
                break;
            }
        }
        if !self.grounded && self.vertical_velocity <= 0.0 {
            let probe = Vec3::new(
                self.position.x, self.position.y - GROUND_PROBE, self.position.z,
            );
            if Self::collides(world, probe, self.current_height) {
                self.grounded = true;
                if self.vertical_velocity < 0.0 {
                    self.vertical_velocity = 0.0;
                }
            }
        }

        // ---- view bob ----
        let horizontal_speed =
            (self.velocity.x * self.velocity.x + self.velocity.z * self.velocity.z).sqrt();
        let bobbing = self.grounded && horizontal_speed > 0.1;
        if bobbing {
            let hz = if self.crouched { BOB_CROUCH_HZ }
                else if sprinting { BOB_SPRINT_HZ }
                else { BOB_WALK_HZ };
            self.bob_phase = (self.bob_phase + dt * hz * TAU) % TAU;
        }
        let amplitude = if bobbing {
            if self.crouched { BOB_CROUCH_AMP }
            else if sprinting { BOB_SPRINT_AMP }
            else { BOB_WALK_AMP }
        } else { 0.0 };
        let target_bob = self.bob_phase.sin() * amplitude;
        let bob_blend = Self::exp_blend(dt, 12.0);
        self.bob_amount += (target_bob - self.bob_amount) * bob_blend;

        // ---- roll ----
        let strafe_target = (input.right as i32 as f32) - (input.left as i32 as f32);
        let strafe_blend = Self::exp_blend(dt, 10.0);
        self.strafe_amount += (strafe_target - self.strafe_amount) * strafe_blend;

        // ---- fov ----
        let speed_fraction = (horizontal_speed / SPRINT_SPEED).clamp(0.0, 1.0);
        let target_fov = if self.underwater {
            67.0_f32.to_radians()
        } else {
            let bonus = if sprinting { FOV_SPRINT_BONUS } else { 0.0 };
            (FOV_BASE + speed_fraction * 5.0 + bonus).to_radians()
        };
        let fov_rate = if target_fov > self.current_fov { FOV_RISE_RATE } else { FOV_FALL_RATE };
        let fov_blend = Self::exp_blend(dt, fov_rate);
        self.current_fov += (target_fov - self.current_fov) * fov_blend;
    }
}
