struct CameraUniforms {
    screen_size: vec2f,
    camera_pos: vec3f,
    zoom: f32,
}

struct TimeUniforms {
    t: f32
}

@group(0) @binding(0)
var<uniform> camera: CameraUniforms;

@group(0) @binding(1)
var<uniform> time: TimeUniforms;

struct VertexOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) vert_position: vec3f,
};

const X_AXIS = vec3f(1., 0., 0.);
const Y_AXIS = vec3f(0., 1., 0.);
const Z_AXIS = vec3f(0., 0., 1.);

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const HALF_PI: f32 = 1.57079632679;

const VERTEX_POSITIONS = array<vec2f, 6>(
    vec2f(-1.0, -1.0), // bottom-left
    vec2f( 1.0, -1.0), // bottom-right
    vec2f(-1.0,  1.0), // top-left
    vec2f(-1.0,  1.0), // top-left
    vec2f( 1.0, -1.0), // bottom-right
    vec2f( 1.0,  1.0), // top-right
);

const COLOUR = vec3f(.4, 1., .4);

@vertex
fn vs_main(
    @builtin(vertex_index) in_vertex_index: u32,
) -> VertexOutput {
    var out: VertexOutput;

    let pos = VERTEX_POSITIONS[in_vertex_index];

    out.clip_position = vec4f(pos, 0.0, 1.0);
    out.vert_position = out.clip_position.xyz;

    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let uv = (in.clip_position.xy * 2. - camera.screen_size) / camera.screen_size.y;

    let ro = vec3f(0., 0., -3.); // ray origin
    let rd = normalize(vec3f(uv, 1.)); // ray direction

    var t = 0.; // the travelled/marched distance

    for (var i = 0u; i < 200; i++) {
        let p = ro + rd * t; // position along the ray

        let d = scene_sdf(p); // current distance to the object

        t += d; // march the ray

        if d < .0001 || t > 100. {
            break;
        }
    }

    let colour = COLOUR * (1. - t * .2);
    return vec4f(colour, 1);
}

// ----- SDFs -----

fn scene_sdf(p: vec3f) -> f32 {
    var menger_pos = rotate_axis(p, X_AXIS, time.t);
    menger_pos = rotate_axis(menger_pos, Y_AXIS, time.t * .3);
    menger_pos = twist_y(menger_pos, sin(time.t) * .5);

    // Start the scene off with a menger sponge
    var scene = menger_sdf(abs(menger_pos));

    // Add several spheres floating around, combined with smooth union
    for (var i = 0u; i < 20; i++) {
        let sphere_pos = vec3f(
            cos(f32(i) * 5. + time.t * .2),
            sin(f32(i % 3) + time.t * .2),
            sin(f32(20 - i) + time.t * .2),
        ) * 2.;
        let sphere = sphere_sdf(p - sphere_pos, .2);
        scene = op_smooth_union(scene, sphere, 1.);
    }

    return scene;
}

fn sphere_sdf(p: vec3f, r: f32) -> f32 {
    return length(p) - r;
}

fn box_sdf(p: vec3f, b: vec3f) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3f(0.))) + min(max(q.x, max(q.y, q.z)), 0.);
}

fn capsule_sdf(p: vec3f, h: f32, r: f32) -> f32 {
    // The capsule is vertical
    var q = p;
    q.y -= clamp(p.y, 0.0, h);
    return length(q) - r;
}

fn menger_sdf(p: vec3f) -> f32 {
    var d = box_sdf(p, vec3f(1.0));
    var res = vec4f(d, 1.0, 0.0, 0.0);

    var s = 1.0;
    for(var m = 0; m < 3; m++) {
        let a = ((p * s) % 2.0) - 1.0;
        s *= 3.0;
        let r = abs(1.0 - 3.0 * abs(a));

        let da = max(r.x, r.y);
        let db = max(r.y, r.z);
        let dc = max(r.z, r.x);
        let c = (min(da , min(db , dc)) - 1.0) / s;

        if(c > d) {
            d = c;
            res = vec4f(d, 0.2 * da * db * dc, (1.0 + f32(m)) / 4.0, 0.0);
        }
    }

    return d;
}

// ----- Smooth min/max -----

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a-b), 0.) / k;
    return min(a, b) - h * h * h * k * (1. / 6.);
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.) / k;
    return max(a, b) + h * h * h * k * (1. / 6.);
}

// ----- Boolean operations -----

fn op_union(d1: f32, d2: f32) -> f32 {
    return min(d1, d2);
}

fn op_subtraction(d1: f32, d2: f32) -> f32 {
    return max(d1, -d2);
}

fn op_intersection(d1: f32, d2: f32) -> f32 {
    return max(d1, d2);
}

// ----- Smooth boolean operations -----

fn op_smooth_union(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(.5 + .5 * (d2 - d1) / k, 0., 1.);
    return mix(d2, d1, h) - k * h * (1. - h);
}

fn op_smooth_subtraction(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(.5 - .5 * (d2 + d1) / k, 0., 1.);
    return mix(d2, -d1, h) + k * h * (1. - h);
}

fn op_smooth_intersection(d1: f32, d2: f32, k: f32) -> f32 {
    let h = clamp(.5 - .5 * (d2 - d1) / k, 0., 1.);
    return mix(d2, d1, h) + k * h * (1. - h);
}

// ----- Transforms -----

fn rotate_axis(p: vec3f, axis: vec3f, angle: f32) -> vec3f {
    let c = cos(angle);
    let s = sin(angle);
    let k = normalize(axis);
    return p * c + cross(k, p) * s + k * dot(k, p) * (1.0 - c);
}

fn twist_y(p: vec3f, amount: f32) -> vec3f {
    let angle = p.y * amount;
    let c = cos(angle);
    let s = sin(angle);

    return vec3f(
        c * p.x - s * p.z,
        p.y,
        s * p.x + c * p.z,
    );
}
