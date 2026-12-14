//! Rasterize a [`scan_kit_core::PlotScene`].
//!
//! Mark positions stay in data space. Planar marks use `z = 0`; an orbit scatter
//! carries its third coordinate there. The vertex shader multiplies by
//! `clip_from_data`. Pan, zoom, and orbit rewrite that matrix. Stroke width stays in pixels.
//!
//! Each panel paints the grid, solid quads and heatmaps, lines, points, the
//! 1px bound, then labels. A dose color axis is drawn with the labels, in
//! screen pixels outside the plot scissor: `heat` above 2.5 samples the ramp
//! and `heat` below −1.5 is a tick or the bar frame. [`Plot::record`] (GPU),
//! [`Plot::paint_cpu`] (no adapter), and [`Plot::pick`] (hover, reverse order)
//! must keep that order.
//! The plot rectangle is whole pixels. Axis-aligned strokes sit on pixel
//! centers, in the vertex shader and in [`stroke_cpu`], so a 1px line is one
//! pixel. The bound is that stroke on the rectangle's outer pixels.
//! A panel with `equal` letterboxes that rectangle to the camera's data
//! aspect, so one data unit has the same pixel length on both axes. Orbit
//! scatters and the dose turntable share orientation state math, drag deltas,
//! and Blender-style keys; their projections remain camera-specific.
//! A dose slice fills its cell. The window grows on the longer side so a
//! millimetre has the same pixel length on both axes, including after a
//! quarter turn. That window is the ramp's zero. The volume stays on its
//! own bounds, and the crosshair runs out to the window. A slice reads the
//! deposited lattice, so nearest blocks are those voxels. The atlas may be
//! coarser so the tiled slices fit 2048; it keeps the ramp and any CT. Slice axes sit on
//! that border. The 3D cell keeps its axes in the volume and draws the same
//! 1px border. A gantry near 90° opens looking across the beam, so depth runs
//! across the picture and Y is up. Tick marks and their numbers hang off the
//! three edges that meet at the entrance corner, on the side facing the camera,
//! and the text turns to follow the edge. The titles are X (mm), Y (mm), and
//! Depth (mm).
//! The field box is an amber rectangle on each slice and an amber wireframe
//! through the volume. The bounds switch hides that box without a new cube. The 3D wire is the same 1px stroke as every other line:
//! the edge is projected onto the picture and covered with that filter, so a
//! diagonal still lights its nearest pixel. Dose line plots draw every loaded
//! session in that session's color. A second chamber uses that color at reduced
//! alpha. The plan is the same stroke, dashed in the fragment shader, so it
//! stays on the measured samples. A dot pattern uses the same path.
//! A dose workspace cell is one panel filling its canvas. The shell owns the
//! six-cell grid and the toolbar, so that panel draws no title and ignores the
//! grid gaps.
//! Color gain, window, opacity, ray mode, and the sample filter are uniforms.
//! A color-scale change rewrites the 256 ramp pixels on the last atlas row.
//! Neither rebuilds the volume.
//!
//! A mark kind's byte layout lives in its `*_STRIDE`, `*_ATTRS`, `encode_*`,
//! `decode_*`, and the matching WGSL `vs_*` inputs. Change them together.
//! The scene's lines and points are the filtered samples. A stroke may be
//! simplified here for the current camera when several samples share a pixel,
//! and that pass keeps the extrema in the pixel. A camera that gives a sample
//! its own pixel draws it. Do not thin the series before it reaches this crate.
//! Points that share a cell of a 4096 grid over the panel range keep the first
//! sample; orbit scatters bin the third axis too. That is the mark that is
//! uploaded, so a later zoom does not restore
//! samples that shared the cell. A point series that carries a sample time keeps
//! every sample, sorted by that time. A time trace is monotonic in x and keeps
//! every sample too. Playback draws each of those as one buffer range inside
//! the playhead window, not a new upload. A density or contour cloud keeps the
//! same timed samples in that buffer and does not draw them as dots. Playback
//! counts only the visible window into the heatmap texture or the contour mesh.
//! Guides and panels that are not time traces stay whole draws.
//! Heatmap value row 0 is the low data y. The texture is stored top-first, so
//! that row is the last row of pixels. Those pixels are the catalog color for
//! the series ramp, baked before upload.
//! Draws stay within WebGL2: no base instance (bind a buffer slice instead) and
//! one color target.

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::sync::Arc;

use scan_kit_core::{
    contour_in_frame, count_grid, format_tick, project, robust_limits, ticks, time_window, Camera,
    CloudStyle, Panel, PlotRect, PlotScene, Series,
};

use serde::{Deserialize, Serialize};

use crate::text::{self, atlas};
use crate::GpuError;

const PLOT_SHADER: &str = r#"
struct Uniforms {
    clip_from_data: mat4x4<f32>,
    resolution: vec2<f32>,
    pad: vec2<f32>,
    // plane, slice or azimuth, turns or elevation, integral
    dose0: vec4<f32>,
    // nx, ny, nz, peak
    dose1: vec4<f32>,
    // lo, hi, gain, opacity
    dose2: vec4<f32>,
    // mode, filter, voxel, integral peak
    dose3: vec4<f32>,
    // volume origin xyz, orbit zoom
    dose4: vec4<f32>,
    // film aspect, line scale, typical, march voxel
    dose5: vec4<f32>,
    // march shape, or integral cols, rows, row. Volume w picks each axis's outward side.
    dose6: vec4<f32>,
    // look-at offset xyz, field of view (0 is orthographic)
    dose7: vec4<f32>,
    // field min xyz, 1 when the field box is drawn
    dose8: vec4<f32>,
    // field max xyz, 1 when the phantom box is drawn
    dose9: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u: Uniforms;

fn grid_spacing() -> vec3<f32> {
    let sx = max(u.dose5.w, 0.000001);
    // pad holds Y and Z. A zero pad is the older cubic grid.
    let sy = select(sx, u.pad.x, u.pad.x > 0.0);
    let sz = select(sx, u.pad.y, u.pad.y > 0.0);
    return vec3<f32>(sx, sy, sz);
}

fn march_step() -> f32 {
    let s = grid_spacing();
    return min(s.x, min(s.y, s.z));
}
@group(1) @binding(0) var mark_tex: texture_2d<f32>;
@group(1) @binding(1) var mark_samp: sampler;
@group(2) @binding(0) var dose_vol: texture_3d<f32>;
@group(2) @binding(1) var dose_brick: texture_3d<f32>;
@group(2) @binding(2) var dose_samp: sampler;
@group(2) @binding(3) var dose_int: texture_2d<f32>;

fn to_px(data: vec3<f32>) -> vec2<f32> {
    let clip = u.clip_from_data * vec4<f32>(data, 1.0);
    let ndc = clip.xy / max(clip.w, 0.000001);
    return vec2<f32>(
        (ndc.x * 0.5 + 0.5) * u.resolution.x,
        (1.0 - (ndc.y * 0.5 + 0.5)) * u.resolution.y,
    );
}

fn px_to_clip(px: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(
        (px.x / u.resolution.x) * 2.0 - 1.0,
        1.0 - (px.y / u.resolution.y) * 2.0,
        0.0,
        1.0,
    );
}

fn shade(rgb: vec3<f32>, alpha: f32, coverage: f32) -> vec4<f32> {
    let a = alpha * coverage;
    // a < 0.004 is false for NaN — write the gate NaN-safe so a crafted
    // mark can't push NaN premultiplied into the target.
    if (!(a >= 0.004)) {
        discard;
    }
    return vec4<f32>(rgb * a, a);
}

fn orient(a: vec2<f32>, b: vec2<f32>, p: vec2<f32>) -> f32 {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

fn is_top_left(a: vec2<f32>, b: vec2<f32>) -> bool {
    let d = b - a;
    return d.y > 0.0 || (d.y == 0.0 && d.x < 0.0);
}

fn same_side(w: f32, area: f32, a: vec2<f32>, b: vec2<f32>) -> bool {
    if (w * area > 0.0) {
        return true;
    }
    if (w != 0.0) {
        return false;
    }
    if (area > 0.0) {
        return is_top_left(a, b);
    }
    return is_top_left(b, a);
}

// Screen y grows down. A shared edge is included on one triangle only.
fn owns_pixel(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> bool {
    let area = orient(a, b, c);
    if (area == 0.0) {
        return false;
    }
    return same_side(orient(a, b, p), area, a, b)
        && same_side(orient(b, c, p), area, b, c)
        && same_side(orient(c, a, p), area, c, a);
}

fn corner(index: u32) -> vec2<f32> {
    switch index {
        case 0u: { return vec2<f32>(-1.0, -1.0); }
        case 1u: { return vec2<f32>(1.0, -1.0); }
        case 2u: { return vec2<f32>(1.0, 1.0); }
        case 3u: { return vec2<f32>(-1.0, -1.0); }
        case 4u: { return vec2<f32>(1.0, 1.0); }
        default: { return vec2<f32>(-1.0, 1.0); }
    }
}

struct LineOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(flat) a: vec2<f32>,
    @location(2) @interpolate(flat) b: vec2<f32>,
    @location(3) @interpolate(flat) radius: f32,
    // x is the pattern (0 solid, 1 dash, 2 dot). y is the pixel distance
    // along the polyline at this segment's start.
    @location(4) @interpolate(flat) dash: vec2<f32>,
}

@vertex
fn vs_line(
    @builtin(vertex_index) vi: u32,
    @location(0) a: vec4<f32>,
    @location(1) b: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) thickness: f32,
) -> LineOut {
    var pa = to_px(a.xyz);
    var pb = to_px(b.xyz);
    // A vertical or horizontal stroke centered on a pixel boundary covers two
    // pixels. Park it on one pixel center. Diagonals keep their antialiasing.
    // `snap_hairline` is this same test.
    let dx = abs(pa.x - pb.x);
    let dy = abs(pa.y - pb.y);
    if (dx < 0.05 && dy >= dx) {
        let x = floor((pa.x + pb.x) * 0.5) + 0.5;
        pa.x = x;
        pb.x = x;
    } else if (dy < 0.05) {
        let y = floor((pa.y + pb.y) * 0.5) + 0.5;
        pa.y = y;
        pb.y = y;
    }
    let delta = pb - pa;
    let len = max(length(delta), 0.001);
    let dir = delta / len;
    let normal = vec2<f32>(-dir.y, dir.x);
    let radius = max(thickness, 1.0) * 0.5;
    let pad = radius + 1.5;
    let xy = corner(vi);
    let px = (pa + pb) * 0.5 + dir * xy.x * (len * 0.5 + pad) + normal * xy.y * pad;
    var out: LineOut;
    out.clip = px_to_clip(px);
    out.color = color;
    out.a = pa;
    out.b = pb;
    out.radius = radius;
    out.dash = vec2<f32>(a.w, b.w);
    return out;
}

// Dash and dot are measured along the stroke in picture pixels. `along` is the
// distance from the start of the polyline. The on/off edges are filtered so a
// dash ends in the pixel instead of on a sample.
fn stroke_coverage(dist: f32, radius: f32, along: f32, pattern: f32) -> f32 {
    let body = clamp(radius + 0.5 - dist, 0.0, 1.0);
    if (pattern < 0.5) {
        return body;
    }
    if (pattern > 1.5) {
        let period = 5.0;
        let u = along - period * floor(along / period);
        let along_d = min(u, period - u);
        let dot = max(radius, 1.25);
        return clamp(dot + 0.5 - length(vec2<f32>(along_d, dist)), 0.0, 1.0);
    }
    let on = 8.0;
    let period = 12.0;
    let u = along - period * floor(along / period);
    let edge = 0.65;
    let gate = smoothstep(0.0, edge, u) * (1.0 - smoothstep(on - edge, on, u));
    return body * gate;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    let p = in.clip.xy;
    let ab = in.b - in.a;
    let len2 = max(dot(ab, ab), 0.0001);
    let len = sqrt(len2);
    let t = clamp(dot(p - in.a, ab) / len2, 0.0, 1.0);
    let dist = length(p - (in.a + ab * t));
    let coverage = stroke_coverage(dist, in.radius, in.dash.y + t * len, in.dash.x);
    return shade(in.color.rgb, in.color.a, coverage);
}

struct PointOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(flat) center: vec2<f32>,
    @location(2) @interpolate(flat) radius: f32,
}

@vertex
fn vs_point(
    @builtin(vertex_index) vi: u32,
    @location(0) center: vec4<f32>,
    @location(1) color: vec4<f32>,
) -> PointOut {
    let c = to_px(center.xyz);
    let radius = max(center.w, 1.0);
    let px = c + corner(vi) * (radius + 1.5);
    var out: PointOut;
    out.clip = px_to_clip(px);
    out.color = color;
    out.center = c;
    out.radius = radius;
    return out;
}

@fragment
fn fs_point(in: PointOut) -> @location(0) vec4<f32> {
    let dist = length(in.clip.xy - in.center);
    let coverage = clamp(in.radius + 0.5 - dist, 0.0, 1.0);
    return shade(in.color.rgb, in.color.a, coverage);
}

fn quad_uv(index: u32) -> vec2<f32> {
    switch index {
        case 0u, 3u: { return vec2<f32>(0.0, 0.0); }
        case 1u: { return vec2<f32>(1.0, 0.0); }
        case 2u, 4u: { return vec2<f32>(1.0, 1.0); }
        default: { return vec2<f32>(0.0, 1.0); }
    }
}

struct QuadOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) bounds0: vec2<f32>,
    @location(3) @interpolate(flat) bounds1: vec2<f32>,
    @location(4) @interpolate(flat) heat: f32,
}

@vertex
fn vs_quad(
    @builtin(vertex_index) vi: u32,
    @location(0) a: vec4<f32>,
    @location(1) b: vec4<f32>,
    @location(2) color: vec4<f32>,
) -> QuadOut {
    // a.w > 0.5 is a triangle (a.xy, b.xy, b.zw). Vertices grow a pixel so the
    // rasterizer emits every sample the original triangle owns. The fragment
    // shader keeps that original triangle, top-left edges included, so a shared
    // edge composites once. Vertices 3–5 collapse and add no second copy.
    if (a.w > 0.5) {
        let c0 = to_px(vec3<f32>(a.xy, 0.0));
        let c1 = to_px(vec3<f32>(b.xy, 0.0));
        let c2 = to_px(vec3<f32>(b.zw, 0.0));
        var p = c0;
        if (vi == 1u) { p = c1; }
        else if (vi == 2u) { p = c2; }
        if (vi < 3u) {
            let mid = (c0 + c1 + c2) * (1.0 / 3.0);
            let delta = p - mid;
            let len = max(length(delta), 0.001);
            p = p + delta / len * 1.0;
        }
        var out: QuadOut;
        out.clip = px_to_clip(p);
        out.color = color;
        out.uv = c2;
        out.bounds0 = c0;
        out.bounds1 = c1;
        out.heat = -1.0;
        return out;
    }
    // Screen pixels, y down. a.xy and b.xy are the rectangle corners.
    // heat > 2.5 is the color ramp. heat < -1.5 is a tick or the bar frame.
    if (a.z > 2.5 || a.z < -1.5) {
        let uv = quad_uv(vi);
        let bounds0 = min(a.xy, b.xy);
        let bounds1 = max(a.xy, b.xy);
        var px = vec2<f32>(mix(a.x, b.x, uv.x), mix(a.y, b.y, uv.y));
        let mid = (bounds0 + bounds1) * 0.5;
        px = px + sign(px - mid) * 1.0;
        var out: QuadOut;
        out.clip = px_to_clip(px);
        out.color = color;
        out.uv = uv;
        out.bounds0 = bounds0;
        out.bounds1 = bounds1;
        out.heat = a.z;
        return out;
    }
    let lo = min(a.xy, b.xy);
    let hi = max(a.xy, b.xy);
    let uv = quad_uv(vi);
    let data = vec2<f32>(mix(lo.x, hi.x, uv.x), mix(hi.y, lo.y, uv.y));
    let p0 = to_px(vec3<f32>(lo, 0.0));
    let p1 = to_px(vec3<f32>(hi, 0.0));
    let bounds0 = min(p0, p1);
    let bounds1 = max(p0, p1);
    var px = to_px(vec3<f32>(data, 0.0));
    let mid = (bounds0 + bounds1) * 0.5;
    px = px + sign(px - mid) * 1.0;
    var out: QuadOut;
    out.clip = px_to_clip(px);
    out.color = color;
    out.uv = uv;
    out.bounds0 = bounds0;
    out.bounds1 = bounds1;
    out.heat = a.z;
    return out;
}

@fragment
fn fs_quad(in: QuadOut) -> @location(0) vec4<f32> {
    let p = in.clip.xy;
    let outside = max(max(in.bounds0.x - p.x, p.x - in.bounds1.x), max(in.bounds0.y - p.y, p.y - in.bounds1.y));
    let coverage = clamp(0.5 - outside, 0.0, 1.0);
    // Screen-space color axis. The ramp reads the last row of the dose atlas.
    if (in.heat > 2.5) {
        let span = max(in.bounds1.y - in.bounds0.y, 1.0);
        let t = clamp(1.0 - (in.clip.y - in.bounds0.y) / span, 0.0, 1.0);
        let bar = ramp_color(t);
        return shade(bar.rgb, bar.a, coverage);
    }
    if (in.heat < -1.5) {
        return shade(in.color.rgb, in.color.a, coverage);
    }
    if (in.heat < -0.5) {
        let coverage = select(0.0, 1.0, owns_pixel(in.clip.xy, in.bounds0, in.bounds1, in.uv));
        return shade(in.color.rgb, in.color.a, coverage);
    }
    // textureLoad and textureSampleLevel have no derivatives, so a dose atlas
    // lookup can sit in this branch. heat > 1.5 samples the uploaded volume.
    // heat > 0.5 is a baked ramp. Otherwise the quad is a solid color.
    if (in.heat > 1.5) {
        let plot_h = max(abs(in.bounds1.y - in.bounds0.y), 1.0);
        return dose_fragment(in.uv, coverage, plot_h);
    }
    if (in.heat > 0.5) {
        let texel = textureSampleLevel(mark_tex, mark_samp, in.uv, 0.0);
        return shade(texel.rgb, texel.a, coverage);
    }
    return shade(in.color.rgb, in.color.a, coverage);
}

struct TextOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
}

@vertex
fn vs_text(
    @builtin(vertex_index) vi: u32,
    @location(0) anchor: vec4<f32>,
    @location(1) offset_size: vec4<f32>,
    @location(2) uv: vec4<f32>,
    @location(3) color: vec4<f32>,
) -> TextOut {
    var origin = anchor.xy;
    if (anchor.w > 0.5) {
        origin = to_px(anchor.xyz);
    }
    let xy = quad_uv(vi);
    var local = offset_size.xy + xy * offset_size.zw;
    // w < -0.5 rotates by z radians, clockwise with y down, so a 3D axis title
    // follows its edge. z > 0.5 on other screen text runs up the axis (90° CCW).
    if (anchor.w < -0.5) {
        let c = cos(anchor.z);
        let s = sin(anchor.z);
        local = vec2<f32>(c * local.x - s * local.y, s * local.x + c * local.y);
    } else if (anchor.w < 0.5 && anchor.z > 0.5) {
        local = vec2<f32>(local.y, -local.x);
    }
    let px = origin + local;
    var out: TextOut;
    out.clip = px_to_clip(px);
    out.color = color;
    out.uv = mix(uv.xy, uv.zw, xy);
    return out;
}

@fragment
fn fs_text(in: TextOut) -> @location(0) vec4<f32> {
    let coverage = textureSample(mark_tex, mark_samp, in.uv).r;
    return shade(in.color.rgb, in.color.a, coverage);
}

fn atlas_load(ix: i32, iy: i32, iz: i32) -> vec4<f32> {
    let nx = max(i32(u.dose1.x + 0.5), 1);
    let ny = max(i32(u.dose1.y + 0.5), 1);
    let nz = max(i32(u.dose1.z + 0.5), 1);
    let tiles = max(i32(ceil(sqrt(f32(nz)))), 1);
    let z = clamp(iz, 0, nz - 1);
    let tx = z % tiles;
    let ty = z / tiles;
    let x = tx * nx + clamp(ix, 0, nx - 1);
    let y = ty * ny + clamp(ny - 1 - iy, 0, ny - 1);
    let dims = textureDimensions(mark_tex);
    if (x < 0 || y < 0 || x >= i32(dims.x) || y >= i32(dims.y) - 1) {
        // 0.5 is zero dose. The slice atlas is signed around mid-grey.
        return vec4<f32>(0.5, 0.0, 0.0, 0.0);
    }
    return textureLoad(mark_tex, vec2<i32>(x, y), 0);
}

fn ramp_color(t: f32) -> vec4<f32> {
    let dims = textureDimensions(mark_tex);
    let x = clamp(i32(clamp(t, 0.0, 1.0) * 255.0), 0, 255);
    return textureLoad(mark_tex, vec2<i32>(x, i32(dims.y) - 1), 0);
}

fn turned_uv(uv: vec2<f32>, turns: u32) -> vec2<f32> {
    let t = turns % 4u;
    if (t == 1u) { return vec2<f32>(uv.y, 1.0 - uv.x); }
    if (t == 2u) { return vec2<f32>(1.0 - uv.x, 1.0 - uv.y); }
    if (t == 3u) { return vec2<f32>(1.0 - uv.y, uv.x); }
    return uv;
}

fn catmull(d: f32) -> f32 {
    let x = abs(d);
    if (x >= 2.0) { return 0.0; }
    if (x >= 1.0) { return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0; }
    return (1.5 * x - 2.5) * x * x + 1.0;
}

fn sample_grid(x: f32, y: f32, z: f32) -> vec4<f32> {
    let sampling = u32(u.dose3.y + 0.5);
    if (sampling == 0u) {
        return atlas_load(i32(round(x)), i32(round(y)), i32(round(z)));
    }
    let x0 = i32(floor(x));
    let y0 = i32(floor(y));
    let z0 = i32(floor(z));
    var acc = vec4<f32>(0.0);
    if (sampling == 1u) {
        let tx = x - floor(x);
        let ty = y - floor(y);
        let tz = z - floor(z);
        for (var dz = 0; dz < 2; dz = dz + 1) {
            for (var dy = 0; dy < 2; dy = dy + 1) {
                for (var dx = 0; dx < 2; dx = dx + 1) {
                    let wx = select(1.0 - tx, tx, dx == 1);
                    let wy = select(1.0 - ty, ty, dy == 1);
                    let wz = select(1.0 - tz, tz, dz == 1);
                    acc = acc + atlas_load(x0 + dx, y0 + dy, z0 + dz) * (wx * wy * wz);
                }
            }
        }
        return acc;
    }
    for (var dz = 0; dz < 4; dz = dz + 1) {
        for (var dy = 0; dy < 4; dy = dy + 1) {
            for (var dx = 0; dx < 4; dx = dx + 1) {
                let ox = dx - 1;
                let oy = dy - 1;
                let oz = dz - 1;
                let w = catmull(x - (floor(x) + f32(ox))) * catmull(y - (floor(y) + f32(oy))) * catmull(z - (floor(z) + f32(oz)));
                acc = acc + atlas_load(x0 + ox, y0 + oy, z0 + oz) * w;
            }
        }
    }
    return acc;
}

fn window_t(raw: f32, lo: f32, hi: f32) -> f32 {
    return clamp((raw * u.dose2.z - lo) / max(hi - lo, 0.000001), 0.0, 1.0);
}

fn wash(raw: f32, lo: f32, hi: f32, under: vec3<f32>, has_ct: bool) -> vec4<f32> {
    let color = ramp_color(window_t(raw, lo, hi));
    let alpha = clamp(u.dose2.w, 0.0, 1.0);
    if (!has_ct) {
        return vec4<f32>(color.rgb, alpha);
    }
    let rgb = under * (1.0 - alpha) + color.rgb * alpha;
    return vec4<f32>(rgb, 1.0);
}

fn dose_fragment(uv: vec2<f32>, coverage: f32, plot_h: f32) -> vec4<f32> {
    let plane = u32(u.dose0.x + 0.5);
    if (plane == 3u) {
        // Elevation lives in dose0.z. Turning the film with it rolls the picture.
        let marched = march_color(uv, plot_h);
        return shade(marched.rgb, marched.a, coverage);
    }
    let film = turned_uv(uv, u32(u.dose0.z + 0.5));
    var raw = 0.0;
    var under = vec3<f32>(0.0);
    var has_ct = false;
    if (u.dose0.w > 0.5) {
        let cols = max(u.dose6.x, 1.0);
        let rows = max(u.dose6.y, 1.0);
        let ix = i32(round(film.x * cols - 0.5));
        let iy = i32(round((1.0 - film.y) * rows - 0.5));
        let dims = textureDimensions(dose_int);
        let x = clamp(ix, 0, i32(dims.x) - 1);
        let y = clamp(iy + i32(u.dose6.z), 0, i32(dims.y) - 1);
        raw = textureLoad(dose_int, vec2<i32>(x, y), 0).r;
        let color = wash(raw, u.dose2.x, u.dose2.y, under, false);
        return shade(color.rgb, color.a, coverage);
    }
    // Axial is X across and Y up. Coronal is X across and depth up.
    // Sagittal is Y across and depth up, the same axes as the field box.
    // Two voxels of padding sit outside the lattice. dose0.y is a lattice index.
    let lattice = max(vec3<f32>(textureDimensions(dose_vol)) - vec3<f32>(4.0), vec3<f32>(1.0));
    let slice = u.dose0.y;
    var vx = film.x * lattice.x - 0.5;
    var vy = (1.0 - film.y) * lattice.y - 0.5;
    var vz = slice;
    if (plane == 1u) {
        vy = slice;
        vz = (1.0 - film.y) * lattice.z - 0.5;
    } else if (plane == 2u) {
        vx = slice;
        vy = film.x * lattice.y - 0.5;
        vz = (1.0 - film.y) * lattice.z - 0.5;
    }
    let p = u.dose4.xyz + (vec3<f32>(vx, vy, vz) + vec3<f32>(0.5)) * grid_spacing();
    raw = vol_sample(p);
    if (u.dose6.w > 0.5) {
        var cx = film.x * u.dose1.x - 0.5;
        var cy = (1.0 - film.y) * u.dose1.y - 0.5;
        var cz = u.dose6.x;
        if (plane == 1u) {
            cy = u.dose6.x;
            cz = (1.0 - film.y) * u.dose1.z - 0.5;
        } else if (plane == 2u) {
            cx = u.dose6.x;
            cy = film.x * u.dose1.y - 0.5;
            cz = (1.0 - film.y) * u.dose1.z - 0.5;
        }
        let texel = sample_grid(cx, cy, cz);
        has_ct = texel.b > 0.5;
        under = vec3<f32>(texel.g);
    }
    let color = wash(raw, u.dose2.x, u.dose2.y, under, has_ct);
    return shade(color.rgb, color.a, coverage);
}

// Vispy turntable march. The same steps are `scan_kit_core::ray_rgba`.
// Empty 8³ bricks are skipped. The brick grid is dilated, so a skip is exact.
const VIEW_DEPTH_MM: f32 = 8.0;
const DOSE_FLOOR: f32 = 0.02;

fn vol_at(ix: i32, iy: i32, iz: i32) -> f32 {
    // Cells inside a dilated boundary brick can tap past the lattice — the
    // brick grid rounds dims up to a multiple of 8, so clamp every texel.
    let dims = vec3<i32>(textureDimensions(dose_vol));
    let t = clamp(vec3<i32>(ix + 2, iy + 2, iz + 2), vec3<i32>(0), dims - vec3<i32>(1));
    return textureLoad(dose_vol, t, 0).r;
}

fn vol_hw(p: vec3<f32>) -> f32 {
    let dims = vec3<f32>(textureDimensions(dose_vol));
    let cell = (p - u.dose4.xyz) / grid_spacing();
    let uv = (cell + vec3<f32>(2.0)) / dims;
    return textureSampleLevel(dose_vol, dose_samp, uv, 0.0).r;
}

fn vol_cubic(q: vec3<f32>) -> f32 {
    let x0 = i32(floor(q.x));
    let y0 = i32(floor(q.y));
    let z0 = i32(floor(q.z));
    var acc = 0.0;
    for (var dz = -1; dz < 3; dz = dz + 1) {
        for (var dy = -1; dy < 3; dy = dy + 1) {
            for (var dx = -1; dx < 3; dx = dx + 1) {
                let w = catmull(q.x - f32(x0 + dx)) * catmull(q.y - f32(y0 + dy)) * catmull(q.z - f32(z0 + dz));
                acc = acc + vol_at(x0 + dx, y0 + dy, z0 + dz) * w;
            }
        }
    }
    return acc;
}

fn vol_sample(p: vec3<f32>) -> f32 {
    let q = (p - u.dose4.xyz) / grid_spacing() - 0.5;
    let sampling = u32(u.dose3.y + 0.5);
    if (sampling == 0u) {
        // Python nearest is floor(cell). q is cell - 0.5.
        let cell = q + 0.5;
        return vol_at(i32(floor(cell.x)), i32(floor(cell.y)), i32(floor(cell.z)));
    }
    if (sampling == 2u) {
        return vol_cubic(q);
    }
    return vol_hw(p);
}

fn brick_of(cell: vec3<f32>) -> f32 {
    let b = vec3<i32>(floor(cell / 8.0));
    let dims = textureDimensions(dose_brick);
    if (b.x < 0 || b.y < 0 || b.z < 0 || b.x >= i32(dims.x) || b.y >= i32(dims.y) || b.z >= i32(dims.z)) {
        return 0.0;
    }
    return textureLoad(dose_brick, b, 0).r;
}

fn axis_step(cell: f32, dir_mm: f32, voxel: f32, best: f32) -> f32 {
    let dir_i = dir_mm / voxel;
    if (abs(dir_i) < 1e-8) { return best; }
    let brick = floor(cell / 8.0) * 8.0;
    var bound = brick;
    if (dir_i > 0.0) { bound = brick + 8.0; }
    // step >= 0 inside a brick — the nearest face IS the constraint, and
    // skipping a ~0 distance hops the very face being crossed (the CPU
    // march at dose/ray.rs carries this same comment).
    let step = (bound - cell) / dir_i;
    return min(best, step);
}

fn steps_to_leave(cell: vec3<f32>, dir: vec3<f32>, spacing: vec3<f32>, step: f32) -> i32 {
    var delta = 1e30;
    delta = axis_step(cell.x, dir.x, spacing.x, delta);
    delta = axis_step(cell.y, dir.y, spacing.y, delta);
    delta = axis_step(cell.z, dir.z, spacing.z, delta);
    let steps = ceil(delta / step);
    if (steps < 1.0 || steps > 1e8) { return 1; }
    return i32(steps);
}

fn clip_axis(t: vec2<f32>, origin: f32, dir: f32, bmin: f32, bmax: f32) -> vec3<f32> {
    if (abs(dir) < 1e-8) {
        let ok = select(0.0, 1.0, origin >= bmin && origin <= bmax);
        return vec3<f32>(t.x, t.y, ok);
    }
    var near = (bmin - origin) / dir;
    var far = (bmax - origin) / dir;
    if (near > far) {
        let swap = near;
        near = far;
        far = swap;
    }
    let t0 = max(t.x, near);
    let t1 = min(t.y, far);
    return vec3<f32>(t0, t1, select(0.0, 1.0, t0 <= t1));
}

fn march_basis(azimuth: f32, elevation: f32) -> mat3x3<f32> {
    let ce = cos(elevation);
    let se = sin(elevation);
    let ca = cos(azimuth);
    let sa = sin(azimuth);
    let look = normalize(vec3<f32>(-ce * sa, ce * ca, -se));
    let right = normalize(vec3<f32>(ca, sa, 0.0));
    let up = normalize(cross(right, look));
    return mat3x3<f32>(look, right, up);
}

fn film_fy(extent: vec3<f32>, aspect: f32, zoom: f32) -> f32 {
    let pad_x = max(extent.x * 0.12, 1.0);
    let pad_y = max(extent.y * 0.12, 1.0);
    let pad_z = max(extent.z * 0.12, 1.0);
    var rx = extent.x + 2.0 * pad_x;
    var ry = extent.y + 2.0 * pad_y;
    var rz = extent.z + 2.0 * pad_z;
    if (aspect > 1.0) {
        rx = rx / aspect;
        ry = ry / aspect;
    } else {
        rz = rz * aspect;
    }
    let rxs = sqrt(rx * rx + ry * ry);
    let rys = sqrt(rx * rx + ry * ry + rz * rz);
    let scale = max(rxs, rys) * 1.04 * zoom;
    if (aspect > 1.0) { return scale; }
    return scale / aspect;
}

fn march_window(mode: u32, typical: f32) -> vec2<f32> {
    let gain = max(u.dose2.z, 0.01);
    let lo = u.dose2.x;
    let hi = u.dose2.y;
    let line = max(u.dose5.y, 0.000001);
    if (mode == 0u) {
        if (lo < 0.0) {
            let reach = line / gain;
            return vec2<f32>(-reach, reach);
        }
        let peak = max(typical, 0.000001);
        let flo = clamp(lo / peak, 0.0, 1.0);
        let fhi = max(hi / peak, flo + 0.0001);
        let scale = line / gain;
        return vec2<f32>(flo * scale, fhi * scale);
    }
    if (lo < 0.0) {
        let reach = typical / gain;
        return vec2<f32>(-reach, reach);
    }
    return vec2<f32>(lo / gain, max(hi, lo + 0.000001) / gain);
}

fn fog_sample(dose: f32, step: f32, typical: f32) -> vec4<f32> {
    let gain = clamp(u.dose2.z, 0.0, 1.0);
    let reach = max(typical, 0.000001);
    let lo = u.dose2.x;
    let hi = u.dose2.y;
    let t = clamp((dose - lo) / max(hi - lo, 0.000001), 0.0, 1.0);
    let rgb = ramp_color(t).rgb;
    var alpha = 0.0;
    if (lo < 0.0) {
        alpha = clamp(abs(dose / reach), 0.0, 1.0) * gain * step / VIEW_DEPTH_MM;
    } else {
        let tau = gain * max(dose, 0.0) / reach * step / VIEW_DEPTH_MM;
        alpha = 1.0 - exp(-tau);
    }
    return vec4<f32>(rgb, clamp(alpha, 0.0, 1.0));
}

fn gantry_cs() -> vec2<f32> {
    let th = radians(u.dose3.w);
    return vec2<f32>(cos(th), sin(th));
}

fn view_extent_of(extent: vec3<f32>) -> vec3<f32> {
    let cs = gantry_cs();
    let c = abs(cs.x);
    let s = abs(cs.y);
    return vec3<f32>(extent.x, c * extent.y + s * extent.z, s * extent.y + c * extent.z);
}

fn to_lattice(p: vec3<f32>, origin: vec3<f32>, extent: vec3<f32>) -> vec3<f32> {
    let cs = gantry_cs();
    let center = origin + extent * 0.5;
    let d = p - center;
    return center + vec3<f32>(d.x, cs.x * d.y + cs.y * d.z, -cs.y * d.y + cs.x * d.z);
}

fn lattice_direction(dir: vec3<f32>) -> vec3<f32> {
    let cs = gantry_cs();
    return vec3<f32>(dir.x, cs.x * dir.y + cs.y * dir.z, -cs.y * dir.y + cs.x * dir.z);
}

fn zero_color() -> vec4<f32> {
    let mode = u32(u.dose3.x + 0.5);
    let typical = max(u.dose5.z, 0.000001);
    let window = march_window(mode, typical);
    let t = clamp((0.0 - window.x) / max(window.y - window.x, 0.000001), 0.0, 1.0);
    let color = ramp_color(t);
    return vec4<f32>(color.rgb, 1.0);
}

fn to_view_pt(q: vec3<f32>, origin: vec3<f32>, extent: vec3<f32>) -> vec3<f32> {
    let cs = gantry_cs();
    let center = origin + extent * 0.5;
    let d = q - center;
    return center + vec3<f32>(d.x, cs.x * d.y - cs.y * d.z, cs.y * d.y + cs.x * d.z);
}

fn lattice_corner(lo: vec3<f32>, hi: vec3<f32>, bits: i32, origin: vec3<f32>, extent: vec3<f32>) -> vec3<f32> {
    let x = select(lo.x, hi.x, (bits & 1) == 1);
    let y = select(lo.y, hi.y, (bits & 2) == 2);
    let z = select(lo.z, hi.z, (bits & 4) == 4);
    return to_view_pt(vec3<f32>(x, y, z), origin, extent);
}

// The volume camera. `film` is pixel ndc x, pixel ndc y, aspect, picture height.
// `lens` is tan(fov/2), ortho half-height, 1 when orthographic.
struct RayCam {
    eye: vec3<f32>,
    dir: vec3<f32>,
    look: vec3<f32>,
    right: vec3<f32>,
    up: vec3<f32>,
    film: vec4<f32>,
    lens: vec4<f32>,
}

// Pixel offset of a view-space point from this fragment. z is depth along look;
// negative means the point is behind the camera.
fn project_delta(cam: RayCam, p: vec3<f32>) -> vec3<f32> {
    let rel = p - cam.eye;
    let depth = dot(rel, cam.look);
    let aspect = max(cam.film.z, 0.001);
    let plot_h = max(cam.film.w, 1.0);
    var nx: f32;
    var ny: f32;
    if (cam.lens.z > 0.5) {
        let half_y = max(cam.lens.y, 0.001);
        nx = dot(rel, cam.right) / (aspect * half_y);
        ny = dot(rel, cam.up) / half_y;
    } else {
        if (depth < 0.001) {
            return vec3<f32>(0.0, 0.0, -1.0);
        }
        let tan_y = max(cam.lens.x, 0.001);
        nx = dot(rel, cam.right) / (depth * aspect * tan_y) - cam.film.x;
        ny = dot(rel, cam.up) / (depth * tan_y) - cam.film.y;
    }
    let scale = plot_h * 0.5;
    return vec3<f32>(nx * aspect * scale, ny * scale, depth);
}

// Coverage of a 1px stroke, matching `fs_line`, and the ray parameter of the
// covered point. An edge that crosses the camera is clipped to the near plane
// before it is projected, so the line stays a line.
fn edge_px(cam: RayCam, a: vec3<f32>, b: vec3<f32>) -> vec2<f32> {
    var da = project_delta(cam, a);
    var db = project_delta(cam, b);
    var pa = a;
    var pb = b;
    // The near-plane clip only exists for the perspective divide — ortho
    // projection is depth-independent, so the clip would hide edges that
    // still project.
    if (cam.lens.z <= 0.5) {
        if (da.z < 0.001 && db.z < 0.001) {
            return vec2<f32>(0.0, 0.0);
        }
        if (da.z < 0.001) {
            let u = (0.001 - da.z) / (db.z - da.z);
            pa = mix(a, b, u);
            da = project_delta(cam, pa);
        } else if (db.z < 0.001) {
            let u = (0.001 - db.z) / (da.z - db.z);
            pb = mix(b, a, u);
            db = project_delta(cam, pb);
        }
    }
    let ab = db.xy - da.xy;
    let len2 = max(dot(ab, ab), 0.0001);
    let s = clamp(dot(-da.xy, ab) / len2, 0.0, 1.0);
    let dist = length(da.xy + ab * s);
    let coverage = clamp(1.0 - dist, 0.0, 1.0);
    // Depth is the ray parameter of the closest point on the edge, the same
    // quantity the march uses. Screen-space interpolation of that parameter
    // runs long when a vertex is near the camera and hides the edge.
    let v = pb - pa;
    let w = cam.eye - pa;
    let bv = dot(cam.dir, v);
    let c = max(dot(v, v), 0.00000001);
    let denom = c - bv * bv;
    var along = 0.0;
    if (abs(denom) > 0.00001) {
        along = clamp((dot(v, w) - bv * dot(cam.dir, w)) / denom, 0.0, 1.0);
    } else {
        along = clamp(dot(w, v) / c, 0.0, 1.0);
    }
    let q = pa + v * along;
    return vec2<f32>(coverage, dot(q - cam.eye, cam.dir));
}

// best.xyz is ink. best.w is coverage.
fn consider(best: vec4<f32>, sample: vec2<f32>, ink: vec3<f32>, t_lo: f32, t_hi: f32) -> vec4<f32> {
    if (sample.x <= best.w || sample.y < t_lo || sample.y > t_hi) {
        return best;
    }
    return vec4<f32>(ink, sample.x);
}

fn cover_box(best: vec4<f32>, cam: RayCam, lo: vec3<f32>, hi: vec3<f32>, origin: vec3<f32>, extent: vec3<f32>, ink: vec3<f32>, t_lo: f32, t_hi: f32) -> vec4<f32> {
    var nearest = best;
    var axis = 0;
    loop {
        if (axis >= 3) { break; }
        var bit = 1;
        if (axis == 1) { bit = 2; }
        else if (axis == 2) { bit = 4; }
        var i = 0;
        loop {
            if (i >= 4) { break; }
            var low = i;
            if (axis == 0) {
                let yb = i - (i / 2) * 2;
                let zb = i / 2;
                low = yb * 2 + zb * 4;
            } else if (axis == 1) {
                let xb = i - (i / 2) * 2;
                let zb = i / 2;
                low = xb + zb * 4;
            }
            let sample = edge_px(cam, lattice_corner(lo, hi, low, origin, extent), lattice_corner(lo, hi, low + bit, origin, extent));
            nearest = consider(nearest, sample, ink, t_lo, t_hi);
            i = i + 1;
        }
        axis = axis + 1;
    }
    return nearest;
}

fn nice_step(raw: f32) -> f32 {
    var magnitude = 1.0;
    for (var digit = 0; digit < 38; digit = digit + 1) {
        if (raw <= magnitude) { return magnitude; }
        if (raw <= 2.0 * magnitude) { return 2.0 * magnitude; }
        if (raw <= 5.0 * magnitude) { return 5.0 * magnitude; }
        magnitude = magnitude * 10.0;
    }
    return 1.0e38;
}

fn tick_major(k: f32, every: f32, k0: f32, k1: f32) -> bool {
    let gap = min(k - k0, k1 - k);
    if (gap < 0.01) { return true; }
    let on_step = abs(k - every * round(k / every)) < 0.01;
    return on_step && gap >= 0.6 * every;
}

fn edge_root(axis: i32, mark: f32, origin: vec3<f32>, z1: f32) -> vec3<f32> {
    if (axis == 0) { return vec3<f32>(mark, origin.y, z1); }
    if (axis == 1) { return vec3<f32>(origin.x, mark, z1); }
    return vec3<f32>(origin.x, origin.y, mark);
}

fn hang_ticks(best: vec4<f32>, cam: RayCam, origin: vec3<f32>, extent: vec3<f32>, axis: i32, out: vec3<f32>, stub: f32, ink: vec3<f32>, t_lo: f32, t_hi: f32) -> vec4<f32> {
    var nearest = best;
    let z1 = origin.z + extent.z;
    var lo = origin.x;
    var hi = origin.x + extent.x;
    if (axis == 1) {
        lo = origin.y;
        hi = origin.y + extent.y;
    } else if (axis == 2) {
        lo = origin.z;
        hi = z1;
    }
    let k0 = ceil(lo / 10.0 - 0.000001);
    let k1 = floor(hi / 10.0 + 0.000001);
    let count = max(k1 - k0 + 1.0, 0.0);
    let stride = nice_step(ceil(count / 96.0));
    let positions = ceil(count / stride);
    let every = stride * nice_step(ceil(positions / 8.0));
    let first = ceil(k0 / stride - 0.000001) * stride;
    let last = floor(k1 / stride + 0.000001) * stride;
    var k = first;
    var n = 0;
    loop {
        if (k > k1 + 0.01 || n >= 96) { break; }
        let mark = k * 10.0;
        let len = select(stub * 0.55, stub, tick_major(k, every, first, last));
        let root = edge_root(axis, mark, origin, z1);
        let sample = edge_px(cam, to_view_pt(root, origin, extent), to_view_pt(root + out * len, origin, extent));
        nearest = consider(nearest, sample, ink, t_lo, t_hi);
        k = k + stride;
        n = n + 1;
    }
    if (k1 < k0 || abs(lo - first * 10.0) > 0.05) {
        let root = edge_root(axis, lo, origin, z1);
        let sample = edge_px(cam, to_view_pt(root, origin, extent), to_view_pt(root + out * stub, origin, extent));
        nearest = consider(nearest, sample, ink, t_lo, t_hi);
    }
    if (k1 < k0 || abs(hi - last * 10.0) > 0.05) {
        let root = edge_root(axis, hi, origin, z1);
        let sample = edge_px(cam, to_view_pt(root, origin, extent), to_view_pt(root + out * stub, origin, extent));
        nearest = consider(nearest, sample, ink, t_lo, t_hi);
    }
    return nearest;
}

// Centimetre ticks on the three edges that meet at the entrance corner.
// dose6.w bits 0..2 pick EDGE_OUT's second direction for X, Y, and depth.
// Numbered ticks are the long ones; they match axis_ticks.
fn cover_ticks(best: vec4<f32>, cam: RayCam, origin: vec3<f32>, extent: vec3<f32>, t_lo: f32, t_hi: f32) -> vec4<f32> {
    let stub = clamp(0.02 * max(extent.x, max(extent.y, extent.z)), 1.5, 6.0);
    let code = u32(u.dose6.w + 0.5);
    let ink = vec3<f32>(0.62, 0.66, 0.7);
    let x_out = select(vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), (code & 1u) == 1u);
    let y_out = select(vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), (code & 2u) == 2u);
    let z_out = select(vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, -1.0, 0.0), (code & 4u) == 4u);
    var nearest = hang_ticks(best, cam, origin, extent, 0, x_out, stub, ink, t_lo, t_hi);
    nearest = hang_ticks(nearest, cam, origin, extent, 1, y_out, stub, ink, t_lo, t_hi);
    return hang_ticks(nearest, cam, origin, extent, 2, z_out, stub, ink, t_lo, t_hi);
}

fn clip_box(eye: vec3<f32>, dir: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec3<f32> {
    var clip = clip_axis(vec2<f32>(0.0, 1e30), eye.x, dir.x, bmin.x, bmax.x);
    if (clip.z < 0.5) { return clip; }
    clip = clip_axis(clip.xy, eye.y, dir.y, bmin.y, bmax.y);
    if (clip.z < 0.5) { return clip; }
    return clip_axis(clip.xy, eye.z, dir.z, bmin.z, bmax.z);
}

// World size of one picture pixel at distance `t` along the ray. `plot_h` is the
// picture, not the canvas: the volume is one cell of a taller frame.
fn world_per_pixel(t: f32, fy: f32, plot_h: f32) -> f32 {
    let span = max(plot_h, 1.0);
    let fov = min(u.dose7.w, 3.124139);
    if (fov <= 0.0001) {
        return fy / span;
    }
    return max(t, 0.001) * 2.0 * tan(fov * 0.5) / span;
}

// One picture pixel of ray travel. An edge that lies on the dose surface sits a
// fraction past the hit, and a hard test drops it. This is depth bias, not width.
fn pixel_world(cam: RayCam, t: f32) -> f32 {
    let span = max(cam.film.w, 1.0);
    if (cam.lens.z > 0.5) {
        return max(cam.lens.y, 0.001) * 2.0 / span;
    }
    return max(t, 0.001) * 2.0 * max(cam.lens.x, 0.001) / span;
}

fn over_guides(color: vec4<f32>, cam: RayCam, origin: vec3<f32>, extent: vec3<f32>, hit_t: f32) -> vec4<f32> {
    var box_ink = vec3<f32>(0.55, 0.58, 0.62);
    if (u.dose9.w > 0.5) {
        box_ink = vec3<f32>(0.25, 0.8, 0.85);
    }
    let slop = 1.5 * pixel_world(cam, hit_t);
    var best = vec4<f32>(0.0);
    best = cover_box(best, cam, origin, origin + extent, origin, extent, box_ink, 0.0, hit_t + slop);
    best = cover_ticks(best, cam, origin, extent, 0.0, hit_t + slop);
    if (u.dose8.w > 0.5) {
        // The field wire is drawn through the dose. A hidden box edge does not erase it,
        // because each edge keeps its own coverage.
        best = cover_box(best, cam, u.dose8.xyz, u.dose9.xyz, origin, extent, vec3<f32>(0.86, 0.68, 0.22), 0.0, 1e20);
    }
    if (best.w < 0.004) {
        return color;
    }
    return vec4<f32>(mix(color.rgb, best.xyz, best.w), max(color.a, best.w));
}

fn march_color(uv: vec2<f32>, plot_h: f32) -> vec4<f32> {
    let spacing = grid_spacing();
    let voxel = march_step();
    // dose6.xyz is the true unpadded lattice extent in millimetres — the
    // pooled atlas shape would round the box up by up to one pooled voxel.
    let extent = max(u.dose6.xyz, vec3<f32>(1e-6));
    let origin = u.dose4.xyz;
    let gantry = u.dose3.w;
    var box_o = origin;
    var box_e = extent;
    if (abs(gantry) > 0.001) {
        box_e = view_extent_of(extent);
        let lcenter = origin + extent * 0.5;
        box_o = lcenter - box_e * 0.5;
    }
    let center = origin + extent * 0.5 + u.dose7.xyz;
    let aspect = max(u.dose5.x, 0.001);
    let zoom = max(u.dose4.w, 0.05);
    let fy = film_fy(box_e, aspect, zoom);
    // 179 degrees. A 180 degree field makes tan(fov/2) infinite.
    let fov = min(u.dose7.w, 3.124139);
    let basis = march_basis(u.dose0.y, u.dose0.z);
    let look = basis[0];
    let right = basis[1];
    let up = basis[2];
    let x = uv.x * 2.0 - 1.0;
    let y = (1.0 - uv.y) * 2.0 - 1.0;
    var eye: vec3<f32>;
    var dir: vec3<f32>;
    var distance: f32;
    if (fov <= 0.0001) {
        let half_y = fy * 0.5;
        distance = length(box_e) + half_y;
        eye = center - look * distance + right * x * aspect * half_y + up * y * half_y;
        dir = look;
    } else {
        distance = fy / (2.0 * tan(fov * 0.5));
        let tan_y = tan(fov * 0.5);
        eye = center - look * distance;
        dir = normalize(look + right * x * aspect * tan_y + up * y * tan_y);
    }
    var cam: RayCam;
    cam.eye = eye;
    cam.dir = dir;
    cam.look = look;
    cam.right = right;
    cam.up = up;
    cam.film = vec4<f32>(x, y, aspect, plot_h);
    cam.lens = vec4<f32>(tan(fov * 0.5), fy * 0.5, select(0.0, 1.0, fov <= 0.0001), 0.0);
    let bmax = box_o + box_e;
    // Ticks stick out by up to 6 mm. The 1px stroke also covers the pixel just
    // outside the cube, so that fringe is inside the shell too.
    let reach = distance + length(box_e);
    let shell = max(6.0, 1.5 * world_per_pixel(reach, fy, plot_h));
    let wide = clip_box(eye, dir, box_o - vec3<f32>(shell), bmax + vec3<f32>(shell));
    // A ray with nothing to show is transparent on the CPU path - the panel
    // background must show through here too, not the ramp's zero color.
    if (wide.z < 0.5 || wide.y < 0.0) { return vec4<f32>(0.0); }
    let clip = clip_box(eye, dir, box_o, bmax);
    let t0 = max(clip.x, 0.0);
    let t1 = clip.y;
    let dist = t1 - t0;
    if (clip.z < 0.5 || dist < 0.001) {
        return over_guides(vec4<f32>(0.0), cam, origin, extent, wide.y);
    }
    // A chord longer than 1024 voxels still crosses the whole volume —
    // coarsen the step rather than truncating the march short of the back
    // face, matching the CPU march. Positions, fog, integration and brick
    // hops are all per-step, so the one coarsened length stays consistent.
    let coarse = max(voxel, dist / 1024.0);
    let nstep = i32(clamp(ceil(dist / coarse), 1.0, 1024.0));
    // ceil() chooses the sample count; the samples then tile the chord
    // exactly, matching the CPU march instead of charging past the exit.
    let mstep = dist / f32(nstep);
    let entry = eye + dir * t0;
    let mode = u32(u.dose3.x + 0.5);
    let typical = max(u.dose5.z, 0.000001);
    var integ = 0.0;
    var peak = 0.0;
    var trans = 1.0;
    var col = vec3<f32>(0.0);
    var wsum = 0.0;
    var wpos = 0.0;
    var peak_t = t0;
    var fog_t = t1;
    var fog_marked = false;
    var i = 0;
    var guard = 0;
    loop {
        if (i >= nstep || guard >= 1024) { break; }
        guard = guard + 1;
        let p = entry + dir * mstep * (f32(i) + 0.5);
        var q = p;
        var step_dir = dir;
        if (abs(gantry) > 0.001) {
            q = to_lattice(p, origin, extent);
            step_dir = lattice_direction(dir);
        }
        let cell = (q - origin) / spacing;
        let occupancy = brick_of(cell);
        // Cubic reconstruction overshoots the stored voxel max - the CPU
        // march refuses the peak shortcut for it, so must the GPU.
        if (occupancy <= 0.0
            || (mode == 1u && u32(u.dose3.y + 0.5) != 2u && occupancy <= peak)) {
            i = i + steps_to_leave(cell, step_dir, spacing, mstep);
        } else {
            let dose = vol_sample(q);
            let t_here = t0 + mstep * (f32(i) + 0.5);
            if (mode == 1u) {
                if (dose >= peak) { peak_t = t_here; }
                peak = max(peak, dose);
            } else if (mode == 2u) {
                let before = trans;
                let fog = fog_sample(dose, mstep, typical);
                col = col + trans * fog.rgb * fog.a;
                trans = trans * (1.0 - fog.a);
                if (!fog_marked && before >= 0.5 && trans < 0.5) {
                    fog_t = t_here;
                    fog_marked = true;
                }
                if (trans < 0.02) { break; }
            } else {
                integ = integ + dose * mstep;
                if (abs(dose) >= 0.1 * typical) {
                    wsum = wsum + abs(dose);
                    wpos = wpos + abs(dose) * t_here;
                }
            }
            i = i + 1;
        }
    }
    var hit_t = t1;
    if (mode == 1u) {
        hit_t = peak_t;
    } else if (mode == 2u && fog_marked) {
        hit_t = fog_t;
    } else if (wsum > 0.0) {
        hit_t = wpos / wsum;
    }
    let opacity = clamp(u.dose2.w, 0.0, 1.0);
    var color = vec4<f32>(0.0);
    if (mode == 2u) {
        let covered = 1.0 - trans;
        if (covered >= 0.02) {
            color = vec4<f32>(col / covered, covered * opacity);
        }
    } else {
        var shown = integ;
        if (mode == 1u) { shown = peak; }
        let window = march_window(mode, typical);
        let scale = max(max(abs(window.x), abs(window.y)), 0.000001);
        if (abs(shown) >= scale * DOSE_FLOOR) {
            let t = clamp((shown - window.x) / max(window.y - window.x, 0.000001), 0.0, 1.0);
            color = vec4<f32>(ramp_color(t).rgb, opacity);
        } else {
            hit_t = t1;
        }
    }
    return over_guides(color, cam, origin, extent, hit_t);
}
"#;

pub fn plot_shader_source() -> &'static str {
    PLOT_SHADER
}

pub fn compile_plot_shader() -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(PLOT_SHADER).map_err(|err| err.to_string())?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).map_err(|err| err.to_string())?;
    Ok(())
}

#[derive(Clone, Copy)]
pub struct PlotInput {
    pub x: f32,
    pub y: f32,
    pub dx: f32,
    pub dy: f32,
    pub wheel: f32,
    pub drag: bool,
    pub reset: bool,
    /// DOM `buttons`: bit 0 left, bit 1 right. Zero means left for compatibility.
    pub buttons: u8,
    pub shift: bool,
}

impl Default for PlotInput {
    fn default() -> Self {
        Self {
            x: -1.0,
            y: -1.0,
            dx: 0.0,
            dy: 0.0,
            wheel: 0.0,
            drag: false,
            reset: false,
            buttons: 0,
            shift: false,
        }
    }
}

pub struct PlotFrame {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub hover_hit: bool,
    pub hover_x: f32,
    pub hover_y: f32,
    pub series: Option<u32>,
}

// `id` on a mark is 0 for the grid and spines. Otherwise it is the series index
// across all panels, in scene order, plus 1. Hover reports `id - 1`.

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LineRec {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub color: [f32; 4],
    pub thickness: f32,
    pub id: u32,
    /// 0 solid, 1 dash, 2 dot. The fragment shader patterns the stroke.
    pub pattern: u8,
    /// Pixel distance along the polyline at `a`. Stamped for the current camera.
    pub phase: f32,
}

const LINE_SOLID: u8 = 0;
const LINE_DASH: u8 = 1;
const LINE_DOT: u8 = 2;

#[derive(Clone, Debug)]
pub(crate) struct PointRec {
    pub p: [f32; 3],
    pub radius: f32,
    pub color: [f32; 4],
    pub id: u32,
    /// Sample time. Timed series drop non-finite samples at build; untimed
    /// points ship `NaN` and are only read when a run flags `timed`.
    pub time: f32,
}

impl PartialEq for PointRec {
    fn eq(&self, other: &Self) -> bool {
        self.p == other.p
            && self.radius == other.radius
            && self.color == other.color
            && self.id == other.id
            && self.time.to_bits() == other.time.to_bits()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct QuadRec {
    pub a: [f32; 2],
    pub b: [f32; 2],
    /// Third corner. `None` is an axis-aligned quad from `a` to `b`.
    pub c: Option<[f32; 2]>,
    /// `> 2.5` is a screen-space color ramp, `> 1.5` samples the volume,
    /// `> 0.5` is a baked heatmap, `< -1.5` is a screen-space tick. Otherwise `color`.
    pub heat: f32,
    pub color: [f32; 4],
    pub id: u32,
    /// Index into `Marks::heatmaps`.
    pub heatmap: Option<usize>,
}

struct GlyphRec {
    /// `w` > 0.5 anchors in data space. `w` < −0.5 rotates screen text by `z`
    /// radians, clockwise with y down. Other screen text with `z` > 0.5 runs up the axis.
    anchor: [f32; 4],
    offset: [f32; 2],
    size: [f32; 2],
    uv: [f32; 4],
    color: [f32; 4],
}

/// One point series in a panel. A timed run is sorted by [`PointRec::time`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct PointRun {
    pub start: u32,
    pub count: u32,
    pub timed: bool,
    /// Samples for a density or contour. Playback reads them and does not draw them.
    #[serde(default)]
    pub source: bool,
}

/// A density or contour counted from a timed point run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct CloudBatch {
    pub start: u32,
    pub count: u32,
    pub x0: f32,
    pub x1: f32,
    pub y0: f32,
    pub y1: f32,
    pub cols: u32,
    pub rows: u32,
    pub style: CloudStyle,
    #[serde(default)]
    pub cutoff: f32,
    pub heatmap: Option<u32>,
    pub ramp: u8,
    pub color: [f32; 4],
    pub lo: f32,
    pub hi: f32,
    pub fill: [f32; 4],
    pub line: [f32; 4],
    pub thickness: f32,
    pub id: u32,
}

struct LiveCloud {
    panel: usize,
    quads: Vec<QuadRec>,
    lines: Vec<LineRec>,
    dose: bool,
    /// The slice crosshair. Its quad is the ramp zero behind the volume, and
    /// its lines run to the fitted window rather than the volume edge.
    crosshair: bool,
}

/// One line series. A monotonic stroke is sorted by x, so a playhead is one slice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct LineRun {
    pub start: u32,
    pub count: u32,
    pub monotonic: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct PanelBatch {
    pub line_start: u32,
    pub line_count: u32,
    pub point_start: u32,
    pub point_count: u32,
    pub quad_start: u32,
    pub quad_count: u32,
    /// `(quad index, heatmap texture)` for each heatmap in the panel.
    pub heats: Vec<(u32, usize)>,
    /// Empty means the whole point range is untimed. A payload from this crate
    /// always fills it when the panel has points.
    #[serde(default)]
    pub point_runs: Vec<PointRun>,
    /// Empty means draw `line_start..line_count` whole. A payload from this crate
    /// always fills it when the panel has lines.
    #[serde(default)]
    pub line_runs: Vec<LineRun>,
    /// Timed clouds whose picture is a heatmap or contour of the visible window.
    #[serde(default)]
    pub clouds: Vec<CloudBatch>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Marks {
    pub lines: Vec<LineRec>,
    pub points: Vec<PointRec>,
    pub quads: Vec<QuadRec>,
    // Pixel buffers are shareable — a Decoded clone per dose cell copies
    // the Arc, and the ramp repaint copy-on-writes through make_mut.
    pub heatmaps: Vec<Arc<Vec<u8>>>,
    pub heatmap_size: Vec<(u32, u32)>,
    pub panels: Vec<PanelBatch>,
}

struct Cell {
    cell: PlotRect,
    plot: PlotRect,
    panel: usize,
}

struct HeatGpu {
    group: wgpu::BindGroup,
    /// Playback replaces density pixels through this texture.
    texture: wgpu::Texture,
}

struct GpuMarks {
    lines: wgpu::Buffer,
    points: wgpu::Buffer,
    quads: wgpu::Buffer,
    heats: Vec<HeatGpu>,
}

#[cfg(not(target_arch = "wasm32"))]
struct Offscreen {
    width: u32,
    height: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

pub(crate) const LINE_STRIDE: u64 = 64;
/// Uniform struct bytes. The dynamic offset is still 256.
const UNIFORM_BYTES: usize = 240;
/// Vispy turntable home: azimuth 30°, elevation 25°, 45° vertical field of view.
const HOME_AZIMUTH: f32 = 30.0 * std::f32::consts::PI / 180.0;
const HOME_ELEVATION: f32 = 25.0 * std::f32::consts::PI / 180.0;

/// Azimuth 0 looks along +Y. Gantry 90° and 270° lay the beam on that axis.
/// A pure side view flattens the cube, so this keeps the vispy 30° corner and
/// aims it across the beam: depth runs left to right, and lattice Y is up at 90°.
fn opening_azimuth(gantry_deg: f32) -> f32 {
    let s = gantry_deg.to_radians().sin();
    if s > 0.5 {
        std::f32::consts::FRAC_PI_2 - HOME_AZIMUTH
    } else if s < -0.5 {
        -std::f32::consts::FRAC_PI_2 + HOME_AZIMUTH
    } else {
        HOME_AZIMUTH
    }
}

/// Shared orientation for the volume turntable and orbit scatter plots.
/// Panning stays camera-specific: the volume pans a world-space look-at while
/// scatter pans its orthographic picture in screen pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
struct TurntablePose {
    azimuth: f32,
    elevation: f32,
    zoom: f32,
}

impl TurntablePose {
    fn home() -> Self {
        Self {
            azimuth: HOME_AZIMUTH,
            elevation: HOME_ELEVATION,
            zoom: 1.0,
        }
    }

    fn opening(gantry_deg: f32) -> Self {
        Self {
            azimuth: opening_azimuth(gantry_deg),
            ..Self::home()
        }
    }

    fn turn(&mut self, dx: f32, dy: f32) {
        let step = 0.5_f32.to_radians();
        self.azimuth -= dx * step;
        self.elevation = (self.elevation + dy * step)
            .clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
    }

    fn zoom_drag(&mut self, dy: f32) {
        self.zoom = (self.zoom * 1.007_f32.powf(dy)).clamp(0.2, 8.0);
    }

    fn zoom_wheel(&mut self, wheel: f32) {
        self.zoom = (self.zoom * (wheel * 0.0015).exp()).clamp(0.2, 8.0);
    }
}

fn orbit_half(lo: f32, hi: f32) -> (f32, f32) {
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 0.5);
    }
    let mid = lo.midpoint(hi);
    let half = (mid - lo).abs().max((hi - mid).abs());
    (
        mid,
        if half.is_finite() && half > 1e-12 {
            half
        } else {
            0.5
        },
    )
}

/// Orthographic turntable for one orbit scatter, in the same matrix slot the
/// 2D camera uses. X/Y/Z are normalized independently because the third axis
/// usually carries a different unit.
fn orbit_matrix(
    panel: &Panel,
    plot: &PlotRect,
    width: f32,
    height: f32,
    pose: TurntablePose,
    pan: [f32; 2],
) -> [f32; 16] {
    let (xc, xh) = orbit_half(panel.xmin, panel.xmax);
    let (yc, yh) = orbit_half(panel.ymin, panel.ymax);
    let (zc, mut zh) = orbit_half(panel.zmin, panel.zmax);
    if panel.zmin > panel.zmax {
        zh = -zh;
    }
    let (right, up) = turntable_axes(pose.azimuth, pose.elevation);
    let mut reach_x = 0.0f32;
    let mut reach_y = 0.0f32;
    for x in [-1.0, 1.0] {
        for y in [-1.0, 1.0] {
            for z in [-1.0, 1.0] {
                reach_x = reach_x.max((right[0] * x + right[1] * y + right[2] * z).abs());
                reach_y = reach_y.max((up[0] * x + up[1] * y + up[2] * z).abs());
            }
        }
    }
    let scale = (plot.w.max(1.0) / (2.0 * reach_x.max(1e-3)))
        .min(plot.h.max(1.0) / (2.0 * reach_y.max(1e-3)))
        * 0.84
        / pose.zoom.max(0.05);
    let width = width.max(1.0);
    let height = height.max(1.0);
    let sx = scale * 2.0 / width;
    let sy = scale * 2.0 / height;
    let tx = 2.0 * (plot.x + plot.w * 0.5 + pan[0]) / width - 1.0;
    let ty = 1.0 - 2.0 * (plot.y + plot.h * 0.5 + pan[1]) / height;
    let mut out = [0.0f32; 16];
    out[0] = sx * right[0] / xh;
    out[4] = sx * right[1] / yh;
    out[8] = sx * right[2] / zh;
    out[12] = tx - sx * (right[0] * xc / xh + right[1] * yc / yh + right[2] * zc / zh);
    out[1] = sy * up[0] / xh;
    out[5] = sy * up[1] / yh;
    out[9] = sy * up[2] / zh;
    out[13] = ty - sy * (up[0] * xc / xh + up[1] * yc / yh + up[2] * zc / zh);
    out[15] = 1.0;
    out
}

fn opening_pose(plot: &Plot, gantry_deg: f32) -> bool {
    (plot.volume_orbit.azimuth - opening_azimuth(gantry_deg)).abs() < 1.0e-4
        && (plot.volume_orbit.elevation - HOME_ELEVATION).abs() < 1.0e-4
        && (plot.volume_orbit.zoom - 1.0).abs() < 1.0e-4
        && plot.pan.iter().all(|axis| axis.abs() < 1.0e-4)
        && (plot.fov - scan_kit_core::FOV_Y).abs() < 1.0e-4
}
const ORBIT_STEP: f32 = 15.0 * std::f32::consts::PI / 180.0;
pub(crate) const POINT_STRIDE: u64 = 48;
pub(crate) const QUAD_STRIDE: u64 = 64;
/// Cells across one axis of the panel range. Samples in one cell upload once.
const POINT_CELLS: u32 = 4096;
const GLYPH_STRIDE: u64 = 64;

/// Canvas and offscreen sides are clamped to this range in device pixels.
pub(crate) const MIN_SIDE: u32 = 16;
pub(crate) const MAX_SIDE: u32 = 8192;

struct VolumeDraw {
    group: wgpu::BindGroup,
    origin: [f32; 3],
    spacing: [f32; 3],
    line_scale: f32,
    shape: [f32; 3],
}

pub struct Plot {
    /// Panel titles, ranges, and category labels. Series live in `marks`.
    panels: Vec<Panel>,
    columns: u32,
    weights: Vec<f32>,
    row_weights: Vec<f32>,
    row_splits: Vec<f32>,
    side: u32,
    /// Gap under the pointer while a divider is dragged. Cleared when the button lifts.
    split_grab: Option<SplitGrab>,
    pan_panel: Option<usize>,
    orbit_panel: Option<usize>,
    scatter_orbit: TurntablePose,
    /// Screen-pixel translation of an orbit scatter.
    scatter_pan: [f32; 2],
    /// Gap hit-test already ran for the current drag.
    split_probed: bool,
    /// Uploaded dose grid. Paging and orbit sample it; they do not replace it.
    dose: Option<crate::dose::DoseGrid>,
    /// Atlas heatmap that holds the dose slices and the ramp row.
    dose_atlas: Option<usize>,
    /// The ramp row changed after the atlas texture was uploaded.
    ramp_dirty: bool,
    cursor: [usize; 3],
    volume_orbit: TurntablePose,
    /// Radians. Zero is orthographic, matching vispy `fov == 0`.
    fov: f32,
    /// Last perspective field of view, restored by the ortho toggle.
    persp_fov: f32,
    /// Shift-drag look-at offset, millimetres.
    pan: [f32; 3],
    /// Float dose and dilated bricks for the 3D march. Absent until the first draw.
    volume_draw: Option<VolumeDraw>,
    // Dose-plane guide ranges captured after a spliced line buffer is whole.
    pending_guides: Vec<(usize, usize, usize)>,
    // A deterministic volume-upload failure message — retrying allocates the
    // same too-large textures every frame.
    volume_failed: Option<String>,
    turns: Vec<u8>,
    /// Field outlines in slice millimetres. Drawn on the film, so they track the picture.
    guides: Vec<Vec<LineRec>>,
    integral: Vec<bool>,
    profile_integral: Vec<bool>,
    /// Y window to restore when a profile leaves its integral.
    profile_window: Vec<Option<(f32, f32)>>,
    /// Increments only when the volume atlas is built.
    atlas_stamp: u32,
    cameras: Vec<Camera>,
    home: Vec<Camera>,
    background: [f32; 4],
    foreground: [f32; 4],
    marks: Marks,
    /// Packed line, point, and quad bytes from the payload. Taken on upload.
    pub(crate) encoded: Option<crate::payload::EncodedMarks>,
    /// Heat textures reused when the next payload has the same pixels.
    kept_heats: Option<Vec<HeatGpu>>,
    /// Trace lines already on the GPU. A later payload can replace the tail.
    kept_line_buf: Option<wgpu::Buffer>,
    line_token: u64,
    reuse_lines: bool,
    line_prefix: u32,
    /// Playhead window for timed points. `None` draws every sample.
    time_window: Option<(f32, f32)>,
    /// Contour fills and isolines for the current playhead. Rebuilt from the point buffer.
    live: Vec<LiveCloud>,
    gpu: Option<GpuMarks>,
    frame_buf: Option<wgpu::Buffer>,
    text_buf: Option<wgpu::Buffer>,
    /// Screen-space color axis. Drawn with the labels, outside the plot scissor.
    color_buf: Option<wgpu::Buffer>,
    cloud_quads: Option<wgpu::Buffer>,
    cloud_lines: Option<wgpu::Buffer>,
    heat_revision: u32,
    heat_uploaded: u32,
    uniform_buf: Option<wgpu::Buffer>,
    uniform_groups: Vec<wgpu::BindGroup>,
    mark_uploads: u32,
    size: (u32, u32),
    /// Toolbar band above a dose cell, in framebuffer pixels. Zero leaves the title gutter alone.
    chrome: f32,
    /// One panel fills the canvas. The shell owns the grid and the toolbar.
    solo: Option<usize>,
    #[cfg(not(target_arch = "wasm32"))]
    offscreen: Option<Offscreen>,
    #[cfg(not(target_arch = "wasm32"))]
    stage: Option<wgpu::Buffer>,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn render_plot(
    scene: &PlotScene,
    width: u32,
    height: u32,
    background: [f32; 4],
    foreground: [f32; 4],
) -> Result<Vec<u8>, String> {
    if scene.panels.is_empty() {
        return Ok(Vec::new());
    }
    Plot::new(scene, background, foreground)
        .draw(width, height, &PlotInput::default())
        .map(|frame| frame.rgba)
}

impl Plot {
    pub(crate) fn from_parts(
        panels: Vec<Panel>,
        columns: u32,
        weights: Vec<f32>,
        row_weights: Vec<f32>,
        row_splits: Vec<f32>,
        side: u32,
        marks: Marks,
        background: [f32; 4],
        foreground: [f32; 4],
    ) -> Self {
        let cameras = panels
            .iter()
            .map(|panel| Camera::new(panel.xmin, panel.xmax, panel.ymin, panel.ymax))
            .collect::<Vec<_>>();
        let panel_count = panels.len();
        let mut plot = Self {
            marks,
            encoded: None,
            kept_heats: None,
            kept_line_buf: None,
            line_token: 0,
            reuse_lines: false,
            line_prefix: 0,
            time_window: None,
            live: Vec::new(),
            panels,
            columns,
            weights,
            row_weights,
            row_splits,
            side,
            split_grab: None,
            pan_panel: None,
            orbit_panel: None,
            scatter_orbit: TurntablePose::home(),
            scatter_pan: [0.0; 2],
            split_probed: false,
            dose: None,
            dose_atlas: None,
            ramp_dirty: false,
            cursor: [0, 0, 0],
            volume_orbit: TurntablePose::home(),
            fov: scan_kit_core::FOV_Y,
            persp_fov: scan_kit_core::FOV_Y,
            pan: [0.0; 3],
            volume_draw: None,
            pending_guides: Vec::new(),
            volume_failed: None,
            turns: vec![0; panel_count],
            guides: vec![Vec::new(); panel_count],
            integral: vec![false; panel_count],
            profile_integral: vec![false; panel_count],
            profile_window: vec![None; panel_count],
            atlas_stamp: 0,
            home: cameras.clone(),
            cameras,
            background,
            foreground,
            gpu: None,
            frame_buf: None,
            text_buf: None,
            color_buf: None,
            cloud_quads: None,
            cloud_lines: None,
            heat_revision: 0,
            heat_uploaded: 0,
            uniform_buf: None,
            uniform_groups: Vec::new(),
            mark_uploads: 0,
            size: (0, 0),
            chrome: 0.0,
            solo: None,
            #[cfg(not(target_arch = "wasm32"))]
            offscreen: None,
            #[cfg(not(target_arch = "wasm32"))]
            stage: None,
        };
        plot.rebuild_live();
        plot
    }

    pub fn new(scene: &PlotScene, background: [f32; 4], foreground: [f32; 4]) -> Self {
        let mut plot = Self::from_parts(
            header_panels(&scene.panels),
            scene.columns,
            scene.column_weights.clone(),
            scene.row_weights.clone(),
            scene.row_splits.clone(),
            scene.side,
            build_marks(&scene.panels),
            background,
            foreground,
        );
        plot.attach_volume(scene.volume.clone(), None);
        plot
    }

    pub(crate) fn attach_volume(
        &mut self,
        mark: scan_kit_core::VolumeMark,
        scan: Option<scan_kit_core::VolumeScan>,
    ) {
        if let Some(parts) = dose_parts(mark, scan) {
            self.attach_parts(parts);
        }
    }

    pub(crate) fn attach_parts(&mut self, parts: DoseParts) {
        // Uploaded marks/index tables describe the pre-attach buffers.
        self.gpu = None;
        self.kept_heats = None;
        self.kept_line_buf = None;
        let DoseParts {
            grid,
            atlas: pixels,
            atlas_size: (cols, rows),
        } = parts;
        let atlas = self.marks.heatmaps.len();
        self.marks.heatmaps.push(pixels);
        self.marks.heatmap_size.push((cols, rows));
        self.cursor = grid.peak_at;
        self.guides = vec![Vec::new(); self.panels.len()];
        self.pending_guides.clear();
        for index in 0..self.panels.len() {
            let title = self.panels[index].title.clone();
            if dose_plane(&title).is_some_and(|plane| plane < 3) {
                let start = self.marks.panels[index].line_start as usize;
                let count = self.marks.panels[index].line_count as usize;
                if self.reuse_lines {
                    // marks.lines holds only the decoded suffix — the batch
                    // indices address the full buffer the splice restores.
                    self.pending_guides.push((index, start, count));
                } else {
                    self.guides[index] = self
                        .marks
                        .lines
                        .get(start..start + count)
                        .map(<[LineRec]>::to_vec)
                        .unwrap_or_default();
                }
                self.marks.panels[index].line_count = 0;
                self.marks.panels[index].line_runs.clear();
            }
            if dose_plane(&title).is_some() {
                let quad_index = self.marks.panels[index].heats.last().map(|slot| slot.0);
                if let Some(quad_index) = quad_index {
                    if let Some(quad) = self.marks.quads.get_mut(quad_index as usize) {
                        quad.heat = 2.0;
                        quad.heatmap = Some(atlas);
                    }
                    if let Some(slot) = self.marks.panels[index].heats.last_mut() {
                        slot.1 = atlas;
                    }
                }
            }
            if profile_kind(&title).is_some() {
                self.marks.panels[index].line_count = 0;
                self.marks.panels[index].line_runs.clear();
            }
        }
        self.volume_orbit.azimuth = opening_azimuth(grid.gantry);
        self.dose = Some(grid);
        self.dose_atlas = Some(atlas);
        self.ramp_dirty = false;
        self.volume_draw = None;
        self.volume_failed = None;
        self.atlas_stamp = self.atlas_stamp.wrapping_add(1);
        self.heat_revision = self.heat_revision.wrapping_add(1);
        if let Some(encoded) = self.encoded.as_mut() {
            encoded.quads = encode_quads(&self.marks.quads);
        }
        self.refresh_dose_overlay();
    }
}

/// The dose grid and its slice atlas, built once from a payload.
#[derive(Clone)]
pub(crate) struct DoseParts {
    grid: crate::dose::DoseGrid,
    atlas: Arc<Vec<u8>>,
    atlas_size: (u32, u32),
}

pub(crate) fn dose_parts(
    mark: scan_kit_core::VolumeMark,
    scan: Option<scan_kit_core::VolumeScan>,
) -> Option<DoseParts> {
    let spacing = mark.axes();
    let mut grid = crate::dose::grid_from(
        mark.values,
        mark.ct,
        mark.labels,
        mark.shape,
        mark.origin,
        spacing,
        mark.ramp,
        mark.lo,
        mark.hi,
        if mark.gain == 0.0 { 1.0 } else { mark.gain },
        if mark.opacity == 0.0 {
            1.0
        } else {
            mark.opacity
        },
        mark.mode,
        mark.filter,
        scan,
    )?;
    grid.gantry = mark.gantry;
    grid.unit = mark.unit;
    grid.show_phantom = mark.show_phantom;
    grid.show_field = true;
    grid.field = mark.field;
    grid.session_colors = mark.session_colors;
    grid.session_focus = mark.session_focus as usize;
    grid.sessions = mark.sessions.into_iter().map(session_volume).collect();
    grid.companions = mark.companions.into_iter().map(session_volume).collect();
    grid.plans = mark.plans.into_iter().map(session_volume).collect();
    crate::dose::remember_window(&mut grid, mark.base_lo, mark.base_hi);
    let (atlas, cols, rows) = crate::dose::atlas_bytes(&grid);
    Some(DoseParts {
        grid,
        atlas: Arc::new(atlas),
        atlas_size: (cols, rows),
    })
}

impl Plot {
    fn integrate_scale(&self, panel: usize, aspect: f32) -> f32 {
        let Some(grid) = &self.dose else {
            return 0.0;
        };
        let Some(plane) = self
            .panels
            .get(panel)
            .and_then(|item| dose_plane(&item.title))
        else {
            return 0.0;
        };
        if plane != 3 || grid.mode != 0 {
            return 0.0;
        }
        scan_kit_core::view_ray_scale(
            &grid.volume,
            grid.bricks.as_slice(),
            grid.brick_shape,
            self.volume_orbit.azimuth,
            self.volume_orbit.elevation,
            self.volume_orbit.zoom,
            aspect,
            grid.filter,
            self.fov,
            self.pan,
            grid.gantry,
            grid.peak_at,
        )
    }

    fn dose_uniform(&self, panel: usize, aspect: f32, viewed: f32) -> [[f32; 4]; 10] {
        let Some(grid) = &self.dose else {
            return [[0.0; 4]; 10];
        };
        let Some(plane) = self
            .panels
            .get(panel)
            .and_then(|item| dose_plane(&item.title))
        else {
            return [[0.0; 4]; 10];
        };
        let [nx, ny, nz] = grid.atlas_shape;
        let (origin, march_voxel, axis_line) = self
            .volume_draw
            .as_ref()
            .map(|draw| (draw.origin, draw.spacing[0], draw.line_scale))
            .unwrap_or((grid.volume.origin, grid.volume.spacing[0], grid.line_scale));
        let march_shape = self.volume_draw.as_ref().map(|draw| draw.shape).unwrap_or([
            grid.volume.shape[0] as f32,
            grid.volume.shape[1] as f32,
            grid.volume.shape[2] as f32,
        ]);
        // dose0.y is an index in the uploaded lattice. The atlas index stays in
        // dose6.x for CT, which can be coarser than the deposited voxels.
        let (second, third, integral, atlas_slice, ct_on) = if plane == 3 {
            (
                self.volume_orbit.azimuth,
                self.volume_orbit.elevation,
                0.0,
                0.0,
                0.0,
            )
        } else {
            let (full, full_n, atlas_n, shown, axis) = match plane {
                1 => (self.cursor[1], grid.volume.shape[1], ny, march_shape[1], 1),
                2 => (self.cursor[0], grid.volume.shape[0], nx, march_shape[0], 0),
                _ => (self.cursor[2], grid.volume.shape[2], nz, march_shape[2], 2),
            };
            let shown_n = shown.round().max(0.0) as usize;
            let lattice = if shown_n == full_n || shown_n == 0 {
                full as f32
            } else {
                // Source voxel lives in pooled cell full/factor. The factor
                // is the pooled-to-source spacing ratio - div_ceil(shown) is
                // off by one when it does not divide the source dimension.
                let spacing = self
                    .volume_draw
                    .as_ref()
                    .map(|draw| draw.spacing)
                    .unwrap_or(grid.volume.spacing);
                let factor = (spacing[axis] / grid.volume.spacing[axis]).round().max(1.0) as usize;
                (full / factor).min(shown_n - 1) as f32
            };
            let atlas_slice = if full_n == atlas_n {
                full as f32
            } else {
                full as f32 * atlas_n as f32 / full_n.max(1) as f32
            };
            let on = self.integral.get(panel).copied().unwrap_or(false);
            (
                lattice,
                self.turns.get(panel).copied().unwrap_or(0) as f32,
                if on { 1.0 } else { 0.0 },
                atlas_slice,
                if grid.ct.is_empty() { 0.0 } else { 1.0 },
            )
        };
        let integral_peak = if integral > 0.0 {
            crate::dose::integral_peak(grid, plane)
        } else {
            grid.peak
        };
        let (lo, hi) = if integral > 0.0 {
            crate::dose::integral_limits(grid, plane)
        } else if grid.hi > grid.lo {
            (grid.lo, grid.hi)
        } else {
            (0.0, grid.peak)
        };
        // Integrate colors against the brightest ray in this view: Python's auto window.
        let line = if plane == 3 && grid.mode == 0 {
            viewed
        } else {
            axis_line
        };
        let typical = lo.abs().max(hi.abs()).max(1e-6);
        let [full_nx, full_ny, full_nz] = grid.volume.shape;
        let dose6 = if plane == 3 {
            let sides = axis_sides(&grid.volume, dose_ray(self, grid, aspect));
            [
                full_nx as f32 * grid.volume.spacing[0],
                full_ny as f32 * grid.volume.spacing[1],
                full_nz as f32 * grid.volume.spacing[2],
                (sides[0] + sides[1] * 2 + sides[2] * 4) as f32,
            ]
        } else if integral > 0.0 {
            match plane {
                1 => [full_nx as f32, full_nz as f32, full_ny as f32, 0.0],
                2 => [
                    full_ny as f32,
                    full_nz as f32,
                    (full_ny + full_nz) as f32,
                    0.0,
                ],
                _ => [full_nx as f32, full_ny as f32, 0.0, 0.0],
            }
        } else {
            [atlas_slice, 0.0, 0.0, ct_on]
        };
        let field_on = if plane == 3
            && grid.show_field
            && grid.field[1] > grid.field[0]
            && grid.field[3] > grid.field[2]
            && grid.field[5] > grid.field[4]
        {
            1.0
        } else {
            0.0
        };
        let phantom_on = if plane == 3 && grid.show_phantom {
            1.0
        } else {
            0.0
        };
        [
            [plane as f32, second, third, integral],
            [nx as f32, ny as f32, nz as f32, grid.span],
            [lo, hi, grid.gain, grid.opacity],
            [
                grid.mode as f32,
                grid.filter as f32,
                grid.volume.spacing[0],
                if plane == 3 {
                    grid.gantry
                } else {
                    integral_peak
                },
            ],
            [origin[0], origin[1], origin[2], self.volume_orbit.zoom],
            [aspect, line, typical, march_voxel],
            dose6,
            [self.pan[0], self.pan[1], self.pan[2], self.fov],
            [grid.field[0], grid.field[2], grid.field[4], field_on],
            [grid.field[1], grid.field[3], grid.field[5], phantom_on],
        ]
    }

    fn refresh_dose_overlay(&mut self) {
        self.live.retain(|cloud| !cloud.dose);
        if self.dose.is_none() {
            return;
        }
        let cursor = self.cursor;
        let profile_integral = self.profile_integral.clone();
        let foreground = self.foreground;
        let described: Vec<(usize, String, f32, f32, f32, f32)> = self
            .panels
            .iter()
            .enumerate()
            .map(|(index, panel)| {
                (
                    index,
                    panel.title.clone(),
                    panel.xmin,
                    panel.xmax,
                    panel.ymin,
                    panel.ymax,
                )
            })
            .collect();
        let Some(grid) = self.dose.as_ref() else {
            return;
        };
        let mut extra = Vec::new();
        for (index, title, xmin, xmax, ymin, ymax) in described {
            if let Some(kind) = profile_kind(&title) {
                let lines = profile_lines(
                    grid,
                    kind,
                    cursor,
                    profile_integral.get(index).copied().unwrap_or(false),
                    foreground,
                );
                extra.push(LiveCloud {
                    panel: index,
                    quads: Vec::new(),
                    lines,
                    dose: true,
                    crosshair: false,
                });
            }
            if let Some(plane) = dose_plane(&title) {
                if plane < 3 {
                    let turns = self.turns.get(index).copied().unwrap_or(0);
                    let bounds = [xmin, xmax, ymin, ymax];
                    extra.push(LiveCloud {
                        panel: index,
                        quads: Vec::new(),
                        lines: crosshair_lines(grid, plane, cursor, bounds, turns, foreground),
                        dose: true,
                        crosshair: true,
                    });
                    let mut lines = Vec::new();
                    for (id, a, b) in
                        crate::dose::outlines(grid, plane, cursor_index(plane, cursor))
                    {
                        let a = crate::dose::display_mm(a[0], a[1], bounds, turns);
                        let b = crate::dose::display_mm(b[0], b[1], bounds, turns);
                        lines.push(LineRec {
                            a: [a[0], a[1], 0.0],
                            b: [b[0], b[1], 0.0],
                            color: structure_color(id),
                            thickness: 1.5,
                            id: 0,
                            pattern: LINE_SOLID,
                            phase: 0.0,
                        });
                    }
                    if !lines.is_empty() {
                        extra.push(LiveCloud {
                            panel: index,
                            quads: Vec::new(),
                            lines,
                            dose: true,
                            crosshair: false,
                        });
                    }
                    let mut lines = Vec::new();
                    for line in self.guides.get(index).into_iter().flatten() {
                        let a = crate::dose::display_mm(line.a[0], line.a[1], bounds, turns);
                        let b = crate::dose::display_mm(line.b[0], line.b[1], bounds, turns);
                        lines.push(LineRec {
                            a: [a[0], a[1], 0.0],
                            b: [b[0], b[1], 0.0],
                            color: line.color,
                            thickness: line.thickness,
                            id: line.id,
                            pattern: LINE_SOLID,
                            phase: 0.0,
                        });
                    }
                    if !lines.is_empty() {
                        extra.push(LiveCloud {
                            panel: index,
                            quads: Vec::new(),
                            lines,
                            dose: true,
                            crosshair: false,
                        });
                    }
                    let lines = if grid.show_field {
                        field_lines(grid.field, plane, bounds, turns)
                    } else {
                        Vec::new()
                    };
                    if !lines.is_empty() {
                        extra.push(LiveCloud {
                            panel: index,
                            quads: Vec::new(),
                            lines,
                            dose: true,
                            crosshair: false,
                        });
                    }
                }
            }
        }
        self.live.extend(extra);
    }

    /// Pixel frames of the panel grid, for the cell pickers.
    pub fn frames_json(&self, width: u32, height: u32) -> String {
        let layout = self.layout(width.max(1), height.max(1));
        let frames: Vec<serde_json::Value> = layout
            .iter()
            .map(|cell| {
                serde_json::json!({
                    "x": cell.cell.x,
                    "y": cell.cell.y,
                    "w": cell.cell.w,
                    "h": cell.cell.h,
                    "plotX": cell.plot.x,
                    "plotY": cell.plot.y,
                    "plotW": cell.plot.w,
                    "plotH": cell.plot.h,
                })
            })
            .collect();
        serde_json::Value::Array(frames).to_string()
    }

    /// Local slice tools. `rotate` and `integral` stay on this plot.
    pub fn dose_action(&mut self, panel: usize, action: &str) {
        if self.dose.is_none() || panel >= self.panels.len() {
            return;
        }
        match action {
            "rotate" => {
                if let Some(turns) = self.turns.get_mut(panel) {
                    *turns = turns.wrapping_add(1) % 4;
                }
            }
            "integral" => {
                if dose_plane(&self.panels[panel].title).is_some_and(|plane| plane < 3) {
                    if let Some(flag) = self.integral.get_mut(panel) {
                        *flag = !*flag;
                    }
                } else if profile_kind(&self.panels[panel].title).is_some() {
                    let turning_on = !self.profile_integral.get(panel).copied().unwrap_or(false);
                    if turning_on {
                        if let Some(camera) = self.cameras.get(panel) {
                            if let Some(slot) = self.profile_window.get_mut(panel) {
                                *slot = Some((camera.ymin, camera.ymax));
                            }
                        }
                    }
                    if let Some(flag) = self.profile_integral.get_mut(panel) {
                        *flag = turning_on;
                    }
                    if turning_on {
                        self.fit_integral_profile(panel);
                    } else {
                        // A reload keeps the flag and refits y, but the saved slice
                        // window belongs to the previous lattice. Fall back to this
                        // plot's slice fit so the Gy curve is back in frame.
                        let home = self
                            .home
                            .get(panel)
                            .map(|camera| (camera.ymin, camera.ymax));
                        let saved = self
                            .profile_window
                            .get_mut(panel)
                            .and_then(|slot| slot.take());
                        if let Some(camera) = self.cameras.get_mut(panel) {
                            if let Some((ymin, ymax)) = saved.or(home) {
                                camera.ymin = ymin;
                                camera.ymax = ymax;
                            }
                        }
                        self.mark_profile_unit(panel, false);
                    }
                }
            }
            _ => return,
        }
        self.refresh_dose_overlay();
    }

    /// Swap a profile cell between depth and lateral on the cube already loaded.
    /// The same choice leaves a zoom alone. DVH and gamma stay with the host.
    pub fn set_line(&mut self, panel: usize, label: &str) -> bool {
        if self.dose.is_none() || panel >= self.panels.len() {
            return false;
        }
        let Some(kind) = profile_kind(label) else {
            return false;
        };
        if profile_kind(&self.panels[panel].title) == Some(kind) {
            return true;
        }
        let (title, x_label) = if kind == 0 {
            ("Depth Dose", "Depth from the grid edge (mm)")
        } else {
            ("Lateral Profile", "Across the beam from the crosshair (mm)")
        };
        let y_label = profile_quantity(self, panel);
        {
            let item = &mut self.panels[panel];
            item.title = title.into();
            item.x_label = x_label.into();
            item.y_label = y_label;
        }
        if let Some(batch) = self.marks.panels.get_mut(panel) {
            batch.line_count = 0;
            batch.point_count = 0;
            batch.quad_count = 0;
            batch.heats.clear();
            batch.line_runs.clear();
            batch.point_runs.clear();
            batch.clouds.clear();
        }
        if let Some(slot) = self.profile_window.get_mut(panel) {
            *slot = None;
        }
        self.refresh_dose_overlay();
        let (xmin, xmax, ymin, ymax) = profile_span(self, panel);
        if let Some(item) = self.panels.get_mut(panel) {
            item.xmin = xmin;
            item.xmax = xmax;
            item.ymin = ymin;
            item.ymax = ymax;
        }
        let camera = Camera::new(xmin, xmax, ymin, ymax);
        if let Some(slot) = self.cameras.get_mut(panel) {
            *slot = camera;
        }
        if let Some(slot) = self.home.get_mut(panel) {
            *slot = camera;
        }
        if self.profile_integral.get(panel).copied().unwrap_or(false) {
            self.fit_integral_profile(panel);
        }
        true
    }

    /// The integral is Gy·mm² (or the quantity times mm²). Fit y to every row of
    /// that projection so paging cannot push the curve out of the frame.
    fn fit_integral_profile(&mut self, panel: usize) {
        let Some(kind) = self
            .panels
            .get(panel)
            .and_then(|item| profile_kind(&item.title))
        else {
            return;
        };
        let Some(grid) = self.dose.as_ref() else {
            return;
        };
        let (ymin, ymax) = integral_profile_axis(grid, kind);
        if let Some(camera) = self.cameras.get_mut(panel) {
            camera.ymin = ymin;
            camera.ymax = ymax;
        }
        self.mark_profile_unit(panel, true);
    }

    fn mark_profile_unit(&mut self, panel: usize, on: bool) {
        let Some(label) = self.panels.get_mut(panel).map(|item| &mut item.y_label) else {
            return;
        };
        const SUFFIX: &str = "·mm²";
        if on {
            if !label.ends_with(SUFFIX) {
                label.push_str(SUFFIX);
            }
        } else if let Some(base) = label.strip_suffix(SUFFIX) {
            *label = base.to_string();
        }
    }

    /// Blender numpad orbit for whichever turntable is present. Number-row keys
    /// match vispy's emulate-numpad. The public name stays `dose_key` for the
    /// existing wasm/desktop API.
    pub fn dose_key(&mut self, key: &str, ctrl: bool) -> bool {
        let shows_turntable = match self.solo {
            Some(panel) => self
                .panels
                .get(panel)
                .is_some_and(|item| dose_plane(&item.title) == Some(3)),
            None => self
                .panels
                .iter()
                .any(|panel| dose_plane(&panel.title) == Some(3)),
        };
        if self.dose.is_some() && shows_turntable {
            let Some((azimuth, elevation, fov, persp)) = blender_step(
                self.volume_orbit.azimuth,
                self.volume_orbit.elevation,
                self.fov,
                self.persp_fov,
                key,
                ctrl,
            ) else {
                return false;
            };
            self.volume_orbit.azimuth = azimuth;
            self.volume_orbit.elevation = elevation;
            self.fov = fov;
            self.persp_fov = persp;
            return true;
        }
        let shows_scatter = match self.solo {
            Some(panel) => self.panels.get(panel).is_some_and(|item| item.orbit),
            None => self.panels.iter().any(|panel| panel.orbit),
        };
        if !shows_scatter {
            return false;
        }
        let Some(pose) = turntable_step(self.scatter_orbit, key, ctrl) else {
            return false;
        };
        self.scatter_orbit = pose;
        true
    }

    fn pan_volume(&mut self, cell: &Cell, dx: f32, dy: f32) {
        let Some(grid) = self.dose.as_ref() else {
            return;
        };
        let lattice = grid.volume.extent();
        let extent = scan_kit_core::gantry_extent(lattice, grid.gantry);
        let aspect = cell.plot.w / cell.plot.h.max(1.0);
        let fy = scan_kit_core::film_height(extent, aspect, self.volume_orbit.zoom);
        let scale = fy / cell.plot.h.max(1.0);
        let (right, up) = turntable_axes(self.volume_orbit.azimuth, self.volume_orbit.elevation);
        // Screen Y is down. World +up is screen up, so a downward drag moves
        // the look-at along +up and the dose follows the pointer.
        for axis in 0..3 {
            self.pan[axis] -= (right[axis] * dx - up[axis] * dy) * scale;
        }
    }

    #[cfg(test)]
    pub(crate) fn atlas_stamp(&self) -> u32 {
        self.atlas_stamp
    }

    #[cfg(test)]
    fn mark_uploads(&self) -> u32 {
        self.mark_uploads
    }

    #[cfg(test)]
    fn zoom(&mut self, panel: usize, x: f32, y: f32, factor: f32) {
        if let Some(camera) = self.cameras.get_mut(panel) {
            camera.zoom_at(x, y, factor);
        }
    }

    #[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
    pub(crate) fn set_chrome(&mut self, px: f32) {
        self.chrome = px.max(0.0);
    }

    /// Draw one panel across the whole canvas. `None` is the grid.
    #[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
    pub(crate) fn set_solo(&mut self, panel: Option<usize>) {
        // An index past the panel count would render nothing — treat it as
        // no solo rather than a permanently blank canvas.
        self.solo = panel.filter(|index| *index < self.panels.len());
    }

    /// Voxel under the crosshair. Empty when this picture has no dose.
    #[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
    pub(crate) fn dose_cursor(&self) -> Vec<u32> {
        if self.dose.is_none() {
            return Vec::new();
        }
        self.cursor.into_iter().map(|index| index as u32).collect()
    }

    /// Move the crosshair and the profiles that read it. The same voxel is a no-op.
    #[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
    pub(crate) fn set_dose_cursor(&mut self, cursor: [usize; 3]) {
        // Another cell can still hold a different lattice, so its voxel may be
        // outside this one.
        let Some(grid) = self.dose.as_ref() else {
            return;
        };
        let shape = grid.volume.shape;
        let cursor = std::array::from_fn(|axis| cursor[axis].min(shape[axis].saturating_sub(1)));
        if self.cursor == cursor {
            return;
        }
        self.cursor = cursor;
        self.refresh_dose_overlay();
    }

    fn names_the_panel(&self) -> bool {
        self.chrome <= 0.0 && self.solo.is_none()
    }

    /// Window, gain, opacity, ray mode, sample filter, and color scale.
    /// The voxels stay. A ramp change rewrites one texture row.
    #[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
    pub(crate) fn paint(&mut self, spec: &str) -> String {
        if self.dose.is_none() {
            return String::new();
        }
        // A non-object spec is a caller error — applying auto defaults
        // would silently reset the user's window/gain settings.
        let Ok(spec @ serde_json::Value::Object(_)) = serde_json::from_str(spec) else {
            return String::new();
        };
        let text = |key: &str| spec.get(key).and_then(|value| value.as_str()).unwrap_or("");
        let level = spec.get("level").and_then(|value| {
            value
                .as_str()
                .and_then(|text| text.parse().ok())
                .or_else(|| value.as_f64().map(|number| number as f32))
        });
        // Accept the natural JSON bool too — `{"auto": false}` is not a str,
        // so it used to fall into the default-on arm and invert the request.
        let auto = match spec.get("auto") {
            None => true,
            Some(value) => value
                .as_bool()
                .or_else(|| {
                    value
                        .as_str()
                        .map(|text| text.is_empty() || matches!(text, "on" | "On" | "true" | "1"))
                })
                .unwrap_or(true),
        };
        let percent = matches!(text("error"), "percent" | "Percent");
        let (base_lo, base_hi, gamma, difference, ramp_now, opacity_now, unit_now) = {
            let grid = self.dose.as_ref().unwrap();
            (
                grid.base_lo,
                grid.base_hi,
                grid.gamma,
                grid.difference,
                grid.ramp,
                grid.opacity,
                grid.unit.clone(),
            )
        };
        let wash = scan_kit_core::wash_of(scan_kit_core::PaintChoice {
            base_lo,
            base_hi,
            gamma,
            difference,
            scale: text("scale"),
            auto,
            level,
            percent,
            ray: text("ray"),
            sample: text("sample"),
        });
        let session = scan_kit_core::is_session(ramp_now);
        let ramp = if session || text("scale").is_empty() {
            ramp_now
        } else {
            wash.ramp
        };
        let unit = scan_kit_core::painted_unit(&unit_now, wash.mode, gamma);
        let ramp_changed = ramp_now != ramp;
        let opacity_changed = (opacity_now - wash.opacity).abs() > 1.0e-4;
        if let Some(index) = self.dose_atlas {
            if ramp_changed || opacity_changed {
                let size = self.marks.heatmap_size.get(index).copied();
                if let (Some((cols, rows)), Some(pixels)) =
                    (size, self.marks.heatmaps.get_mut(index).map(Arc::make_mut))
                {
                    if ramp_changed && !session {
                        crate::dose::paint_ramp_row(pixels, cols, rows, ramp, wash.opacity);
                    } else {
                        crate::dose::paint_ramp_alpha(pixels, cols, rows, wash.opacity);
                    }
                    if self.gpu.is_some() || self.kept_heats.is_some() {
                        self.ramp_dirty = true;
                    }
                }
            }
        }
        let mut field_changed = false;
        {
            let grid = self.dose.as_mut().unwrap();
            grid.lo = wash.lo;
            grid.hi = wash.hi;
            grid.gain = wash.gain;
            grid.opacity = wash.opacity;
            grid.ramp = ramp;
            grid.mode = wash.mode;
            grid.filter = wash.filter;
            grid.unit = unit;
            if let Some(text) = spec.get("field").and_then(|value| value.as_str()) {
                let show = matches!(text, "on" | "On" | "true" | "1");
                field_changed = grid.show_field != show;
                grid.show_field = show;
            }
        }
        if field_changed {
            self.refresh_dose_overlay();
        }
        wash.level
            .map(scan_kit_core::LevelSpan::json)
            .unwrap_or_default()
    }

    /// Keep a zoomed window when the new panel is the same quantity and its
    /// data range is still close. A different label or a much larger span
    /// starts from the new limits. Extra panels keep their own fit.
    #[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
    pub(crate) fn adopt_view(&mut self, previous: &Plot) {
        self.chrome = previous.chrome;
        self.solo = previous.solo.filter(|index| *index < self.panels.len());
        if self.panels.len() == previous.panels.len()
            && self.row_splits.len() == previous.row_splits.len()
            && !previous.row_splits.is_empty()
        {
            self.row_splits.clone_from(&previous.row_splits);
            if self.row_weights.len() == previous.row_weights.len()
                && !previous.row_weights.is_empty()
            {
                self.row_weights.clone_from(&previous.row_weights);
            }
        }
        if self.dose.is_some()
            && previous.dose.is_some()
            && self.panels.len() == previous.panels.len()
        {
            self.cursor =
                if let (Some(before), Some(after)) = (previous.dose.as_ref(), self.dose.as_ref()) {
                    carried_cursor(
                        previous.cursor,
                        before.volume.origin,
                        before.volume.spacing,
                        before.volume.shape,
                        after.volume.origin,
                        after.volume.spacing,
                        after.volume.shape,
                    )
                } else {
                    previous.cursor
                };
            let next = self.dose.as_ref().map(|grid| grid.gantry).unwrap_or(0.0);
            let prev = previous
                .dose
                .as_ref()
                .map(|grid| grid.gantry)
                .unwrap_or(0.0);
            if (next - prev).abs() > 0.5 && opening_pose(previous, prev) {
                self.volume_orbit = TurntablePose::opening(next);
                self.fov = scan_kit_core::FOV_Y;
                self.persp_fov = scan_kit_core::FOV_Y;
                self.pan = [0.0; 3];
            } else {
                self.volume_orbit = previous.volume_orbit;
                self.fov = previous.fov;
                self.persp_fov = previous.persp_fov;
                self.pan = previous.pan;
            }
            for index in 0..self.panels.len().min(previous.panels.len()) {
                // These flags only make sense for the same view kind — a
                // rotated Axial displaced by 3D must not hand its turn to
                // whatever lands in the slot.
                if dose_plane(&previous.panels[index].title)
                    != dose_plane(&self.panels[index].title)
                {
                    continue;
                }
                if let (Some(at), Some(was)) =
                    (previous.turns.get(index), self.turns.get_mut(index))
                {
                    *was = *at;
                }
                if let (Some(at), Some(was)) =
                    (previous.integral.get(index), self.integral.get_mut(index))
                {
                    *was = *at;
                }
                // profile_integral is only meaningful on a profile panel —
                // copying it onto any other panel would glue the unit suffix
                // onto an axis dose_action("integral") can never clear.
                let same_profile = profile_kind(&previous.panels[index].title).is_some()
                    && profile_kind(&previous.panels[index].title)
                        == profile_kind(&self.panels[index].title);
                if same_profile {
                    if let (Some(at), Some(was)) = (
                        previous.profile_integral.get(index),
                        self.profile_integral.get_mut(index),
                    ) {
                        *was = *at;
                    }
                }
            }
            if previous.profile_window.len() == self.panels.len()
                && previous.home.len() == self.home.len()
            {
                for index in 0..self.panels.len() {
                    if axes_close(previous.home[index], self.home[index]) {
                        self.profile_window[index] = previous.profile_window[index];
                    }
                }
            }
            self.refresh_dose_overlay();
        }
        for index in 0..self.panels.len() {
            if self.profile_integral.get(index).copied().unwrap_or(false) {
                self.mark_profile_unit(index, true);
            }
        }
        if self.panels.iter().any(|panel| panel.orbit)
            && previous.panels.iter().any(|panel| panel.orbit)
        {
            self.scatter_orbit = previous.scatter_orbit;
            self.scatter_pan = previous.scatter_pan;
        }
        let count = self.cameras.len().min(previous.cameras.len());
        for index in 0..count {
            let panel = &self.panels[index];
            let previous_panel = &previous.panels[index];
            if panel.x_label != previous_panel.x_label
                || panel.y_label != previous_panel.y_label
                || dose_plane(&panel.title) != dose_plane(&previous_panel.title)
            {
                continue;
            }
            // A fit the user has not touched tracks the new data, so a session
            // that arrives after the first partial stays on screen. A zoom or
            // pan is kept when the quantity and the span are still close.
            if previous.cameras[index] != previous.home[index]
                && axes_close(previous.home[index], self.home[index])
            {
                self.cameras[index] = previous.cameras[index];
            }
        }
        for index in 0..self.panels.len() {
            if self.profile_integral.get(index).copied().unwrap_or(false) {
                self.fit_integral_profile(index);
            }
        }
    }

    /// Slide time-panel cameras to `[lo, hi]`. Timed points and monotonic time
    /// traces draw the samples inside that window. Density and contour rebin
    /// that same window. `on == false` restores the full traces and every point.
    /// A zoom sticks when `force` is false. Spectrum and side panels stay put.
    /// The point buffer is not replaced. The window updates even when a zoom sticks.
    #[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
    pub(crate) fn follow_time(&mut self, on: bool, lo: f32, hi: f32, force: bool) {
        self.time_window = (on && lo.is_finite() && hi.is_finite() && hi >= lo).then_some((lo, hi));
        let (lo, hi) = if on {
            (lo, hi)
        } else {
            (f32::NEG_INFINITY, f32::INFINITY)
        };
        let mut fits = Vec::new();
        let mut x_lo = f32::MAX;
        let mut x_hi = f32::MIN;
        for index in 0..self.panels.len() {
            if !self.is_time_panel(index) {
                continue;
            }
            if !force && self.cameras[index] != self.home[index] {
                continue;
            }
            let span = self.panel_span(index, lo, hi);
            if let Some((start, end, _, _)) = span {
                x_lo = x_lo.min(start);
                x_hi = x_hi.max(end);
            }
            fits.push((index, span));
        }
        let shared = (x_lo <= x_hi).then(|| time_window(x_lo, x_hi));
        for (index, span) in fits {
            let Some((xmin, xmax)) = shared.or_else(|| {
                (on && lo.is_finite() && hi.is_finite() && hi >= lo).then(|| time_window(lo, hi))
            }) else {
                continue;
            };
            let (ymin, ymax) = span.map_or(
                (self.cameras[index].ymin, self.cameras[index].ymax),
                |(_, _, low, high)| (low, high),
            );
            let camera = Camera {
                xmin,
                xmax,
                ymin,
                ymax,
            };
            self.cameras[index] = camera;
            self.home[index] = camera;
        }
        self.rebuild_live();
    }

    /// ponytail: a "before" window counts the whole prefix. A one-second window
    /// is about a thousand points. If that prefix gets slow, keep a running grid.
    fn rebuild_live(&mut self) {
        let window = self.time_window;
        let mut live = Vec::new();
        let mut heat_writes = Vec::new();
        for (panel_index, batch) in self.marks.panels.iter().enumerate() {
            for cloud in &batch.clouds {
                let Some(points) = self
                    .marks
                    .points
                    .get(cloud.start as usize..(cloud.start + cloud.count) as usize)
                else {
                    continue;
                };
                let timed = batch
                    .point_runs
                    .iter()
                    .any(|run| run.source && run.start == cloud.start && run.timed);
                let shown = if timed {
                    window_points(points, window)
                } else {
                    points
                };
                let (xs, ys) = samples_of(shown);
                match cloud.style {
                    CloudStyle::Density => {
                        let Some(index) = cloud.heatmap else {
                            continue;
                        };
                        let counts = count_grid(
                            &xs,
                            &ys,
                            cloud.x0,
                            cloud.x1,
                            cloud.y0,
                            cloud.y1,
                            cloud.cols.max(1) as usize,
                            cloud.rows.max(1) as usize,
                        );
                        let pixels = heatmap_bytes(
                            &counts,
                            cloud.cols.max(1),
                            cloud.rows.max(1),
                            cloud.ramp,
                            cloud.color,
                            cloud.lo,
                            cloud.hi,
                        );
                        // heatmap_bytes returns empty for a degenerate
                        // window — storing it would break the
                        // len == cols*rows*4 invariant fill_quad_cpu indexes.
                        if !pixels.is_empty() {
                            heat_writes.push((index as usize, pixels));
                        }
                    }
                    CloudStyle::Contour => {
                        let drawn = contour_in_frame(
                            &xs,
                            &ys,
                            cloud.cutoff,
                            cloud.x0,
                            cloud.x1,
                            cloud.y0,
                            cloud.y1,
                        );
                        let (quads, lines) = contour_geometry(
                            &drawn,
                            cloud.id,
                            cloud.fill,
                            cloud.line,
                            cloud.thickness,
                        );
                        live.push(LiveCloud {
                            panel: panel_index,
                            quads,
                            lines,
                            dose: false,
                            crosshair: false,
                        });
                    }
                }
            }
        }
        let mut changed = false;
        for (index, pixels) in heat_writes {
            if self
                .marks
                .heatmaps
                .get(index)
                .is_some_and(|have| have.as_slice() != pixels.as_slice())
            {
                self.marks.heatmaps[index] = Arc::new(pixels);
                changed = true;
            }
        }
        if changed {
            self.heat_revision = self.heat_revision.wrapping_add(1);
        }
        self.live = live;
        self.refresh_dose_overlay();
    }

    #[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
    fn is_time_panel(&self, index: usize) -> bool {
        // Time traces leave the x label empty. Spectrum, scatter, and the side
        // column keep their own axes.
        self.panels
            .get(index)
            .is_some_and(|panel| panel.x_label.is_empty() && dose_plane(&panel.title).is_none())
            && index.saturating_add(self.side as usize) < self.panels.len()
    }

    #[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
    fn panel_span(&self, index: usize, lo: f32, hi: f32) -> Option<(f32, f32, f32, f32)> {
        let batch = self.marks.panels.get(index)?;
        if batch.line_runs.is_empty() {
            let start = batch.line_start as usize;
            let end = start + batch.line_count as usize;
            return follow_span(self.marks.lines.get(start..end)?, &[], lo, hi);
        }
        follow_span(&self.marks.lines, &batch.line_runs, lo, hi)
    }

    /// One draw range per stroke. Time panels clip monotonic strokes to the playhead.
    fn line_draw_ranges(&self) -> Vec<Vec<(u32, u32)>> {
        let windows: Vec<Option<(f32, f32)>> = (0..self.marks.panels.len())
            .map(|index| {
                if self.is_time_panel(index) {
                    self.time_window
                } else {
                    None
                }
            })
            .collect();
        let lines = &self.marks.lines;
        let panels = &self.marks.panels;
        panels
            .iter()
            .zip(windows)
            .map(|(batch, window)| {
                visible_line_draws(
                    lines,
                    batch.line_start,
                    batch.line_count,
                    &batch.line_runs,
                    window,
                )
            })
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.panels.is_empty()
    }

    /// Resize, reset, pan, or zoom. `x`, `y`, `dx`, and `dy` are framebuffer pixels
    /// at `width` by `height`.
    pub fn apply(&mut self, width: u32, height: u32, input: &PlotInput) {
        let width = width.clamp(MIN_SIDE, MAX_SIDE);
        let height = height.clamp(MIN_SIDE, MAX_SIDE);
        self.size = (width, height);
        if input.reset {
            self.cameras.clone_from(&self.home);
            let gantry = self.dose.as_ref().map(|grid| grid.gantry).unwrap_or(0.0);
            self.volume_orbit = TurntablePose::opening(gantry);
            self.scatter_orbit = TurntablePose::home();
            self.scatter_pan = [0.0; 2];
            self.fov = scan_kit_core::FOV_Y;
            self.persp_fov = scan_kit_core::FOV_Y;
            self.pan = [0.0; 3];
            for index in 0..self.panels.len() {
                if self.profile_integral.get(index).copied().unwrap_or(false) {
                    self.fit_integral_profile(index);
                }
            }
        }
        self.apply_pointer(width, height, input);
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn draw(
        &mut self,
        width: u32,
        height: u32,
        input: &PlotInput,
    ) -> Result<PlotFrame, String> {
        if self.panels.is_empty() {
            return Ok(PlotFrame {
                rgba: Vec::new(),
                width: 0,
                height: 0,
                hover_hit: false,
                hover_x: 0.0,
                hover_y: 0.0,
                series: None,
            });
        }
        self.apply(width, height, input);
        let (width, height) = self.size;
        let rgba = match crate::native_gpu() {
            Ok(gpu) => match self.paint_offscreen(gpu, width, height) {
                Ok(rgba) => rgba,
                // A lost device stays cached in the OnceLock and would Err
                // every later render — degrade to the CPU picture instead.
                Err(err) => {
                    // The fallback is silent per frame — log once so a
                    // persistent GPU failure is still diagnosable.
                    static WARNED: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("native GPU paint failed, using the CPU picture: {err}");
                    }
                    let layout = self.layout(width, height);
                    self.paint_cpu(width, height, &layout)
                }
            },
            Err(_) => {
                let layout = self.layout(width, height);
                self.paint_cpu(width, height, &layout)
            }
        };
        let (hover_hit, hover_x, hover_y, series) = self.hover(input.x, input.y);
        Ok(PlotFrame {
            rgba,
            width,
            height,
            hover_hit,
            hover_x,
            hover_y,
            series,
        })
    }

    /// Data coordinates and the series under a framebuffer pixel of the last size.
    pub fn hover(&self, x: f32, y: f32) -> (bool, f32, f32, Option<u32>) {
        let (width, height) = self.size;
        if width == 0 {
            return (false, 0.0, 0.0, None);
        }
        let layout = self.layout(width, height);
        let Some(index) = hit_plot(&layout, x, y) else {
            return (false, 0.0, 0.0, None);
        };
        let cell = &layout[index];
        let data = self.view_camera(cell.panel, &cell.plot).data_at(
            x,
            y,
            cell.plot,
            width as f32,
            height as f32,
        );
        (true, data[0], data[1], self.pick(cell, x, y, width, height))
    }

    /// Topmost series mark under the pixel, in paint order.
    // ponytail: linear scan over the panel's marks per hover. Past a few million
    // marks, bucket them into a per-panel screen grid on camera change.
    fn pick(&self, cell: &Cell, x: f32, y: f32, width: u32, height: u32) -> Option<u32> {
        let matrix = self.view_matrix(cell.panel, &cell.plot, width as f32, height as f32);
        let (w, h) = (width as f32, height as f32);
        let clip = if self.is_time_panel(cell.panel) {
            self.time_window
        } else {
            None
        };
        let batch = &self.marks.panels[cell.panel];
        let hit = |id: u32| id.checked_sub(1);
        let runs = if batch.point_runs.is_empty() {
            vec![(batch.point_start, batch.point_count, false)]
        } else {
            batch
                .point_runs
                .iter()
                .filter(|run| !run.source)
                .map(|run| (run.start, run.count, run.timed))
                .collect::<Vec<_>>()
        };
        for (start, count, timed) in runs.into_iter().rev() {
            let Some(points) = self
                .marks
                .points
                .get(start as usize..start as usize + count as usize)
            else {
                continue;
            };
            for point in points.iter().rev() {
                if timed && !point_shown(point.time, self.time_window) {
                    continue;
                }
                let center = project(matrix, point.p, w, h);
                let reach = point.radius.max(1.0) + 0.5;
                if (center[0] - x).powi(2) + (center[1] - y).powi(2) <= reach * reach {
                    if let Some(series) = hit(point.id) {
                        return Some(series);
                    }
                }
            }
        }
        for cloud in self
            .live
            .iter()
            .rev()
            .filter(|cloud| cloud.panel == cell.panel && !cloud.crosshair)
        {
            for line in cloud.lines.iter().rev() {
                let mut a = project(matrix, line.a, w, h);
                let mut b = project(matrix, line.b, w, h);
                // Hit-test the snapped stroke the renderers draw, not the
                // unsnapped projection.
                snap_hairline(&mut a, &mut b);
                if segment_distance(a, b, [x, y]) <= line.thickness.max(1.0) * 0.5 + 0.5 {
                    if let Some(series) = hit(line.id) {
                        return Some(series);
                    }
                }
            }
        }
        let draws = visible_line_draws(
            &self.marks.lines,
            batch.line_start,
            batch.line_count,
            &batch.line_runs,
            clip,
        );
        let line_records = self.marks.lines.len();
        for (start, count) in draws.iter().rev() {
            // An unadopted reuse_lines payload can claim more records than the
            // suffix buffer holds — clamp like the GPU pass does, don't drop
            // the painted tail.
            let start = (*start as usize).min(line_records);
            let end = start.saturating_add(*count as usize).min(line_records);
            for line in self.marks.lines[start..end].iter().rev() {
                let mut a = project(matrix, line.a, w, h);
                let mut b = project(matrix, line.b, w, h);
                snap_hairline(&mut a, &mut b);
                if segment_distance(a, b, [x, y]) <= line.thickness.max(1.0) * 0.5 + 0.5 {
                    if let Some(series) = hit(line.id) {
                        return Some(series);
                    }
                }
            }
        }
        let covers = |quad: &QuadRec| {
            let p0 = project(matrix, [quad.a[0], quad.a[1], 0.0], w, h);
            let p1 = project(matrix, [quad.b[0], quad.b[1], 0.0], w, h);
            if let Some(c) = quad.c {
                let p2 = project(matrix, [c[0], c[1], 0.0], w, h);
                return owns_pixel_px([x, y], p0, p1, p2);
            }
            x >= p0[0].min(p1[0])
                && x <= p0[0].max(p1[0])
                && y >= p0[1].min(p1[1])
                && y <= p0[1].max(p1[1])
        };
        for cloud in self
            .live
            .iter()
            .rev()
            .filter(|cloud| cloud.panel == cell.panel && !cloud.crosshair)
        {
            if let Some(quad) = cloud.quads.iter().rev().find(|quad| covers(quad)) {
                if let Some(series) = hit(quad.id) {
                    return Some(series);
                }
            }
        }
        for (index, _) in batch.heats.iter().rev() {
            let Some(quad) = self.marks.quads.get(*index as usize) else {
                continue;
            };
            if covers(quad) {
                if let Some(series) = hit(quad.id) {
                    return Some(series);
                }
            }
        }
        // Same stale-batch clamp as the line path — a reuse payload can
        // carry quad ranges past the suffix buffer.
        let qstart = (batch.quad_start as usize).min(self.marks.quads.len());
        let qend = batch.quad_start as usize + batch.quad_count as usize;
        let quads = &self.marks.quads[qstart..qend.min(self.marks.quads.len())];
        quads
            .iter()
            .rev()
            .find(|quad| covers(quad))
            .and_then(|quad| hit(quad.id))
    }

    fn apply_pointer(&mut self, width: u32, height: u32, input: &PlotInput) {
        // NaN/inf deltas poison orbit, pan, and split state permanently.
        if !(input.x.is_finite()
            && input.y.is_finite()
            && input.dx.is_finite()
            && input.dy.is_finite()
            && input.wheel.is_finite())
        {
            return;
        }
        if !input.drag {
            self.split_grab = None;
            self.pan_panel = None;
            self.orbit_panel = None;
            self.split_probed = false;
        }
        if !input.drag && input.wheel == 0.0 {
            return;
        }
        if self.drag_split(width, height, input) {
            return;
        }
        if self.scatter_pointer(width, height, input) {
            return;
        }
        if self.dose_pointer(width, height, input) {
            return;
        }
        let layout = self.layout(width, height);
        let hit = hit_cell(&layout, input.x, input.y);
        let buttons = if input.buttons == 0 { 1 } else { input.buttons };
        if input.drag && (buttons & 1) != 0 {
            // The panel a drag pans is captured where the drag starts —
            // re-hit-testing per motion drops deltas in the gutter and
            // hijacks the neighbor once the pointer crosses into it.
            let panel = self
                .pan_panel
                .or_else(|| hit.map(|index| layout[index].panel));
            if let Some(panel) = panel {
                self.pan_panel = Some(panel);
                if let Some(cell) = layout.iter().find(|cell| cell.panel == panel) {
                    if let Some(camera) = self.cameras.get_mut(panel) {
                        camera.pan_pixels(input.dx, input.dy, cell.plot);
                    }
                }
            }
        }
        if input.wheel != 0.0 {
            let Some(index) = hit else { return };
            let panel = layout[index].panel;
            let plot = layout[index].plot;
            if let Some(camera) = self.cameras.get_mut(panel) {
                let factor = (-input.wheel * 0.0015).exp();
                camera.zoom_at_pixel(input.x, input.y, plot, width as f32, height as f32, factor);
            }
        }
    }

    fn view_matrix(&self, panel: usize, plot: &PlotRect, width: f32, height: f32) -> [f32; 16] {
        if self.panels.get(panel).is_some_and(|item| item.orbit) {
            return orbit_matrix(
                &self.panels[panel],
                plot,
                width,
                height,
                self.scatter_orbit,
                self.scatter_pan,
            );
        }
        self.view_camera(panel, plot)
            .clip_from_data(*plot, width, height)
    }

    /// Orbit one 3D scatter. Left drag turns it, shift-left drags the picture,
    /// right drag or the wheel zooms. All orbit panels share one pose.
    fn scatter_pointer(&mut self, width: u32, height: u32, input: &PlotInput) -> bool {
        if !input.drag && input.wheel == 0.0 {
            return false;
        }
        let layout = self.layout(width, height);
        let hit = hit_cell(&layout, input.x, input.y).map(|index| layout[index].panel);
        let panel = if input.drag {
            self.orbit_panel.or(hit)
        } else {
            hit
        };
        let Some(panel) = panel else { return false };
        if !self.panels.get(panel).is_some_and(|item| item.orbit) {
            return false;
        }
        let Some(index) = layout.iter().position(|cell| cell.panel == panel) else {
            return false;
        };
        if self.orbit_panel.is_none() && !inside(layout[index].plot, input.x, input.y) {
            return true;
        }
        if input.drag {
            self.orbit_panel = Some(panel);
            let buttons = if input.buttons == 0 { 1 } else { input.buttons };
            if (buttons & 1) != 0 && input.shift {
                self.scatter_pan[0] += input.dx;
                self.scatter_pan[1] += input.dy;
            } else if (buttons & 2) != 0 {
                self.scatter_orbit.zoom_drag(input.dy);
            } else if (buttons & 1) != 0 {
                self.scatter_orbit.turn(input.dx, input.dy);
            }
        }
        if input.wheel != 0.0 {
            self.scatter_orbit.zoom_wheel(input.wheel);
        }
        true
    }

    fn dose_pointer(&mut self, width: u32, height: u32, input: &PlotInput) -> bool {
        if self.dose.is_none() || (!input.drag && input.wheel == 0.0) {
            return false;
        }
        let layout = self.layout(width, height);
        let Some(index) = hit_cell(&layout, input.x, input.y) else {
            return false;
        };
        let panel = layout[index].panel;
        let Some(plane) = dose_plane(&self.panels[panel].title) else {
            return false;
        };
        if !inside(layout[index].plot, input.x, input.y) {
            return true;
        }
        let buttons = if input.buttons == 0 { 1 } else { input.buttons };
        if plane == 3 {
            let left = (buttons & 1) != 0;
            let right = (buttons & 2) != 0;
            if input.drag && !(left && right) {
                if left && input.shift {
                    self.pan_volume(&layout[index], input.dx, input.dy);
                } else if right && input.shift {
                    // The saved perspective angle stays put. Dragging to 0 is ortho;
                    // the 5 key restores the angle from before that drag.
                    let degrees = (self.fov.to_degrees() - input.dy / 5.0).clamp(0.0, 179.0);
                    self.fov = degrees.to_radians();
                } else if right {
                    self.volume_orbit.zoom_drag(input.dy);
                } else if left {
                    self.volume_orbit.turn(input.dx, input.dy);
                }
            }
            if input.wheel != 0.0 {
                // A positive wheel is scroll-down. That zooms out, matching the charts.
                self.volume_orbit.zoom_wheel(input.wheel);
            }
            return true;
        }
        if input.wheel != 0.0 {
            let delta = if input.wheel > 0.0 { 1 } else { -1 };
            let axis = match plane {
                1 => 1,
                2 => 0,
                _ => 2,
            };
            if let Some(grid) = self.dose.as_ref() {
                self.cursor[axis] = crate::dose::page(grid, plane, self.cursor[axis], delta);
            }
            self.refresh_dose_overlay();
            return true;
        }
        if input.drag && (buttons & 1) != 0 {
            let cell = &layout[index];
            let [x, y] = self.view_camera(panel, &cell.plot).data_at(
                input.x,
                input.y,
                cell.plot,
                width as f32,
                height as f32,
            );
            let bounds = [
                self.panels[panel].xmin,
                self.panels[panel].xmax,
                self.panels[panel].ymin,
                self.panels[panel].ymax,
            ];
            let turns = self.turns.get(panel).copied().unwrap_or(0);
            let Some([x, y]) = crate::dose::source_mm(x, y, bounds, turns) else {
                return true;
            };
            if let Some(grid) = self.dose.as_ref() {
                match plane {
                    1 => {
                        self.cursor[0] = grid.volume.index_of(0, x);
                        self.cursor[2] = grid.volume.index_of(2, y);
                    }
                    2 => {
                        self.cursor[1] = grid.volume.index_of(1, x);
                        self.cursor[2] = grid.volume.index_of(2, y);
                    }
                    _ => {
                        self.cursor[0] = grid.volume.index_of(0, x);
                        self.cursor[1] = grid.volume.index_of(1, y);
                    }
                }
            }
            self.refresh_dose_overlay();
            return true;
        }
        false
    }

    /// A drag that starts in a gap resizes that row or that row's columns.
    /// The scene is not rebuilt; the weights live on this plot.
    fn drag_split(&mut self, width: u32, height: u32, input: &PlotInput) -> bool {
        if self.solo.is_some() {
            return false;
        }
        // hit_split probes the split_rows geometry; a side column switches the
        // layout to side_column/grid_with_side, which ignores row_splits — the
        // probes would report grab zones where no split exists.
        if self.side > 0 {
            return false;
        }
        if !row_split_layout(
            self.panels.len(),
            self.columns,
            &self.row_weights,
            &self.row_splits,
        ) {
            return false;
        }
        if !input.drag {
            return false;
        }
        if self.split_grab.is_none() && !self.split_probed {
            self.split_probed = true;
            self.split_grab = hit_split(
                self.panels.len(),
                width,
                height,
                &self.row_weights,
                &self.row_splits,
                input.x,
                input.y,
            );
        }
        let Some(grab) = self.split_grab else {
            return false;
        };
        let rects = panel_rects(
            self.panels.len(),
            width,
            height,
            self.columns,
            &self.weights,
            &self.row_weights,
            &self.row_splits,
            self.side,
        );
        match grab {
            SplitGrab::Cols(row) => {
                let left = &rects[row * 2];
                let right = &rects[row * 2 + 1];
                let span = (left.w + right.w).max(1.0);
                let pair = row * 2;
                let total = (self.row_splits[pair] + self.row_splits[pair + 1]).max(1.0e-6);
                let next = (self.row_splits[pair] + input.dx / span * total)
                    .clamp(total * 0.12, total * 0.88);
                self.row_splits[pair] = next;
                self.row_splits[pair + 1] = total - next;
            }
            SplitGrab::Rows(row) => {
                let above = &rects[row * 2];
                let below = &rects[(row + 1) * 2];
                let span = (above.h + below.h).max(1.0);
                let total = (self.row_weights[row] + self.row_weights[row + 1]).max(1.0e-6);
                let next = (self.row_weights[row] + input.dy / span * total)
                    .clamp(total * 0.12, total * 0.88);
                self.row_weights[row] = next;
                self.row_weights[row + 1] = total - next;
            }
        }
        true
    }

    fn layout(&self, width: u32, height: u32) -> Vec<Cell> {
        let placed: Vec<(usize, PlotRect)> = match self.solo {
            Some(panel) if panel < self.panels.len() => vec![(
                panel,
                PlotRect {
                    x: 0.0,
                    y: 0.0,
                    w: width as f32,
                    h: height as f32,
                },
            )],
            Some(_) => Vec::new(),
            None => panel_rects(
                self.panels.len(),
                width,
                height,
                self.columns,
                &self.weights,
                &self.row_weights,
                &self.row_splits,
                self.side,
            )
            .into_iter()
            .enumerate()
            .collect(),
        };
        let font = atlas();
        let titled = self.names_the_panel();
        placed
            .into_iter()
            .filter_map(|(index, cell)| {
                let camera = *self.cameras.get(index)?;
                let panel = self.panels.get(index)?;
                let plane = dose_plane(&panel.title);
                let turns = self.turns.get(index).copied().unwrap_or(0);
                let edge = font.line_height * 0.5 + 4.0;
                let (mut left, top, bottom, right) = if plane == Some(3) {
                    (4.0, edge, edge, color_column_width())
                } else {
                    let left = axis_name_width(&panel.y_label) + y_tick_width(&camera) + 8.0;
                    let top = if titled && shows_title(panel) {
                        font.line_height + 8.0
                    } else {
                        6.0
                    };
                    // Odd turns draw the source-Y name on the bottom edge —
                    // reserve that label's band, the swap `wider` makes on the
                    // left gutter below.
                    let bottom_name = if plane.is_some_and(|plane| plane < 3) && turns % 2 == 1 {
                        &panel.y_label
                    } else {
                        &panel.x_label
                    };
                    let bottom = font.line_height
                        + 10.0
                        + if bottom_name.is_empty() {
                            0.0
                        } else {
                            font.line_height + 4.0
                        };
                    let right = if plane.is_some() {
                        color_column_width()
                    } else {
                        16.0
                    };
                    (left, top, bottom, right)
                };
                let right = if plane.is_some() {
                    right.min((cell.w - left - 48.0).max(28.0))
                } else {
                    right
                };
                // `chrome` is a band the shell reserved inside one shared canvas.
                let top = top.max(self.chrome);
                let mut plot = if cell.w - left - right <= 0.0 || cell.h - top - bottom <= 0.0 {
                    // A cell with no room inside its chrome has no plot — a
                    // forced 8 px rect would smear this panel into the
                    // neighbor's gutter.
                    PlotRect {
                        x: cell.x,
                        y: cell.y,
                        w: 0.0,
                        h: 0.0,
                    }
                } else {
                    snap_plot(PlotRect {
                        x: cell.x + left,
                        y: cell.y + top,
                        w: (cell.w - left - right).max(8.0),
                        h: (cell.h - top - bottom).max(8.0),
                    })
                };
                if plot.w > 0.0 && plane.is_some_and(|plane| plane < 3) {
                    let fitted = fit_domain(camera, &plot, turns);
                    // Odd turns put source-X ticks and the x axis name on the
                    // left vertical edge — size the gutter for those, not the
                    // narrow source-Y the rotation moved to the bottom.
                    let wider = if turns % 2 == 1 {
                        axis_name_width(&panel.x_label)
                            + tick_span_width(panel.xmin, panel.xmax)
                            + 8.0
                    } else {
                        axis_name_width(&panel.y_label) + y_tick_width(&fitted) + 8.0
                    };
                    if wider > left {
                        left = wider;
                        let slack_w = cell.w - left - right;
                        let slack_h = cell.h - top - bottom;
                        plot = if slack_w <= 0.0 || slack_h <= 0.0 {
                            PlotRect {
                                x: cell.x,
                                y: cell.y,
                                w: 0.0,
                                h: 0.0,
                            }
                        } else {
                            // The 8 px floor must not spill into the color
                            // gutter when the recalculated slack is smaller.
                            snap_plot(PlotRect {
                                x: cell.x + left,
                                y: cell.y + top,
                                w: slack_w,
                                h: slack_h,
                            })
                        };
                    }
                }
                if panel.equal && !panel.orbit && plane.is_none() {
                    plot = snap_plot(equal_scale(plot, &camera));
                }
                Some(Cell {
                    plot,
                    cell,
                    panel: index,
                })
            })
            .collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fill_dose_cpu(
        &self,
        frame: &mut [u8],
        width: u32,
        height: u32,
        matrix: &[f32; 16],
        quad: QuadRec,
        cell: &Cell,
        ray_scale: f32,
    ) {
        let Some(grid) = &self.dose else {
            return;
        };
        let Some(plane) = dose_plane(&self.panels[cell.panel].title) else {
            return;
        };
        let p0 = project(
            *matrix,
            [quad.a[0], quad.a[1], 0.0],
            width as f32,
            height as f32,
        );
        let p1 = project(
            *matrix,
            [quad.b[0], quad.b[1], 0.0],
            width as f32,
            height as f32,
        );
        // Same contract as fill_quad_cpu: NaN-projected quads discard, and
        // a degenerate quad produces no GPU fragments.
        if !p0.iter().all(|v| v.is_finite()) || !p1.iter().all(|v| v.is_finite()) {
            return;
        }
        let left = p0[0].min(p1[0]);
        let right = p0[0].max(p1[0]);
        let top = p0[1].min(p1[1]);
        let bottom = p0[1].max(p1[1]);
        if right == left || bottom == top {
            return;
        }
        let span_x = (right - left).max(1.0);
        let span_y = (bottom - top).max(1.0);
        let aspect = span_x / span_y;
        let view = crate::dose::ViewSample {
            plane,
            index: cursor_index(plane, self.cursor),
            turns: self.turns.get(cell.panel).copied().unwrap_or(0),
            integral: self.integral.get(cell.panel).copied().unwrap_or(false),
            azimuth: self.volume_orbit.azimuth,
            elevation: self.volume_orbit.elevation,
            zoom: self.volume_orbit.zoom,
            aspect,
            ray_scale,
            fov: self.fov,
            center: self.pan,
        };
        let prepared = crate::dose::prepare_plane(grid, &view);
        let limits = crate::dose::integral_limits(grid, view.plane);
        let (x_lo, y_lo, x_hi, y_hi) = clip_pixels(cell.plot, width, height);
        for y in (top.floor() as i64).max(y_lo)..=(bottom.ceil() as i64).min(y_hi) {
            for x in (left.floor() as i64).max(x_lo)..=(right.ceil() as i64).min(x_hi) {
                // fs_quad: grown-quad uv + edge feather.
                let outside = (left - (x as f32 + 0.5))
                    .max((x as f32 + 0.5) - right)
                    .max((top - (y as f32 + 0.5)).max((y as f32 + 0.5) - bottom));
                let coverage = (0.5 - outside).clamp(0.0, 1.0);
                // NaN coverage must not reach blend — a NaN alpha erases.
                if coverage <= 0.0 || coverage.is_nan() {
                    continue;
                }
                let u = ((x as f32 + 0.5 - left + 1.0) / (span_x + 2.0)).clamp(0.0, 1.0);
                let v = ((y as f32 + 0.5 - top + 1.0) / (span_y + 2.0)).clamp(0.0, 1.0);
                let mut color =
                    crate::dose::shade_uv(grid, &view, prepared.as_ref(), limits, [u, v]);
                color[3] *= coverage;
                blend(
                    frame,
                    width,
                    height,
                    x as i32,
                    y as i32,
                    color,
                    Some(cell.plot),
                );
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn paint_cpu(&mut self, width: u32, height: u32, layout: &[Cell]) -> Vec<u8> {
        self.fit_slice_chrome(layout);
        let line_draws = self.line_draw_ranges();
        let mut frame = Vec::with_capacity((width * height * 4) as usize);
        let pixel = rgba_bytes(self.background);
        for _ in 0..width * height {
            frame.extend_from_slice(&pixel);
        }
        for cell in layout {
            let camera = self.view_camera(cell.panel, &cell.plot);
            let matrix = self.view_matrix(cell.panel, &cell.plot, width as f32, height as f32);
            stamp_panel_dashes(&mut self.live, cell.panel, matrix, width, height);
            let batch = &self.marks.panels[cell.panel];
            let scale = self.integrate_scale(cell.panel, cell.plot.w / cell.plot.h.max(1.0));
            let (grid, border) = panel_frame(self, cell);
            for line in grid {
                stroke_cpu(&mut frame, width, height, &matrix, &line, cell.plot);
            }
            for cloud in self
                .live
                .iter()
                .filter(|cloud| cloud.panel == cell.panel && cloud.crosshair)
            {
                for quad in &cloud.quads {
                    fill_quad_cpu(
                        &mut frame,
                        width,
                        height,
                        &matrix,
                        quad,
                        &self.marks,
                        cell.plot,
                    );
                }
            }
            let qstart = (batch.quad_start as usize).min(self.marks.quads.len());
            let qend =
                (batch.quad_start as usize + batch.quad_count as usize).min(self.marks.quads.len());
            let solid: Vec<QuadRec> = self.marks.quads[qstart..qend].to_vec();
            let heated: Vec<QuadRec> = batch
                .heats
                .iter()
                .filter_map(|(index, _)| self.marks.quads.get(*index as usize).copied())
                .collect();
            for quad in solid.iter().chain(&heated) {
                if quad.heat > 1.5 && quad.heat < 2.5 {
                    self.fill_dose_cpu(&mut frame, width, height, &matrix, *quad, cell, scale);
                } else {
                    fill_quad_cpu(
                        &mut frame,
                        width,
                        height,
                        &matrix,
                        quad,
                        &self.marks,
                        cell.plot,
                    );
                }
            }
            for cloud in self
                .live
                .iter()
                .filter(|cloud| cloud.panel == cell.panel && !cloud.crosshair)
            {
                for quad in &cloud.quads {
                    fill_quad_cpu(
                        &mut frame,
                        width,
                        height,
                        &matrix,
                        quad,
                        &self.marks,
                        cell.plot,
                    );
                }
            }
            for (start, count) in &line_draws[cell.panel] {
                let line_records = self.marks.lines.len();
                let start = (*start as usize).min(line_records);
                let end = start.saturating_add(*count as usize).min(line_records);
                for line in &self.marks.lines[start..end] {
                    stroke_cpu(&mut frame, width, height, &matrix, line, cell.plot);
                }
            }
            for cloud in self.live.iter().filter(|cloud| cloud.panel == cell.panel) {
                for line in &cloud.lines {
                    stroke_cpu(&mut frame, width, height, &matrix, line, cell.plot);
                }
            }
            let runs = if batch.point_runs.is_empty() {
                vec![(batch.point_start, batch.point_count, false)]
            } else {
                batch
                    .point_runs
                    .iter()
                    .filter(|run| !run.source)
                    .map(|run| (run.start, run.count, run.timed))
                    .collect::<Vec<_>>()
            };
            for (start, count, timed) in runs {
                // Match visible_draws — a stale range clamps to the records
                // that exist rather than dropping the run.
                let total = self.marks.points.len() as u32;
                let start = start.min(total);
                let count = count.min(total - start);
                let Some(points) = self
                    .marks
                    .points
                    .get(start as usize..start as usize + count as usize)
                else {
                    continue;
                };
                for point in points {
                    if timed && !point_shown(point.time, self.time_window) {
                        continue;
                    }
                    let px = project(matrix, point.p, width as f32, height as f32);
                    disc_cpu(
                        &mut frame,
                        width,
                        height,
                        px,
                        point.radius.max(1.0),
                        point.color,
                        cell.plot,
                    );
                }
            }
            for line in border {
                stroke_cpu(&mut frame, width, height, &matrix, &line, cell.plot);
            }
            paint_color_axis(self, &mut frame, width, height, cell, scale);
            let mut glyphs = if cell_plane(self, cell) == Some(3) {
                Vec::new()
            } else {
                let panel = &self.panels[cell.panel];
                let slice = cell_plane(self, cell).map(|_| {
                    (
                        [panel.xmin, panel.xmax, panel.ymin, panel.ymax],
                        self.turns.get(cell.panel).copied().unwrap_or(0),
                    )
                });
                if panel.orbit {
                    orbit_labels(panel, cell, self.foreground, self.names_the_panel())
                } else {
                    labels_for(
                        panel,
                        &camera,
                        cell,
                        self.foreground,
                        self.names_the_panel(),
                        slice,
                    )
                }
            };
            glyphs.extend(dose_chrome(self, cell));
            glyphs.extend(color_axis_glyphs(self, cell, scale));
            for glyph in glyphs {
                blit_glyph(&mut frame, width, height, &matrix, &glyph);
            }
        }
        frame
    }

    /// Draw into an offscreen target and read it back as tight RGBA rows.
    #[cfg(not(target_arch = "wasm32"))]
    fn paint_offscreen(
        &mut self,
        gpu: &PlotGpu,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, GpuError> {
        if !self
            .offscreen
            .as_ref()
            .is_some_and(|target| target.width == width && target.height == height)
        {
            let texture = target_texture(&gpu.device, width, height, gpu.format);
            self.offscreen = Some(Offscreen {
                width,
                height,
                view: texture.create_view(&Default::default()),
                texture,
            });
        }
        let (texture, view) = {
            let target = self.offscreen.as_ref().unwrap();
            (target.texture.clone(), target.view.clone())
        };
        let mut encoder = self.record(gpu, &view, width, height)?;
        let padded = (width * 4).div_ceil(256) * 256;
        let bytes = u64::from(padded) * u64::from(height);
        if !self
            .stage
            .as_ref()
            .is_some_and(|buffer| buffer.size() >= bytes)
        {
            self.stage = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
        }
        let stage = self.stage.as_ref().unwrap();
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: stage,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let submission = gpu.queue.submit(Some(encoder.finish()));
        read_buffer(&gpu.device, stage, width, height, padded, &submission)
    }

    /// Record one frame into `view`. The caller submits it and, offscreen, reads it back.
    pub(crate) fn record(
        &mut self,
        gpu: &PlotGpu,
        view: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> Result<wgpu::CommandEncoder, GpuError> {
        let layout = self.layout(width, height);
        self.fit_slice_chrome(&layout);
        self.ensure_uploaded(gpu)?;
        self.flush_ramp(&gpu.queue);
        // A profile cell reads the cubes on the CPU, so it uploads no lattice.
        if layout.iter().any(|cell| {
            self.panels
                .get(cell.panel)
                .is_some_and(|panel| dose_plane(&panel.title).is_some())
        }) {
            self.ensure_volume(gpu)?;
        }
        self.sync_heatmaps(&gpu.queue);
        let (cloud_quad_span, cloud_line_span, grounds) = self.upload_live(gpu, width, height);
        self.ensure_uniforms(gpu, layout.len());
        let window = self.time_window;
        let line_draws = self.line_draw_ranges();
        let points = &self.marks.points;
        let panels = &self.marks.panels;
        let point_draws: Vec<Vec<(u32, u32)>> = panels
            .iter()
            .map(|batch| {
                visible_draws(
                    points,
                    batch.point_start,
                    batch.point_count,
                    &batch.point_runs,
                    window,
                )
            })
            .collect();
        let scales: Vec<f32> = layout
            .iter()
            .map(|cell| self.integrate_scale(cell.panel, cell.plot.w / cell.plot.h.max(1.0)))
            .collect();
        let frames = layout
            .iter()
            .map(|cell| panel_frame(self, cell))
            .collect::<Vec<_>>();
        let labels = layout
            .iter()
            .enumerate()
            .map(|(index, cell)| {
                let mut glyphs = if cell_plane(self, cell) == Some(3) {
                    Vec::new()
                } else {
                    let panel = &self.panels[cell.panel];
                    let slice = cell_plane(self, cell).map(|_| {
                        (
                            [panel.xmin, panel.xmax, panel.ymin, panel.ymax],
                            self.turns.get(cell.panel).copied().unwrap_or(0),
                        )
                    });
                    if panel.orbit {
                        orbit_labels(panel, cell, self.foreground, self.names_the_panel())
                    } else {
                        labels_for(
                            panel,
                            &self.view_camera(cell.panel, &cell.plot),
                            cell,
                            self.foreground,
                            self.names_the_panel(),
                            slice,
                        )
                    }
                };
                glyphs.extend(dose_chrome(self, cell));
                glyphs.extend(color_axis_glyphs(self, cell, scales[index]));
                glyphs
            })
            .collect::<Vec<_>>();
        let mut bar_quads = Vec::new();
        let bar_ranges: Vec<(u32, u32)> = layout
            .iter()
            .enumerate()
            .map(|(index, cell)| {
                let (ramp, ticks) = color_axis_quads(self, cell, scales[index]);
                let ramp_n = u32::from(ramp.is_some());
                let tick_n = ticks.len() as u32;
                if let Some(quad) = ramp {
                    bar_quads.push(quad);
                }
                bar_quads.extend(ticks);
                (ramp_n, tick_n)
            })
            .collect();
        let frame_bytes = frames
            .iter()
            .flat_map(|(grid, border)| encode_lines(grid).into_iter().chain(encode_lines(border)))
            .collect::<Vec<_>>();
        let text_bytes = labels
            .iter()
            .flat_map(|glyphs| encode_glyphs(glyphs))
            .collect::<Vec<_>>();
        let color_bytes = encode_quads(&bar_quads);
        write_grow(&gpu.device, &gpu.queue, &mut self.frame_buf, &frame_bytes);
        write_grow(&gpu.device, &gpu.queue, &mut self.text_buf, &text_bytes);
        write_grow(&gpu.device, &gpu.queue, &mut self.color_buf, &color_bytes);
        let Some(uniform) = self.uniform_buf.as_ref() else {
            return Err(GpuError::Message("uniform buffer missing".into()));
        };
        for (index, cell) in layout.iter().enumerate() {
            let matrix = self.view_matrix(cell.panel, &cell.plot, width as f32, height as f32);
            let spacing = self
                .volume_draw
                .as_ref()
                .map(|draw| draw.spacing)
                .or_else(|| self.dose.as_ref().map(|grid| grid.volume.spacing))
                .unwrap_or([1.0; 3]);
            let bytes = encode_uniform(
                matrix,
                width as f32,
                height as f32,
                self.dose_uniform(
                    cell.panel,
                    cell.plot.w / cell.plot.h.max(1.0),
                    scales[index],
                ),
                [spacing[1], spacing[2]],
            );
            gpu.queue
                .write_buffer(uniform, (index * 256) as u64, &bytes);
        }
        let Some(marks) = self.gpu.as_ref() else {
            return Err(GpuError::Message("marks not uploaded".into()));
        };
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("plot"),
                color_attachments: &[Some(color_attachment(view, self.background))],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            // WebGL2 has no base instance, so each range binds a slice and starts at 0.
            let mut frame_cursor = 0u64;
            let mut text_cursor = 0u64;
            let mut color_cursor = 0u64;
            for (index, cell) in layout.iter().enumerate() {
                let offset = (index * 256) as u32;
                let batch = &self.marks.panels[cell.panel];
                let (sx, sy, sw, sh) = scissor(cell.plot, width, height);
                pass.set_scissor_rect(sx, sy, sw, sh);
                pass.set_pipeline(&gpu.line_pipeline);
                pass.set_bind_group(0, &self.uniform_groups[index], &[offset]);
                let grid_count = frames[index].0.len() as u32;
                if let (true, Some(buffer)) = (grid_count > 0, self.frame_buf.as_ref()) {
                    pass.set_vertex_buffer(0, buffer.slice(frame_cursor * LINE_STRIDE..));
                    pass.draw(0..6, 0..grid_count);
                }
                frame_cursor += u64::from(grid_count);
                pass.set_pipeline(&gpu.quad_pipeline);
                pass.set_bind_group(0, &self.uniform_groups[index], &[offset]);
                let volume = self
                    .volume_draw
                    .as_ref()
                    .map(|draw| &draw.group)
                    .unwrap_or(&gpu.empty_volume);
                pass.set_bind_group(2, volume, &[]);
                let (quad_at, quad_count) = cloud_quad_span[cell.panel];
                let ground = grounds[cell.panel];
                if let (true, Some(buffer)) = (ground > 0, self.cloud_quads.as_ref()) {
                    pass.set_bind_group(1, &gpu.white_group, &[]);
                    pass.set_vertex_buffer(0, buffer.slice(quad_at * QUAD_STRIDE..));
                    pass.draw(0..6, 0..ground as u32);
                }
                // A stale batch can carry quad ranges past the suffix buffer —
                // clamp like the line draws instead of tripping vertex-range
                // validation (an uncaptured error, a panic on native).
                let quad_records = marks.quads.size() / QUAD_STRIDE;
                let batch_start = u64::from(batch.quad_start).min(quad_records);
                let batch_count = u64::from(batch.quad_count).min(quad_records - batch_start);
                if batch_count > 0 {
                    pass.set_bind_group(1, &gpu.white_group, &[]);
                    pass.set_vertex_buffer(0, marks.quads.slice(batch_start * QUAD_STRIDE..));
                    pass.draw(0..6, 0..batch_count as u32);
                }
                for (start, texture) in &batch.heats {
                    let start = u64::from(*start);
                    if start >= quad_records {
                        continue;
                    }
                    pass.set_bind_group(1, &marks.heats[*texture].group, &[]);
                    pass.set_vertex_buffer(0, marks.quads.slice(start * QUAD_STRIDE..));
                    pass.draw(0..6, 0..1);
                }
                let rest = quad_count.saturating_sub(ground);
                if let (true, Some(buffer)) = (rest > 0, self.cloud_quads.as_ref()) {
                    pass.set_bind_group(1, &gpu.white_group, &[]);
                    pass.set_vertex_buffer(0, buffer.slice((quad_at + ground) * QUAD_STRIDE..));
                    pass.draw(0..6, 0..rest as u32);
                }
                pass.set_pipeline(&gpu.line_pipeline);
                pass.set_bind_group(0, &self.uniform_groups[index], &[offset]);
                // An unadopted reuse_lines payload carries ranges past the
                // suffix buffer — clamp instead of tripping vertex-range
                // validation (an uncaptured error, a panic on native).
                let line_records = marks.lines.size() / LINE_STRIDE;
                for (start, count) in &line_draws[cell.panel] {
                    let start = u64::from(*start).min(line_records);
                    let count = u64::from(*count).min(line_records - start);
                    pass.set_vertex_buffer(0, marks.lines.slice(start * LINE_STRIDE..));
                    pass.draw(0..6, 0..count as u32);
                }
                let (line_at, line_count) = cloud_line_span[cell.panel];
                if let (true, Some(buffer)) = (line_count > 0, self.cloud_lines.as_ref()) {
                    pass.set_vertex_buffer(0, buffer.slice(line_at * LINE_STRIDE..));
                    pass.draw(0..6, 0..line_count as u32);
                }
                let draws = &point_draws[cell.panel];
                if !draws.is_empty() {
                    pass.set_pipeline(&gpu.point_pipeline);
                    pass.set_bind_group(0, &self.uniform_groups[index], &[offset]);
                    for (start, count) in draws {
                        pass.set_vertex_buffer(
                            0,
                            marks.points.slice(u64::from(*start) * POINT_STRIDE..),
                        );
                        pass.draw(0..6, 0..*count);
                    }
                }
                let border_count = frames[index].1.len() as u32;
                if let (true, Some(buffer)) = (border_count > 0, self.frame_buf.as_ref()) {
                    pass.set_pipeline(&gpu.line_pipeline);
                    pass.set_bind_group(0, &self.uniform_groups[index], &[offset]);
                    pass.set_vertex_buffer(0, buffer.slice(frame_cursor * LINE_STRIDE..));
                    pass.draw(0..6, 0..border_count);
                }
                frame_cursor += u64::from(border_count);
                pass.set_scissor_rect(0, 0, width, height);
                let (ramp_n, tick_n) = bar_ranges[index];
                if let (true, Some(buffer)) = (ramp_n + tick_n > 0, self.color_buf.as_ref()) {
                    pass.set_pipeline(&gpu.quad_pipeline);
                    pass.set_bind_group(0, &self.uniform_groups[index], &[offset]);
                    pass.set_bind_group(2, volume, &[]);
                    if ramp_n > 0 {
                        // A dose plane without a tagged slice quad still owns
                        // the atlas — its last row is the ramp the bar reads.
                        if let Some(texture) = dose_heat_index(self, cell.panel).or(self.dose_atlas)
                        {
                            pass.set_bind_group(1, &marks.heats[texture].group, &[]);
                            pass.set_vertex_buffer(0, buffer.slice(color_cursor * QUAD_STRIDE..));
                            pass.draw(0..6, 0..1);
                        }
                        color_cursor += 1;
                    }
                    if tick_n > 0 {
                        pass.set_bind_group(1, &gpu.white_group, &[]);
                        pass.set_vertex_buffer(0, buffer.slice(color_cursor * QUAD_STRIDE..));
                        pass.draw(0..6, 0..tick_n);
                        color_cursor += u64::from(tick_n);
                    }
                }
                let text_count = labels[index].len() as u32;
                if let (true, Some(buffer)) = (text_count > 0, self.text_buf.as_ref()) {
                    pass.set_pipeline(&gpu.text_pipeline);
                    pass.set_bind_group(0, &self.uniform_groups[index], &[offset]);
                    pass.set_bind_group(1, &gpu.atlas_group, &[]);
                    pass.set_vertex_buffer(0, buffer.slice(text_cursor * GLYPH_STRIDE..));
                    pass.draw(0..6, 0..text_count);
                }
                text_cursor += u64::from(text_count);
            }
        }
        Ok(encoder)
    }

    fn ensure_uniforms(&mut self, gpu: &PlotGpu, count: usize) {
        let needed = (count.max(1) * 256) as u64;
        if self
            .uniform_buf
            .as_ref()
            .is_some_and(|buffer| buffer.size() >= needed)
            && self.uniform_groups.len() == count
        {
            return;
        }
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: needed,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.uniform_groups = (0..count)
            .map(|_| uniform_group(&gpu.device, &gpu.uniform_layout, &buffer))
            .collect();
        self.uniform_buf = Some(buffer);
    }

    /// Keep heatmap textures when the pixels did not change.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn keep_heatmaps(&mut self, mut previous: Plot) {
        if previous.marks.heatmaps != self.marks.heatmaps
            || previous.marks.heatmap_size != self.marks.heatmap_size
            || previous.heat_revision != previous.heat_uploaded
            || previous.ramp_dirty
        {
            return;
        }
        if let Some(gpu) = previous.gpu.take() {
            self.kept_heats = Some(gpu.heats);
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn line_marks(&self) -> &[LineRec] {
        &self.marks.lines
    }

    pub(crate) fn carry_lines(&mut self, token: u64, reuse: bool, prefix: u32) {
        self.line_token = token;
        self.reuse_lines = reuse;
        self.line_prefix = prefix;
    }

    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub(crate) fn needs_cached_lines(&self) -> bool {
        self.reuse_lines
    }

    /// Keep trace lines from `previous` and append this payload's tail.
    ///
    /// Returns an error before it changes `previous` when the cache does not match.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub(crate) fn adopt_lines(
        &mut self,
        previous: &mut Plot,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(), String> {
        if !self.reuse_lines {
            return Ok(());
        }
        let prefix = self.line_prefix as usize;
        if self.line_token == 0
            || self.line_token != previous.line_token
            || previous.marks.lines.len() < prefix
        {
            self.pending_guides.clear();
            return Err("plot lines are not in the previous picture".into());
        }
        let suffix = self
            .encoded
            .as_mut()
            .map(|encoded| std::mem::take(&mut encoded.lines))
            .unwrap_or_default();
        let offset = u64::from(self.line_prefix) * LINE_STRIDE;
        let gpu_holds_prefix = previous
            .gpu
            .as_ref()
            .is_some_and(|gpu| gpu.lines.size() >= offset);
        if gpu_holds_prefix {
            self.kept_line_buf = Some(reuse_line_buffer(previous, device, queue, offset, &suffix));
            self.splice_cached_lines(previous);
            return Ok(());
        }
        let stitched = stitched_line_bytes(previous, offset as usize, &suffix).or_else(|| {
            // The previous adopt may have emptied encoded.lines into
            // kept_line_buf before its first render — the spliced records
            // still hold the prefix.
            let mut bytes = encode_lines(&previous.marks.lines[..prefix]);
            bytes.extend_from_slice(&suffix);
            Some(bytes)
        });
        if let Some(bytes) = stitched {
            if let Some(encoded) = self.encoded.as_mut() {
                encoded.lines = bytes;
            }
            self.splice_cached_lines(previous);
            return Ok(());
        }
        self.pending_guides.clear();
        Err("plot lines are not in the previous picture".into())
    }

    #[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
    pub(crate) fn splice_cached_lines(&mut self, previous: &mut Plot) {
        let prefix = self.line_prefix as usize;
        let suffix = std::mem::take(&mut self.marks.lines);
        let mut lines = std::mem::take(&mut previous.marks.lines);
        lines.truncate(prefix);
        lines.extend(suffix);
        self.marks.lines = lines;
        if self.dose.is_some() && !self.pending_guides.is_empty() {
            for (index, start, count) in std::mem::take(&mut self.pending_guides) {
                if let Some(guides) = self.guides.get_mut(index) {
                    *guides = self
                        .marks
                        .lines
                        .get(start..start + count)
                        .map(<[LineRec]>::to_vec)
                        .unwrap_or_default();
                }
            }
            self.refresh_dose_overlay();
        }
    }

    fn flush_ramp(&mut self, queue: &wgpu::Queue) {
        if !self.ramp_dirty {
            return;
        }
        self.ramp_dirty = false;
        let Some(index) = self.dose_atlas else {
            return;
        };
        let Some((cols, rows)) = self.marks.heatmap_size.get(index).copied() else {
            return;
        };
        if rows == 0 {
            return;
        }
        let row_bytes = (cols * 4) as usize;
        let start = (rows as usize - 1) * row_bytes;
        let Some(row) = self
            .marks
            .heatmaps
            .get(index)
            .and_then(|pixels| pixels.get(start..start + row_bytes))
            .map(<[u8]>::to_vec)
        else {
            return;
        };
        let Some(texture) = self
            .gpu
            .as_ref()
            .and_then(|gpu| gpu.heats.get(index))
            .map(|heat| &heat.texture)
        else {
            return;
        };
        write_rgba_row(queue, texture, &row, cols, rows - 1);
    }

    fn ensure_uploaded(&mut self, gpu: &PlotGpu) -> Result<(), GpuError> {
        if self.gpu.is_some() {
            return Ok(());
        }
        let heats = if let Some(heats) = self.kept_heats.take() {
            heats
        } else {
            // Validate every heatmap before any upload: write_texture stages
            // into queue memory and only flushes at submit, so failing on a
            // later texture strands the earlier writes — and every retry of
            // this frame restages them again.
            let limit = gpu.device.limits().max_texture_dimension_2d.max(1);
            if let Some((cols, rows)) = self
                .marks
                .heatmap_size
                .iter()
                .copied()
                .find(|(cols, rows)| *cols > limit || *rows > limit)
            {
                return Err(GpuError::Message(format!(
                    "heatmap {cols}x{rows} exceeds the 2D texture limit {limit}"
                )));
            }
            self.marks
                .heatmaps
                .iter()
                .zip(&self.marks.heatmap_size)
                .map(|(pixels, (cols, rows))| {
                    let texture =
                        upload_rgba(&gpu.device, &gpu.queue, pixels.as_slice(), *cols, *rows)?;
                    let group =
                        textured_group(&gpu.device, &gpu.textured_layout, &texture, &gpu.sampler);
                    Ok(HeatGpu { group, texture })
                })
                .collect::<Result<Vec<_>, GpuError>>()?
        };
        let kept_lines = self.kept_line_buf.take();
        let (lines, points, quads) = if let Some(encoded) = self.encoded.take() {
            (encoded.lines, encoded.points, encoded.quads)
        } else {
            (
                encode_lines(&self.marks.lines),
                encode_points(&self.marks.points),
                encode_quads(&self.marks.quads),
            )
        };
        let lines = if let Some(buffer) = kept_lines {
            buffer
        } else {
            upload_buffer(&gpu.device, &gpu.queue, "lines", &lines)
        };
        self.gpu = Some(GpuMarks {
            lines,
            points: upload_buffer(&gpu.device, &gpu.queue, "points", &points),
            quads: upload_buffer(&gpu.device, &gpu.queue, "quads", &quads),
            heats,
        });
        self.mark_uploads += 1;
        self.heat_uploaded = self.heat_revision;
        Ok(())
    }

    fn ensure_volume(&mut self, gpu: &PlotGpu) -> Result<(), GpuError> {
        if let Some(message) = &self.volume_failed {
            return Err(GpuError::Message(message.clone()));
        }
        let result = self.ensure_volume_inner(gpu);
        if let Err(GpuError::Message(message)) = &result {
            self.volume_failed = Some(message.clone());
        }
        result
    }

    fn ensure_volume_inner(&mut self, gpu: &PlotGpu) -> Result<(), GpuError> {
        if self.volume_draw.is_some() || self.dose.is_none() {
            return Ok(());
        }
        // upload_dose_f16 adds a 4-texel border on every axis — the limit
        // applies to the texture, not the grid.
        let limit = gpu
            .device
            .limits()
            .max_texture_dimension_3d
            .saturating_sub(4)
            .max(1);
        let grid = self.dose.as_ref().unwrap();
        // integral_planes is quadratic in the ORIGINAL shape (the pooled
        // downsample below doesn't shrink it) — check the 2D limit before
        // allocating the 3D textures, or a too-wide grid retries the whole
        // upload every frame.
        {
            let [nx, ny, nz] = grid.volume.shape;
            let limit = gpu.device.limits().max_texture_dimension_2d as usize;
            if nx.max(ny) > limit || ny + nz + nz > limit {
                return Err(GpuError::Message(
                    "the integral plane layout exceeds the 2D texture limit".into(),
                ));
            }
        }
        let max_axis = grid.volume.shape.iter().copied().max().unwrap_or(1);
        let (dose_tex, brick_tex, origin, spacing, line_scale, shape) = if max_axis
            <= limit as usize
        {
            let lattice = grid
                .lattice_f16
                .get_or_init(|| f16_lattice(&grid.volume.values, grid.volume.shape));
            let dose_tex = upload_dose_f16(&gpu.device, &gpu.queue, lattice, grid.volume.shape)?;
            let brick_tex = upload_r32_3d(
                &gpu.device,
                &gpu.queue,
                grid.bricks.as_slice(),
                grid.brick_shape,
            )?;
            (
                dose_tex,
                brick_tex,
                grid.volume.origin,
                grid.volume.spacing,
                grid.line_scale,
                [
                    grid.volume.shape[0] as f32,
                    grid.volume.shape[1] as f32,
                    grid.volume.shape[2] as f32,
                ],
            )
        } else {
            let pooled = pool_volume(&grid.volume, limit);
            let scan = scan_kit_core::scan_volume(&pooled);
            let dose_tex = upload_dose_f16(
                &gpu.device,
                &gpu.queue,
                &f16_lattice(&pooled.values, pooled.shape),
                pooled.shape,
            )?;
            let brick_tex = upload_r32_3d(&gpu.device, &gpu.queue, &scan.bricks, scan.brick_shape)?;
            (
                dose_tex,
                brick_tex,
                pooled.origin,
                pooled.spacing,
                scan.line_scale,
                [
                    pooled.shape[0] as f32,
                    pooled.shape[1] as f32,
                    pooled.shape[2] as f32,
                ],
            )
        };
        let (planes, plane_w, plane_h) = integral_planes(grid);
        let integral_tex = upload_r32_2d(&gpu.device, &gpu.queue, &planes, plane_w, plane_h)?;
        let group = volume_group(
            &gpu.device,
            &gpu.volume_layout,
            &gpu.sampler,
            &dose_tex,
            &brick_tex,
            &integral_tex,
        );
        self.volume_draw = Some(VolumeDraw {
            group,
            origin,
            spacing,
            line_scale,
            shape,
        });
        Ok(())
    }

    fn sync_heatmaps(&mut self, queue: &wgpu::Queue) {
        if self.heat_revision == self.heat_uploaded {
            return;
        }
        let indices: Vec<usize> = self
            .marks
            .panels
            .iter()
            .flat_map(|batch| &batch.clouds)
            .filter_map(|cloud| cloud.heatmap.map(|index| index as usize))
            .collect();
        let jobs: Vec<(usize, Arc<Vec<u8>>, u32, u32)> = indices
            .into_iter()
            .filter_map(|index| {
                let pixels = self.marks.heatmaps.get(index)?.clone();
                let &(cols, rows) = self.marks.heatmap_size.get(index)?;
                Some((index, pixels, cols, rows))
            })
            .collect();
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        for (index, pixels, cols, rows) in jobs {
            let Some(heat) = gpu.heats.get(index) else {
                continue;
            };
            write_rgba(queue, &heat.texture, pixels.as_slice(), cols, rows);
        }
        self.heat_uploaded = self.heat_revision;
    }

    fn upload_live(
        &mut self,
        gpu: &PlotGpu,
        width: u32,
        height: u32,
    ) -> (Vec<(u64, u64)>, Vec<(u64, u64)>, Vec<u64>) {
        let layout = self.layout(width, height);
        for cell in &layout {
            let matrix = self.view_matrix(cell.panel, &cell.plot, width as f32, height as f32);
            stamp_panel_dashes(&mut self.live, cell.panel, matrix, width, height);
        }
        let panels = self.marks.panels.len();
        let mut quad_span = vec![(0u64, 0u64); panels];
        let mut line_span = vec![(0u64, 0u64); panels];
        let mut grounds = vec![0u64; panels];
        let mut quad_bytes = Vec::new();
        let mut line_bytes = Vec::new();
        let mut quads = 0u64;
        let mut lines = 0u64;
        for panel in 0..panels {
            let quad_at = quads;
            let line_at = lines;
            for cloud in self
                .live
                .iter()
                .filter(|cloud| cloud.panel == panel && cloud.crosshair)
            {
                quad_bytes.extend(encode_quads(&cloud.quads));
                quads += cloud.quads.len() as u64;
            }
            grounds[panel] = quads - quad_at;
            for cloud in self
                .live
                .iter()
                .filter(|cloud| cloud.panel == panel && !cloud.crosshair)
            {
                quad_bytes.extend(encode_quads(&cloud.quads));
                quads += cloud.quads.len() as u64;
            }
            for cloud in self.live.iter().filter(|cloud| cloud.panel == panel) {
                line_bytes.extend(encode_lines(&cloud.lines));
                lines += cloud.lines.len() as u64;
            }
            quad_span[panel] = (quad_at, quads - quad_at);
            line_span[panel] = (line_at, lines - line_at);
        }
        write_grow(&gpu.device, &gpu.queue, &mut self.cloud_quads, &quad_bytes);
        write_grow(&gpu.device, &gpu.queue, &mut self.cloud_lines, &line_bytes);
        (quad_span, line_span, grounds)
    }

    #[cfg(test)]
    fn project_data(&self, panel: usize, x: f32, y: f32, width: u32, height: u32) -> [f32; 2] {
        let layout = self.layout(width, height);
        let cell = &layout[panel];
        let matrix = self.view_camera(panel, &cell.plot).clip_from_data(
            cell.plot,
            width as f32,
            height as f32,
        );
        project(matrix, [x, y, 0.0], width as f32, height as f32)
    }

    /// Slice windows grow so a millimetre matches on both axes. Other panels keep their camera.
    fn view_camera(&self, panel: usize, plot: &PlotRect) -> Camera {
        let camera = self.cameras[panel];
        let spatial = self
            .panels
            .get(panel)
            .and_then(|item| dose_plane(&item.title))
            .is_some_and(|plane| plane < 3);
        if !spatial {
            return camera;
        }
        let turns = self.turns.get(panel).copied().unwrap_or(0);
        fit_domain(camera, plot, turns)
    }

    /// Paint the ramp's zero across each slice window and run that crosshair to
    /// the window. The volume quad stays on the lattice.
    fn fit_slice_chrome(&mut self, layout: &[Cell]) {
        if self.dose.is_none() {
            return;
        }
        let jobs: Vec<(usize, Camera, [f32; 4])> = layout
            .iter()
            .filter_map(|cell| {
                let plane = cell_plane(self, cell).filter(|plane| *plane < 3)?;
                let camera = self.view_camera(cell.panel, &cell.plot);
                let integral = self.integral.get(cell.panel).copied().unwrap_or(false);
                let color = slice_zero(self.dose.as_ref()?, integral, plane);
                Some((cell.panel, camera, color))
            })
            .collect();
        for (panel, camera, color) in jobs {
            for cloud in self
                .live
                .iter_mut()
                .filter(|cloud| cloud.panel == panel && cloud.crosshair)
            {
                for line in &mut cloud.lines {
                    extend_crosshair(line, camera);
                }
                cloud.quads.clear();
                cloud.quads.push(QuadRec {
                    a: [camera.xmin, camera.ymin],
                    b: [camera.xmax, camera.ymax],
                    c: None,
                    heat: 0.0,
                    color,
                    id: 0,
                    heatmap: None,
                });
            }
        }
    }
}

/// Panel frames without their series. The marks carry the series.
pub(crate) fn header_panels(panels: &[Panel]) -> Vec<Panel> {
    // serde_json writes NaN/inf as null, which the payload decoder refuses —
    // a non-finite extent would sink the whole frame.
    let finite = |value: f32| {
        if value.is_finite() {
            value
        } else {
            0.0
        }
    };
    panels
        .iter()
        .map(|panel| Panel {
            title: panel.title.clone(),
            y_label: panel.y_label.clone(),
            x_label: panel.x_label.clone(),
            xmin: finite(panel.xmin),
            xmax: finite(panel.xmax),
            ymin: finite(panel.ymin),
            ymax: finite(panel.ymax),
            series: Vec::new(),
            x_labels: panel.x_labels.clone(),
            equal: panel.equal,
            orbit: panel.orbit,
            zmin: finite(panel.zmin),
            zmax: finite(panel.zmax),
            z_label: panel.z_label.clone(),
        })
        .collect()
}

fn orient_px(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn is_top_left_px(a: [f32; 2], b: [f32; 2]) -> bool {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    dy > 0.0 || (dy == 0.0 && dx < 0.0)
}

fn same_side_px(w: f32, area: f32, a: [f32; 2], b: [f32; 2]) -> bool {
    if w * area > 0.0 {
        return true;
    }
    if w != 0.0 {
        return false;
    }
    if area > 0.0 {
        is_top_left_px(a, b)
    } else {
        is_top_left_px(b, a)
    }
}

/// Screen y grows down. Matches `owns_pixel` in the plot shader: a shared edge
/// belongs to one triangle, so a transparent fill is not composited twice.
fn owns_pixel_px(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let area = orient_px(a, b, c);
    if area == 0.0 {
        return false;
    }
    same_side_px(orient_px(a, b, p), area, a, b)
        && same_side_px(orient_px(b, c, p), area, b, c)
        && same_side_px(orient_px(c, a, p), area, c, a)
}

fn segment_distance(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let len2 = (ab[0] * ab[0] + ab[1] * ab[1]).max(1.0e-4);
    let t = (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len2).clamp(0.0, 1.0);
    let dx = p[0] - (a[0] + ab[0] * t);
    let dy = p[1] - (a[1] + ab[1] * t);
    (dx * dx + dy * dy).sqrt()
}

/// Device, pipelines, and the glyph atlas for one color format.
pub(crate) struct PlotGpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub format: wgpu::TextureFormat,
    uniform_layout: wgpu::BindGroupLayout,
    textured_layout: wgpu::BindGroupLayout,
    volume_layout: wgpu::BindGroupLayout,
    line_pipeline: wgpu::RenderPipeline,
    point_pipeline: wgpu::RenderPipeline,
    quad_pipeline: wgpu::RenderPipeline,
    text_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    white_group: wgpu::BindGroup,
    atlas_group: wgpu::BindGroup,
    empty_volume: wgpu::BindGroup,
    // The views inside the groups borrow these textures.
    #[allow(dead_code)]
    white: wgpu::Texture,
    #[allow(dead_code)]
    atlas_tex: wgpu::Texture,
}

impl PlotGpu {
    pub(crate) fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        format: wgpu::TextureFormat,
    ) -> Result<Self, GpuError> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("plot"),
            source: wgpu::ShaderSource::Wgsl(PLOT_SHADER.into()),
        });
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uniform"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: Some(NonZeroU64::new(UNIFORM_BYTES as u64).unwrap()),
                },
                count: None,
            }],
        });
        let textured_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let line_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lines"),
            bind_group_layouts: &[Some(&uniform_layout)],
            immediate_size: 0,
        });
        let shaded_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shaded"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&textured_layout)],
            immediate_size: 0,
        });
        let volume_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dose-volume"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let quad_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quads"),
            bind_group_layouts: &[
                Some(&uniform_layout),
                Some(&textured_layout),
                Some(&volume_layout),
            ],
            immediate_size: 0,
        });
        let make = |layout: &wgpu::PipelineLayout,
                    vs: &str,
                    fs: &str,
                    buffer: wgpu::VertexBufferLayout<'_>| {
            pipeline(&device, &shader, layout, vs, fs, &[Some(buffer)], format)
        };
        let line_pipeline = make(&line_layout, "vs_line", "fs_line", line_vertex());
        let point_pipeline = make(&line_layout, "vs_point", "fs_point", point_vertex());
        let quad_pipeline = make(&quad_layout, "vs_quad", "fs_quad", quad_vertex());
        let text_pipeline = make(&shaded_layout, "vs_text", "fs_text", text_vertex());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("plot"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let font = atlas();
        let atlas_tex = upload_r8(&device, &queue, &font.pixels, font.size, font.size)?;
        let white = upload_r8(&device, &queue, &[255], 1, 1)?;
        let atlas_group = textured_group(&device, &textured_layout, &atlas_tex, &sampler);
        let white_group = textured_group(&device, &textured_layout, &white, &sampler);
        let empty_dose =
            upload_dose_f16(&device, &queue, &f16_lattice(&[0.0], [1, 1, 1]), [1, 1, 1])?;
        let empty_brick = upload_r32_3d(&device, &queue, &[0.0], [1, 1, 1])?;
        let empty_integral = upload_r32_2d(&device, &queue, &[0.0], 1, 1)?;
        let empty_volume = volume_group(
            &device,
            &volume_layout,
            &sampler,
            &empty_dose,
            &empty_brick,
            &empty_integral,
        );
        Ok(Self {
            device,
            queue,
            format,
            uniform_layout,
            textured_layout,
            volume_layout,
            line_pipeline,
            point_pipeline,
            quad_pipeline,
            text_pipeline,
            sampler,
            white_group,
            atlas_group,
            empty_volume,
            white,
            atlas_tex,
        })
    }
}

fn pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    vs: &str,
    fs: &str,
    buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(vs),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs),
            compilation_options: Default::default(),
            buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

// Byte strides keep the per-mark `id` word. Only CPU picking reads it.
const _: () = assert!(fits(&LINE_ATTRS, LINE_STRIDE));
const _: () = assert!(fits(&POINT_ATTRS, POINT_STRIDE));
const _: () = assert!(fits(&QUAD_ATTRS, QUAD_STRIDE));
const _: () = assert!(fits(&TEXT_ATTRS, GLYPH_STRIDE));

const fn fits(attrs: &[wgpu::VertexAttribute], stride: u64) -> bool {
    let mut index = 0;
    while index < attrs.len() {
        if attrs[index].offset + attrs[index].format.size() > stride {
            return false;
        }
        index += 1;
    }
    true
}

const LINE_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    0 => Float32x4,
    1 => Float32x4,
    2 => Float32x4,
    3 => Float32,
];
const POINT_ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
    0 => Float32x4,
    1 => Float32x4,
];
const QUAD_ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![
    0 => Float32x4,
    1 => Float32x4,
    2 => Float32x4,
];
const TEXT_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    0 => Float32x4,
    1 => Float32x4,
    2 => Float32x4,
    3 => Float32x4,
];

fn line_vertex() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: LINE_STRIDE,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &LINE_ATTRS,
    }
}

fn point_vertex() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: POINT_STRIDE,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &POINT_ATTRS,
    }
}

fn quad_vertex() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: QUAD_STRIDE,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &QUAD_ATTRS,
    }
}

fn text_vertex() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: GLYPH_STRIDE,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &TEXT_ATTRS,
    }
}

pub(crate) fn build_marks(panels: &[Panel]) -> Marks {
    build_marks_inner(panels, false)
}

/// Guides and other marks, with polyline samples counted but not stored.
///
/// The caller already has those line records. Batch ranges still address the
/// full buffer, prefix first.
pub(crate) fn build_marks_without_polylines(panels: &[Panel]) -> Marks {
    build_marks_inner(panels, true)
}

fn build_marks_inner(panels: &[Panel], skip_polylines: bool) -> Marks {
    let mut lines = Vec::new();
    let mut points = Vec::new();
    let mut quads = Vec::new();
    let mut heatmaps = Vec::new();
    let mut heatmap_size = Vec::new();
    let mut batches = Vec::new();
    let mut next_id = 1u32;
    let mut cursor = 0u32;
    for panel in panels {
        let line_start = cursor;
        let point_start = points.len() as u32;
        let quad_start = quads.len() as u32;
        let mut point_runs = Vec::new();
        let mut line_runs = Vec::new();
        let mut pending = Vec::new();
        let contour_live = hides_polylines(panel);
        let mut fill_color = [0.8, 0.8, 0.8, 0.13];
        let mut line_color = [0.8, 0.8, 0.8, 0.0];
        let mut line_thickness = 1.0f32;
        let mut last_heat: Option<usize> = None;
        let mut last_ramp = 0u8;
        let mut last_color = [1.0, 1.0, 1.0, 1.0];
        let mut last_lo = 0.0f32;
        let mut last_hi = 0.0f32;
        let mut last_cols = 0u32;
        let mut last_rows = 0u32;
        let mut clouds = Vec::new();
        for series in &panel.series {
            let id = next_id;
            next_id = next_id.saturating_add(1);
            match series {
                Series::Polyline {
                    xs,
                    ys,
                    color,
                    thickness,
                } => {
                    if contour_live {
                        line_color = *color;
                        line_thickness = *thickness;
                        continue;
                    }
                    let start = cursor;
                    let added = if skip_polylines {
                        polyline_segments(xs, ys)
                    } else {
                        let before = lines.len();
                        push_polyline(&mut lines, xs, ys, *color, *thickness, id);
                        (lines.len() - before) as u32
                    };
                    cursor = cursor.saturating_add(added);
                    if added > 0 {
                        // `start` addresses the full buffer (prefix included),
                        // so test the source x order instead of the records.
                        let monotonic = xs.windows(2).all(|pair| pair[0] <= pair[1]);
                        line_runs.push(LineRun {
                            start,
                            count: added,
                            monotonic,
                        });
                    }
                }
                Series::Guide {
                    xs,
                    ys,
                    color,
                    thickness,
                } => {
                    let start = cursor;
                    let before = lines.len();
                    push_polyline(&mut lines, xs, ys, *color, *thickness, id);
                    let added = (lines.len() - before) as u32;
                    cursor = cursor.saturating_add(added);
                    if added > 0 {
                        line_runs.push(LineRun {
                            start,
                            count: added,
                            monotonic: false,
                        });
                    }
                }
                Series::Points {
                    xs,
                    ys,
                    color,
                    radius,
                    times,
                    zs,
                } => {
                    let before = points.len() as u32;
                    push_points(&mut points, xs, ys, zs, times, *color, *radius, id, panel);
                    let count = points.len() as u32 - before;
                    if count > 0 {
                        point_runs.push(PointRun {
                            start: before,
                            count,
                            timed: !times.is_empty(),
                            source: false,
                        });
                    }
                }
                Series::Bars {
                    edges,
                    counts,
                    color,
                } => {
                    let baseline = if panel.ymin <= 0.0 && panel.ymax >= 0.0 {
                        0.0
                    } else {
                        panel.ymin
                    };
                    for (index, count) in counts.iter().copied().enumerate() {
                        let (Some(left), Some(right)) =
                            (edges.get(index).copied(), edges.get(index + 1).copied())
                        else {
                            continue;
                        };
                        if left.is_finite() && right.is_finite() && count.is_finite() {
                            quads.push(solid_quad([left, baseline], [right, count], *color, id));
                        }
                    }
                }
                Series::Rects { x, y, w, h, color } => {
                    for (((left, bottom), width), height) in x.iter().zip(y).zip(w).zip(h) {
                        if left.is_finite()
                            && bottom.is_finite()
                            && width.is_finite()
                            && height.is_finite()
                        {
                            quads.push(solid_quad(
                                [*left, *bottom],
                                [*left + *width, *bottom + *height],
                                *color,
                                id,
                            ));
                        }
                    }
                }
                Series::Triangles { xs, ys, color } => {
                    if contour_live {
                        fill_color = *color;
                        continue;
                    }
                    let mut index = 0;
                    while index + 2 < xs.len() && index + 2 < ys.len() {
                        let corners = [
                            (xs[index], ys[index]),
                            (xs[index + 1], ys[index + 1]),
                            (xs[index + 2], ys[index + 2]),
                        ];
                        index += 3;
                        if corners.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
                            quads.push(QuadRec {
                                a: [corners[0].0, corners[0].1],
                                b: [corners[1].0, corners[1].1],
                                c: Some([corners[2].0, corners[2].1]),
                                heat: 0.0,
                                color: *color,
                                id,
                                heatmap: None,
                            });
                        }
                    }
                }
                Series::Heatmap {
                    values,
                    cols,
                    rows,
                    ramp,
                    color,
                    lo,
                    hi,
                } => {
                    if *cols == 0 || *rows == 0 {
                        continue;
                    }
                    let pixels = heatmap_bytes(values, *cols, *rows, *ramp, *color, *lo, *hi);
                    if pixels.is_empty() {
                        continue;
                    }
                    pending.push((heatmaps.len(), id, 1.0, *color));
                    heatmaps.push(Arc::new(pixels));
                    heatmap_size.push((*cols, *rows));
                    last_heat = Some(heatmaps.len() - 1);
                    last_ramp = *ramp;
                    last_color = *color;
                    last_lo = *lo;
                    last_hi = *hi;
                    last_cols = *cols;
                    last_rows = *rows;
                }
                Series::Cloud {
                    xs,
                    ys,
                    times,
                    x0,
                    x1,
                    y0,
                    y1,
                    style,
                    cutoff,
                } => {
                    let before = points.len() as u32;
                    push_points(&mut points, xs, ys, &[], times, [0.0; 4], 0.0, id, panel);
                    let count = points.len() as u32 - before;
                    if count == 0 {
                        continue;
                    }
                    point_runs.push(PointRun {
                        start: before,
                        count,
                        timed: !times.is_empty(),
                        source: true,
                    });
                    let heatmap = (*style == CloudStyle::Density)
                        .then_some(last_heat)
                        .flatten();
                    clouds.push(CloudBatch {
                        start: before,
                        count,
                        x0: *x0,
                        x1: *x1,
                        y0: *y0,
                        y1: *y1,
                        cols: last_cols,
                        rows: last_rows,
                        style: *style,
                        cutoff: *cutoff,
                        heatmap: heatmap.map(|index| index as u32),
                        ramp: last_ramp,
                        color: last_color,
                        lo: last_lo,
                        hi: last_hi,
                        fill: fill_color,
                        line: line_color,
                        thickness: line_thickness,
                        id,
                    });
                }
            }
        }
        let quad_count = quads.len() as u32 - quad_start;
        let mut heats = Vec::new();
        for (texture, id, heat, color) in pending {
            let start = quads.len() as u32;
            quads.push(QuadRec {
                a: [panel.xmin, panel.ymin],
                b: [panel.xmax, panel.ymax],
                c: None,
                heat,
                color,
                id,
                heatmap: Some(texture),
            });
            heats.push((start, texture));
        }
        batches.push(PanelBatch {
            line_start,
            line_count: cursor - line_start,
            point_start,
            point_count: points.len() as u32 - point_start,
            quad_start,
            quad_count,
            heats,
            point_runs,
            line_runs,
            clouds,
        });
    }
    if !skip_polylines {
        debug_assert_eq!(cursor, lines.len() as u32);
    }
    Marks {
        lines,
        points,
        quads,
        heatmaps,
        heatmap_size,
        panels: batches,
    }
}

fn solid_quad(a: [f32; 2], b: [f32; 2], color: [f32; 4], id: u32) -> QuadRec {
    QuadRec {
        a,
        b,
        c: None,
        heat: 0.0,
        color,
        id,
        heatmap: None,
    }
}

#[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
/// Raw x extent and the padded y extent of one panel's strokes inside `[lo, hi]`.
///
/// Each monotonic stroke is sorted by x, so the window is a binary search plus
/// the samples that fall inside it. `runs` addresses `lines`. An empty `runs`
/// scans `lines` by series id, which is the panel slice from an older payload.
fn follow_span(
    lines: &[LineRec],
    runs: &[LineRun],
    lo: f32,
    hi: f32,
) -> Option<(f32, f32, f32, f32)> {
    let mut x_lo = f32::MAX;
    let mut x_hi = f32::MIN;
    let mut y_lo = f32::MAX;
    let mut y_hi = f32::MIN;
    let mut absorb = |series: &[LineRec]| {
        let (first, stop) = window_range(series, lo, hi);
        if first >= stop {
            return;
        }
        let mut ys = Vec::new();
        let mut previous: Option<[f32; 3]> = None;
        for line in &series[first..stop] {
            if previous != Some(line.a) {
                take_vertex(&mut ys, &mut x_lo, &mut x_hi, line.a, lo, hi);
            }
            take_vertex(&mut ys, &mut x_lo, &mut x_hi, line.b, lo, hi);
            previous = Some(line.b);
        }
        if let Some((low, high)) = robust_limits(&ys) {
            y_lo = y_lo.min(low);
            y_hi = y_hi.max(high);
        }
    };
    if runs.is_empty() {
        let mut index = 0;
        while index < lines.len() {
            if lines[index].id == 0 {
                index += 1;
                continue;
            }
            let id = lines[index].id;
            let start = index;
            let mut end = index;
            while end + 1 < lines.len() && lines[end + 1].id == id {
                end += 1;
            }
            // window_range binary-searches on x — only valid when the stroke
            // is sorted, the same gate the runs path applies via run.monotonic.
            let monotonic = lines[start..=end]
                .windows(2)
                .all(|pair| pair[0].a[0] <= pair[1].a[0])
                && lines[start..=end].iter().all(|line| line.a[0] <= line.b[0]);
            if monotonic {
                absorb(&lines[start..=end]);
            }
            index = end + 1;
        }
    } else {
        for run in runs {
            if !run.monotonic || run.count == 0 {
                continue;
            }
            let Some(series) =
                lines.get(run.start as usize..run.start as usize + run.count as usize)
            else {
                continue;
            };
            absorb(series);
        }
    }
    (x_lo <= x_hi && y_lo <= y_hi).then_some((x_lo, x_hi, y_lo, y_hi))
}

/// Half-open segment range of a monotonic stroke whose x overlaps `[lo, hi]`.
fn window_range(series: &[LineRec], lo: f32, hi: f32) -> (usize, usize) {
    let first = series.partition_point(|line| line.b[0] < lo);
    // A duplicated vertex NaNs line.a — and NaN <= hi is false, which
    // breaks the monotonic predicate partition_point requires. The
    // duplicate shares its endpoint, so read that instead.
    let stop = series.partition_point(|line| {
        let ax = if line.a[0].is_nan() {
            line.b[0]
        } else {
            line.a[0]
        };
        ax <= hi
    });
    (first, stop)
}

#[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
fn take_vertex(
    ys: &mut Vec<f32>,
    x_lo: &mut f32,
    x_hi: &mut f32,
    point: [f32; 3],
    lo: f32,
    hi: f32,
) {
    let x = point[0];
    let y = point[1];
    if !x.is_finite() || !y.is_finite() || x < lo || x > hi {
        return;
    }
    *x_lo = x_lo.min(x);
    *x_hi = x_hi.max(x);
    ys.push(y);
}

pub(crate) struct LineStamp {
    pub token: u64,
    pub prefix: u32,
    pub reusable: bool,
}

/// Identity of the polyline samples. Guides are not part of it, so a scatter
/// crosshair can change without rebuilding the traces.
pub(crate) fn line_stamp(panels: &[Panel]) -> LineStamp {
    let mut state = 0x9E37_79B1_85EB_CA87u64;
    let mut prefix = 0u32;
    // Series ordinals are baked into the reused bytes — every series in
    // every panel consumes one, so hidden panels and non-polylines still
    // advance the counter and a scene edit can't donate stale ids.
    let mut next_id = 1u32;
    for panel in panels {
        let hidden = hides_polylines(panel);
        for series in &panel.series {
            let id = next_id;
            next_id = next_id.saturating_add(1);
            if hidden {
                continue;
            }
            let Series::Polyline {
                xs,
                ys,
                color,
                thickness,
            } = series
            else {
                continue;
            };
            state = mix(state, u64::from(id));
            state = mix(state, xs.len() as u64);
            state = mix(state, ys.len() as u64);
            for value in xs.iter().chain(ys) {
                state = mix(state, u64::from(value.to_bits()));
            }
            for channel in color {
                state = mix(state, u64::from(channel.to_bits()));
            }
            state = mix(state, u64::from(thickness.to_bits()));
            prefix = prefix.saturating_add(polyline_segments(xs, ys));
        }
    }
    let reusable = prefix > 0 && polylines_are_prefix(panels);
    // The cached buffer can only splice a shared polyline prefix when the
    // previous scene was prefix-ordered too - baking the flag into the
    // token keeps an interleaved buffer (guides before polylines) from
    // donating its guide records as the "shared" prefix.
    LineStamp {
        token: mix(state, u64::from(reusable)).max(1),
        prefix,
        reusable,
    }
}

fn mix(state: u64, value: u64) -> u64 {
    state
        .wrapping_add(value)
        .wrapping_mul(0x517c_c1b7_2722_0a95)
}

fn polylines_are_prefix(panels: &[Panel]) -> bool {
    let mut seen_guide = false;
    for panel in panels {
        for series in &panel.series {
            match series {
                Series::Guide { .. } => seen_guide = true,
                Series::Polyline { .. } if seen_guide && !hides_polylines(panel) => return false,
                _ => {}
            }
        }
    }
    true
}

fn polyline_segments(xs: &[f32], ys: &[f32]) -> u32 {
    let mut prev = false;
    let mut count = 0u32;
    for (x, y) in xs.iter().zip(ys) {
        let finite = x.is_finite() && y.is_finite();
        if finite && prev {
            count = count.saturating_add(1);
        }
        prev = finite;
    }
    count
}

fn hides_polylines(panel: &Panel) -> bool {
    panel.series.iter().any(|series| {
        matches!(
            series,
            Series::Cloud {
                style: CloudStyle::Contour,
                ..
            }
        )
    })
}

fn window_points(points: &[PointRec], window: Option<(f32, f32)>) -> &[PointRec] {
    let Some((lo, hi)) = window else {
        return points;
    };
    let begin = points.partition_point(|point| point.time < lo);
    let end = begin + points[begin..].partition_point(|point| point.time <= hi);
    &points[begin..end]
}

fn samples_of(points: &[PointRec]) -> (Vec<f32>, Vec<f32>) {
    let mut xs = Vec::with_capacity(points.len());
    let mut ys = Vec::with_capacity(points.len());
    for point in points {
        xs.push(point.p[0]);
        ys.push(point.p[1]);
    }
    (xs, ys)
}

fn contour_geometry(
    series: &[Series],
    id: u32,
    fill: [f32; 4],
    line: [f32; 4],
    thickness: f32,
) -> (Vec<QuadRec>, Vec<LineRec>) {
    let mut quads = Vec::new();
    let mut lines = Vec::new();
    for series in series {
        match series {
            Series::Triangles { xs, ys, .. } => {
                let mut index = 0;
                while index + 2 < xs.len() && index + 2 < ys.len() {
                    let corners = [
                        (xs[index], ys[index]),
                        (xs[index + 1], ys[index + 1]),
                        (xs[index + 2], ys[index + 2]),
                    ];
                    index += 3;
                    if corners.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
                        quads.push(QuadRec {
                            a: [corners[0].0, corners[0].1],
                            b: [corners[1].0, corners[1].1],
                            c: Some([corners[2].0, corners[2].1]),
                            heat: 0.0,
                            color: fill,
                            id,
                            heatmap: None,
                        });
                    }
                }
            }
            Series::Polyline { xs, ys, .. } => {
                push_polyline(&mut lines, xs, ys, line, thickness, id);
            }
            _ => {}
        }
    }
    (quads, lines)
}

fn point_shown(time: f32, window: Option<(f32, f32)>) -> bool {
    let Some((lo, hi)) = window else {
        return true;
    };
    !time.is_finite() || (time >= lo && time <= hi)
}

/// Draw ranges for one panel. A timed run is sorted, so the playhead is one slice.
///
/// ponytail: a "before" window draws every sample up to the playhead. A
/// multi-minute dwell is one instanced draw of that prefix. If fill rate shows
/// up, decimate the visible slice into the 4096 grid and upload that.
fn visible_draws(
    points: &[PointRec],
    start: u32,
    count: u32,
    runs: &[PointRun],
    window: Option<(f32, f32)>,
) -> Vec<(u32, u32)> {
    // Batches can outlive their mark buffer (an unadopted reuse payload), so
    // every range is clamped to the records that actually exist.
    let total = points.len() as u32;
    let mut draws = Vec::new();
    if runs.is_empty() {
        let start = start.min(total);
        let count = count.min(total - start);
        if count > 0 {
            draws.push((start, count));
        }
        return draws;
    }
    for run in runs {
        if run.source {
            continue;
        }
        let (offset, shown) = if run.timed {
            let Some(range) =
                points.get(run.start as usize..run.start as usize + run.count as usize)
            else {
                continue;
            };
            if let Some((lo, hi)) = window {
                let begin = range.partition_point(|point| point.time < lo);
                let end = begin + range[begin..].partition_point(|point| point.time <= hi);
                (begin, (end - begin) as u32)
            } else {
                (0usize, run.count)
            }
        } else {
            (0usize, run.count)
        };
        // Saturate — a wrapping sum can alias small and pass the clamp.
        let start = run.start.saturating_add(offset as u32).min(total);
        let shown = shown.min(total - start);
        if shown > 0 {
            draws.push((start, shown));
        }
    }
    draws
}

/// Draw ranges for one panel's lines. A monotonic time trace is one slice.
///
/// ponytail: a "before" window draws every segment up to the playhead. A
/// multi-minute dwell is one instanced draw of that prefix per stroke. If fill
/// rate shows up, bin the slice to one extrema pair per pixel column and upload
/// that. The 1 s window is about a thousand segments and does not need it.
fn visible_line_draws(
    lines: &[LineRec],
    start: u32,
    count: u32,
    runs: &[LineRun],
    window: Option<(f32, f32)>,
) -> Vec<(u32, u32)> {
    let Some((lo, hi)) = window else {
        return full_line_draw(start, count);
    };
    if runs.is_empty() {
        return full_line_draw(start, count);
    }
    let mut draws = Vec::new();
    for run in runs {
        if run.count == 0 {
            continue;
        }
        if !run.monotonic {
            draws.push((run.start, run.count));
            continue;
        }
        let Some(series) = lines.get(run.start as usize..run.start as usize + run.count as usize)
        else {
            continue;
        };
        let (first, stop) = window_range(series, lo, hi);
        if first < stop {
            draws.push((run.start + first as u32, (stop - first) as u32));
        }
    }
    draws
}

fn full_line_draw(start: u32, count: u32) -> Vec<(u32, u32)> {
    if count == 0 {
        Vec::new()
    } else {
        vec![(start, count)]
    }
}

/// One sample per cell. Overlapping dots in a scatter upload and shade once.
///
/// ponytail: the grid is fixed when the payload is built, 4096 cells on each
/// axis of the panel range. A zoom that would split a cell still draws the
/// kept sample. Upgrade: retain the series and rebuild marks on camera change.
fn push_points(
    points: &mut Vec<PointRec>,
    xs: &[f32],
    ys: &[f32],
    zs: &[f32],
    times: &[f32],
    color: [f32; 4],
    radius: f32,
    id: u32,
    panel: &Panel,
) {
    if !times.is_empty() {
        let start = points.len();
        for (index, ((x, y), time)) in xs.iter().zip(ys).zip(times).enumerate() {
            let z = if zs.is_empty() {
                0.0
            } else {
                zs.get(index).copied().unwrap_or(f32::NAN)
            };
            if !x.is_finite() || !y.is_finite() || !z.is_finite() || !time.is_finite() {
                continue;
            }
            points.push(PointRec {
                p: [*x, *y, z],
                radius,
                color,
                id,
                time: *time,
            });
        }
        points[start..].sort_by(|left, right| left.time.total_cmp(&right.time));
        return;
    }
    let x0 = panel.xmin.min(panel.xmax);
    let y0 = panel.ymin.min(panel.ymax);
    let x_span = (panel.xmax - panel.xmin).abs().max(1.0e-12);
    let y_span = (panel.ymax - panel.ymin).abs().max(1.0e-12);
    let z0 = panel.zmin.min(panel.zmax);
    let z_span = (panel.zmax - panel.zmin).abs().max(1.0e-12);
    let mut occupied = HashSet::with_capacity(xs.len().min(POINT_CELLS as usize));
    for (index, (x, y)) in xs.iter().zip(ys).enumerate() {
        let z = if zs.is_empty() {
            0.0
        } else {
            zs.get(index).copied().unwrap_or(f32::NAN)
        };
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            continue;
        }
        let cell = (
            point_cell(*x, x0, x_span),
            point_cell(*y, y0, y_span),
            point_cell(z, z0, z_span),
        );
        if !occupied.insert(cell) {
            continue;
        }
        points.push(PointRec {
            p: [*x, *y, z],
            radius,
            color,
            id,
            time: f32::NAN,
        });
    }
}

fn point_cell(value: f32, origin: f32, span: f32) -> u32 {
    let t = ((value - origin) / span).clamp(0.0, 0.999_984);
    ((t * POINT_CELLS as f32) as u32).min(POINT_CELLS - 1)
}

/// Polyline and guide strokes, in series order, appended in the line-instance layout.
pub(crate) fn write_strokes(panels: &[Panel], out: &mut Vec<u8>) {
    let mut next_id = 1u32;
    for panel in panels {
        let hidden = hides_polylines(panel);
        for series in &panel.series {
            let id = next_id;
            next_id = next_id.saturating_add(1);
            match series {
                Series::Polyline {
                    xs,
                    ys,
                    color,
                    thickness,
                } if !hidden => {
                    write_polyline(out, xs, ys, *color, *thickness, id);
                }
                Series::Guide {
                    xs,
                    ys,
                    color,
                    thickness,
                } => {
                    write_polyline(out, xs, ys, *color, *thickness, id);
                }
                _ => {}
            }
        }
    }
}

/// Same segments as `push_polyline`, in the line-instance layout.
fn write_polyline(
    out: &mut Vec<u8>,
    xs: &[f32],
    ys: &[f32],
    color: [f32; 4],
    thickness: f32,
    id: u32,
) -> u32 {
    let n = xs.len().min(ys.len());
    let thick = thickness.max(1.0);
    if n >= 2
        && xs[..n]
            .iter()
            .zip(&ys[..n])
            .all(|(x, y)| x.is_finite() && y.is_finite())
    {
        return write_solid_run(out, &xs[..n], &ys[..n], color, thick, id);
    }
    let mut previous: Option<[f32; 2]> = None;
    let mut added = 0u32;
    out.reserve(n.saturating_sub(1) * LINE_STRIDE as usize);
    for (x, y) in xs[..n].iter().zip(&ys[..n]) {
        if !x.is_finite() || !y.is_finite() {
            previous = None;
            continue;
        }
        let point = [*x, *y];
        if let Some(start) = previous {
            // fill_solid NaN's a duplicated segment — the sparse path must
            // too or it would paint a dot and pick the invisible mark.
            let a = if start == point {
                [f32::NAN, f32::NAN, 0.0]
            } else {
                [start[0], start[1], 0.0]
            };
            push_line_word(
                out,
                &LineRec {
                    a,
                    b: [point[0], point[1], 0.0],
                    color,
                    thickness: thick,
                    id,
                    pattern: LINE_SOLID,
                    phase: 0.0,
                },
            );
            added = added.saturating_add(1);
        }
        previous = Some(point);
    }
    added
}

/// One solid segment per consecutive pair. `xs` and `ys` are finite and the same length.
fn write_solid_run(
    out: &mut Vec<u8>,
    xs: &[f32],
    ys: &[f32],
    color: [f32; 4],
    thickness: f32,
    id: u32,
) -> u32 {
    let count = xs.len() - 1;
    let stride = LINE_STRIDE as usize;
    let start = out.len();
    out.resize(start + count * stride, 0);
    let dest = &mut out[start..];
    let workers = stroke_workers(count);
    if workers == 1 {
        fill_solid(dest, xs, ys, color, thickness, id);
        return count as u32;
    }
    let chunk = count.div_ceil(workers);
    std::thread::scope(|scope| {
        for (index, part) in dest.chunks_mut(chunk * stride).enumerate() {
            let begin = index * chunk;
            let segs = part.len() / stride;
            let xs = &xs[begin..begin + segs + 1];
            let ys = &ys[begin..begin + segs + 1];
            scope.spawn(move || fill_solid(part, xs, ys, color, thickness, id));
        }
    });
    count as u32
}

fn stroke_workers(count: usize) -> usize {
    // Past a handful of writers the bytes are waiting on memory, not the CPU.
    if count < 50_000 {
        return 1;
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    workers.clamp(1, 8).min(count)
}

fn fill_solid(part: &mut [u8], xs: &[f32], ys: &[f32], color: [f32; 4], thickness: f32, id: u32) {
    for (index, word) in part.chunks_mut(LINE_STRIDE as usize).enumerate() {
        // A duplicated vertex has no direction — NaN out the record so it
        // is non-drawing and non-picking on every consumer like the GPU.
        let a = if xs[index] == xs[index + 1] && ys[index] == ys[index + 1] {
            [f32::NAN, f32::NAN, 0.0]
        } else {
            [xs[index], ys[index], 0.0]
        };
        store_line(
            word,
            &LineRec {
                a,
                b: [xs[index + 1], ys[index + 1], 0.0],
                color,
                thickness,
                id,
                pattern: LINE_SOLID,
                phase: 0.0,
            },
        );
    }
}

fn push_polyline(
    lines: &mut Vec<LineRec>,
    xs: &[f32],
    ys: &[f32],
    color: [f32; 4],
    thickness: f32,
    id: u32,
) {
    let mut prev: Option<[f32; 3]> = None;
    for (x, y) in xs.iter().zip(ys) {
        if !x.is_finite() || !y.is_finite() {
            prev = None;
            continue;
        }
        let point = [*x, *y, 0.0];
        // A duplicated vertex still takes a record — write_strokes emits
        // one per consecutive finite pair, and header.lines counting fewer
        // than the byte section writes would misalign every section after.
        if let Some(start) = prev {
            // NaN'd like fill_solid: invisible and unpickable either way.
            let a = if start == point { [f32::NAN; 3] } else { start };
            lines.push(LineRec {
                a,
                b: point,
                color,
                thickness: thickness.max(1.0),
                id,
                pattern: LINE_SOLID,
                phase: 0.0,
            });
        }
        prev = Some(point);
    }
}

fn heatmap_bytes(
    values: &[f32],
    cols: u32,
    rows: u32,
    ramp: u8,
    tint: [f32; 4],
    window_lo: f32,
    window_hi: f32,
) -> Vec<u8> {
    let (lo, mut hi) = if window_hi > window_lo {
        (window_lo, window_hi)
    } else {
        let mut lo = f32::MAX;
        let mut hi = f32::MIN;
        for value in values {
            if value.is_finite() {
                lo = lo.min(*value);
                hi = hi.max(*value);
            }
        }
        (lo, hi)
    };
    // All-non-finite input leaves lo=f32::MAX, hi=f32::MIN — both finite, so
    // an `lo > hi` check is the only one that catches "no data".
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return Vec::new();
    }
    if (hi - lo).abs() < 1.0e-8 {
        hi = lo + 1.0;
    }
    let cols_n = cols as usize;
    let rows_n = rows as usize;
    // The decoder enforces the same 4096 bound — the build path needs it
    // too, or cols*rows*4 overflows usize before the allocation even runs.
    if cols_n == 0 || rows_n == 0 || cols_n > 4096 || rows_n > 4096 {
        return Vec::new();
    }
    let mut pixels = vec![0u8; cols_n * rows_n * 4];
    for (index, value) in values.iter().take(cols_n * rows_n).enumerate() {
        let t = if value.is_finite() {
            ((*value - lo) / (hi - lo)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let row = index / cols_n;
        let col = index % cols_n;
        // The sampler treats pixel row 0 as the top of the plot.
        let dst = ((rows_n - 1 - row) * cols_n + col) * 4;
        pixels[dst..dst + 4].copy_from_slice(&ramp_pixel(ramp, tint, t));
    }
    pixels
}

fn ramp_pixel(ramp: u8, tint: [f32; 4], t: f32) -> [u8; 4] {
    let (rgb, alpha) = if scan_kit_core::is_session(ramp) {
        let color = scan_kit_core::session([tint[0], tint[1], tint[2]], t);
        ([color[0], color[1], color[2]], color[3] * tint[3])
    } else {
        (scan_kit_core::sample(ramp, t), 1.0)
    };
    [byte(rgb[0]), byte(rgb[1]), byte(rgb[2]), byte(alpha)]
}

fn byte(channel: f32) -> u8 {
    (channel.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn grid_lines(camera: &Camera, foreground: [f32; 4]) -> Vec<LineRec> {
    let mut lines = Vec::new();
    let grid = grid_color(foreground);
    for tick in ticks(camera.xmin, camera.xmax) {
        lines.push(axis_line(
            [tick, camera.ymin, 0.0],
            [tick, camera.ymax, 0.0],
            grid,
            1.0,
        ));
    }
    for tick in ticks(camera.ymin, camera.ymax) {
        lines.push(axis_line(
            [camera.xmin, tick, 0.0],
            [camera.xmax, tick, 0.0],
            grid,
            1.0,
        ));
    }
    lines
}

/// Whole-pixel plot box. The scissor, the camera, and the frame share it, so a
/// 1px stroke on the outer pixel is not cut off when the cell size is fractional.
/// Grow the window so one data unit is the same length on both axes.
///
/// The plot rectangle is unchanged. A quarter turn swaps which millimetre
/// runs along the pixel width, so the window grows to match that picture.
fn fit_domain(camera: Camera, plot: &PlotRect, turns: u8) -> Camera {
    let dw = (camera.xmax - camera.xmin).abs().max(1e-6);
    let dh = (camera.ymax - camera.ymin).abs().max(1e-6);
    let pixel = plot.w.max(1.0) / plot.h.max(1.0);
    let data = dw / dh;
    let ratio = if turns.is_multiple_of(2) {
        pixel
    } else {
        pixel * data * data
    };
    let (cw, ch) = if data < ratio {
        (ratio * dh, dh)
    } else {
        (dw, dw / ratio.max(1e-6))
    };
    let cx = (camera.xmin + camera.xmax) * 0.5;
    let cy = (camera.ymin + camera.ymax) * 0.5;
    Camera {
        xmin: cx - cw * 0.5,
        xmax: cx + cw * 0.5,
        ymin: cy - ch * 0.5,
        ymax: cy + ch * 0.5,
    }
}

/// Color of a dose of zero on this slice, the same window the volume shader uses.
fn slice_zero(grid: &crate::dose::DoseGrid, integral: bool, plane: u8) -> [f32; 4] {
    let (lo, hi) = if integral {
        crate::dose::integral_limits(grid, plane)
    } else if grid.hi > grid.lo {
        (grid.lo, grid.hi)
    } else {
        (0.0, grid.peak)
    };
    let span = (hi - lo).abs().max(1e-6);
    let t = ((0.0 * grid.gain - lo) / span).clamp(0.0, 1.0);
    let rgb = scan_kit_core::sample(grid.ramp, t);
    [rgb[0], rgb[1], rgb[2], grid.opacity.clamp(0.0, 1.0)]
}

/// Stretch one crosshair segment to the fitted window. The shared coordinate is the cursor.
fn extend_crosshair(line: &mut LineRec, camera: Camera) {
    let dx = (line.b[0] - line.a[0]).abs();
    let dy = (line.b[1] - line.a[1]).abs();
    if dx >= dy {
        let y = (line.a[1] + line.b[1]) * 0.5;
        line.a = [camera.xmin, y, line.a[2]];
        line.b = [camera.xmax, y, line.b[2]];
    } else {
        let x = (line.a[0] + line.b[0]) * 0.5;
        line.a = [x, camera.ymin, line.a[2]];
        line.b = [x, camera.ymax, line.b[2]];
    }
}

/// Shrink the plot so one data unit is the same length on both axes.
fn equal_scale(plot: PlotRect, camera: &Camera) -> PlotRect {
    let data_w = (camera.xmax - camera.xmin).abs().max(1e-6);
    let data_h = (camera.ymax - camera.ymin).abs().max(1e-6);
    let data_aspect = data_w / data_h;
    let pixel_aspect = plot.w / plot.h.max(1.0);
    if pixel_aspect > data_aspect {
        let w = (plot.h * data_aspect).max(1.0).min(plot.w);
        PlotRect {
            x: plot.x + (plot.w - w) * 0.5,
            y: plot.y,
            w,
            h: plot.h,
        }
    } else {
        let h = (plot.w / data_aspect).max(1.0).min(plot.h);
        PlotRect {
            x: plot.x,
            y: plot.y + (plot.h - h) * 0.5,
            w: plot.w,
            h,
        }
    }
}

fn snap_plot(plot: PlotRect) -> PlotRect {
    let x = plot.x.floor();
    let y = plot.y.floor();
    let right = (plot.x + plot.w).floor().max(x + 1.0);
    let bottom = (plot.y + plot.h).floor().max(y + 1.0);
    PlotRect {
        x,
        y,
        w: right - x,
        h: bottom - y,
    }
}

/// A 1px rectangle on the plot's outer pixels. Half a pixel in lands on those
/// pixel centers; a full pixel in used to sit on the boundary and get clipped.
fn border_lines(camera: &Camera, plot: &PlotRect, foreground: [f32; 4]) -> Vec<LineRec> {
    let span_x = camera.xmax - camera.xmin;
    let span_y = camera.ymax - camera.ymin;
    let inset_x = 0.5 * span_x.abs() / plot.w.max(1.0);
    let inset_y = 0.5 * span_y.abs() / plot.h.max(1.0);
    let x0 = camera.xmin + inset_x;
    let x1 = camera.xmax - inset_x;
    let y0 = camera.ymin + inset_y;
    let y1 = camera.ymax - inset_y;
    let spine = frame_color(foreground);
    vec![
        axis_line([x0, y0, 0.0], [x1, y0, 0.0], spine, 1.0),
        axis_line([x1, y0, 0.0], [x1, y1, 0.0], spine, 1.0),
        axis_line([x1, y1, 0.0], [x0, y1, 0.0], spine, 1.0),
        axis_line([x0, y1, 0.0], [x0, y0, 0.0], spine, 1.0),
    ]
}

fn frame_color(foreground: [f32; 4]) -> [f32; 4] {
    [foreground[0], foreground[1], foreground[2], 0.45]
}

fn grid_color(foreground: [f32; 4]) -> [f32; 4] {
    [foreground[0], foreground[1], foreground[2], 0.3]
}

fn axis_line(a: [f32; 3], b: [f32; 3], color: [f32; 4], thickness: f32) -> LineRec {
    LineRec {
        a,
        b,
        color,
        thickness,
        id: 0,
        pattern: LINE_SOLID,
        phase: 0.0,
    }
}

fn shows_title(panel: &Panel) -> bool {
    !panel.title.is_empty() && !panel.y_label.starts_with(&panel.title)
}

const COLOR_BAR_W: f32 = 14.0;
const COLOR_RAMP_HEAT: f32 = 4.0;
const COLOR_TICK_HEAT: f32 = -2.0;
const SUPERSCRIPT: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];

fn color_column_width() -> f32 {
    let font = atlas();
    let label = text::text_width("−0.000");
    8.0 + COLOR_BAR_W + 14.0 + label + 8.0 + font.line_height + 6.0
}

fn color_bar_rect(cell: &Cell) -> PlotRect {
    PlotRect {
        x: cell.plot.x + cell.plot.w + 8.0,
        y: cell.plot.y,
        w: COLOR_BAR_W,
        h: cell.plot.h.max(8.0),
    }
}

fn cell_plane(plot: &Plot, cell: &Cell) -> Option<u8> {
    plot.panels
        .get(cell.panel)
        .and_then(|panel| dose_plane(&panel.title))
}

fn orbit_frame(panel: &Panel, foreground: [f32; 4]) -> (Vec<LineRec>, Vec<LineRec>) {
    let (x0, x1) = (panel.xmin, panel.xmax);
    let (y0, y1) = (panel.ymin, panel.ymax);
    let (z0, z1) = (panel.zmin, panel.zmax);
    let frame = frame_color(foreground);
    let tick_ink = grid_color(foreground);
    let corner = |x, y, z| [x, y, z];
    let c = [
        corner(x0, y0, z0),
        corner(x1, y0, z0),
        corner(x1, y1, z0),
        corner(x0, y1, z0),
        corner(x0, y0, z1),
        corner(x1, y0, z1),
        corner(x1, y1, z1),
        corner(x0, y1, z1),
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let border = edges
        .iter()
        .map(|(a, b)| axis_line(c[*a], c[*b], frame, 1.0))
        .collect();
    let mut ticks_out = Vec::new();
    let xstub = (x1 - x0) * 0.025;
    let ystub = (y1 - y0) * 0.025;
    for tick in ticks(x0, x1) {
        ticks_out.push(axis_line(
            [tick, y0, z0],
            [tick, y0 + ystub, z0],
            tick_ink,
            1.0,
        ));
    }
    for tick in ticks(y0, y1) {
        ticks_out.push(axis_line(
            [x0, tick, z0],
            [x0 + xstub, tick, z0],
            tick_ink,
            1.0,
        ));
    }
    for tick in ticks(z0, z1) {
        ticks_out.push(axis_line(
            [x0, y0, tick],
            [x0 + xstub, y0, tick],
            tick_ink,
            1.0,
        ));
    }
    (ticks_out, border)
}

fn panel_frame(plot: &Plot, cell: &Cell) -> (Vec<LineRec>, Vec<LineRec>) {
    let camera = plot.view_camera(cell.panel, &cell.plot);
    if plot.panels.get(cell.panel).is_some_and(|panel| panel.orbit) {
        return orbit_frame(&plot.panels[cell.panel], plot.foreground);
    }
    match cell_plane(plot, cell) {
        Some(_) => (
            Vec::new(),
            border_lines(&camera, &cell.plot, plot.foreground),
        ),
        None => (
            grid_lines(&camera, plot.foreground),
            border_lines(&camera, &cell.plot, plot.foreground),
        ),
    }
}

fn dose_heat_index(plot: &Plot, panel: usize) -> Option<usize> {
    let batch = plot.marks.panels.get(panel)?;
    batch.heats.iter().rev().find_map(|(start, texture)| {
        let quad = plot.marks.quads.get(*start as usize)?;
        (quad.heat > 1.5 && quad.heat < 2.5).then_some(*texture)
    })
}

fn volume_limits(grid: &crate::dose::DoseGrid, line_scale: f32) -> (f32, f32) {
    let gain = grid.gain.max(0.01);
    let typical = grid.lo.abs().max(grid.hi.abs()).max(1e-6);
    if grid.mode == 0 {
        let line = if line_scale > 0.0 {
            line_scale
        } else {
            grid.line_scale.max(1e-6)
        };
        if grid.lo < 0.0 {
            let reach = line / gain;
            return (-reach, reach);
        }
        let peak = typical.max(1e-6);
        let flo = (grid.lo / peak).clamp(0.0, 1.0);
        let fhi = (grid.hi / peak).max(flo + 1e-4);
        let scale = line / gain;
        return (flo * scale, fhi * scale);
    }
    if grid.lo < 0.0 {
        let reach = typical / gain;
        return (-reach, reach);
    }
    (grid.lo / gain, grid.hi.max(grid.lo + 1e-6) / gain)
}

fn presented_limits(
    plot: &Plot,
    panel: usize,
    plane: u8,
    line_scale: f32,
) -> Option<(f32, f32, String)> {
    let grid = plot.dose.as_ref()?;
    let gain = grid.gain.max(0.01);
    let (lo, hi) = if plane >= 3 {
        volume_limits(grid, line_scale)
    } else if plot.integral.get(panel).copied().unwrap_or(false) {
        let (lo, hi) = crate::dose::integral_limits(grid, plane);
        (lo / gain, hi / gain)
    } else if grid.hi > grid.lo {
        (grid.lo / gain, grid.hi / gain)
    } else {
        (0.0, grid.peak / gain)
    };
    Some((lo, hi, grid.unit.clone()))
}

fn superscript_exp(exp: i32) -> String {
    exp.to_string()
        .chars()
        .map(|ch| match ch {
            '-' => '⁻',
            '0'..='9' => SUPERSCRIPT[(ch as u8 - b'0') as usize],
            _ => ch,
        })
        .collect()
}

fn tick_labels(values: &[f32]) -> (Vec<String>, String) {
    if values.is_empty() {
        return (Vec::new(), String::new());
    }
    let peak = values
        .iter()
        .fold(0.0_f32, |peak, value| peak.max(value.abs()));
    let mut scale = 1.0_f32;
    let mut offset = String::new();
    if peak > 0.0 && peak.is_finite() {
        let lo = values
            .iter()
            .fold(f32::INFINITY, |lo, value| lo.min(*value));
        let hi = values
            .iter()
            .fold(f32::NEG_INFINITY, |hi, value| hi.max(*value));
        let exp = peak.log10().floor() as i32;
        // Scaling a narrow span in f32 can erase the endpoint distinction it
        // is meant to compact. Keep close ranges unscaled and exact instead.
        if !(-2..=3).contains(&exp) && hi - lo > peak * 1e-5 {
            scale = 10.0_f32.powi(exp);
            offset = format!("×10{}", superscript_exp(exp));
        }
    }
    let labels = values
        .iter()
        .map(|value| format_tick(*value / scale).replace('-', "−"))
        .collect();
    (labels, offset)
}

fn minor_parts(step: f32) -> i32 {
    if step <= 0.0 || !step.is_finite() {
        return 5;
    }
    let leading = step / 10.0_f32.powf(step.log10().floor());
    if (leading - 2.0).abs() < 0.05 || (leading - 2.5).abs() < 0.05 {
        4
    } else {
        5
    }
}

fn locator_ticks(lo: f32, hi: f32, nbins: i32) -> Vec<f32> {
    let span = (hi - lo).max(1e-12);
    let raw = span / nbins.max(2) as f32;
    if !raw.is_finite() || raw <= 0.0 {
        return vec![lo, hi];
    }
    let mag = 10.0_f32.powf(raw.log10().floor());
    let residual = raw / mag;
    let nice = [1.0_f32, 2.0, 2.5, 5.0, 10.0]
        .into_iter()
        .find(|step| residual <= *step + 1e-3)
        .unwrap_or(10.0);
    let step = (nice * mag).max(1e-20);
    let mut value = (lo / step).floor() * step;
    if value > lo {
        value -= step;
    }
    let mut out = Vec::new();
    for _ in 0..48 {
        let snapped = (value / step).round() * step;
        if snapped >= lo - span * 1e-4
            && snapped <= hi + span * 1e-4
            && out
                .last()
                .is_none_or(|prev: &f32| (snapped - *prev).abs() > step * 0.25)
        {
            out.push(snapped);
        }
        if value > hi + step {
            break;
        }
        value += step;
    }
    out
}

fn color_axis_ticks(lo: f32, hi: f32, nbins: i32) -> (Vec<f32>, Vec<f32>, Vec<String>, String) {
    if !lo.is_finite() || !hi.is_finite() {
        return (Vec::new(), Vec::new(), Vec::new(), String::new());
    }
    let (lo, hi) = if hi < lo { (hi, lo) } else { (lo, hi) };
    let span = hi - lo;
    if span <= 0.0 {
        return (vec![lo], Vec::new(), Vec::new(), String::new());
    }
    let nbins = nbins.clamp(2, 8);
    let pad = span * 1e-6;
    let mut nice = locator_ticks(lo, hi, nbins);
    nice.retain(|value| *value >= lo - pad && *value <= hi + pad);
    if lo < 0.0 && hi > 0.0 && nice.iter().all(|value| value.abs() > pad) {
        nice.push(0.0);
        nice.sort_by(f32::total_cmp);
    }
    let inner: Vec<f32> = nice
        .into_iter()
        .filter(|value| *value > lo + pad && *value < hi - pad)
        .collect();
    let mut majors = Vec::with_capacity(inner.len() + 2);
    majors.push(lo);
    majors.extend(inner);
    majors.push(hi);
    let mut minors = Vec::new();
    for pair in majors.windows(2) {
        let step = pair[1] - pair[0];
        let parts = minor_parts(step);
        for part in 1..parts {
            let value = pair[0] + step * part as f32 / parts as f32;
            if value > lo && value < hi {
                minors.push(value);
            }
        }
    }
    let (labels, offset) = tick_labels(&majors);
    (majors, minors, labels, offset)
}

fn tick_row(value: f32, lo: f32, hi: f32, bar: &PlotRect) -> f32 {
    let span = (hi - lo).max(1e-12);
    let t = (hi - value) / span;
    // The 1px tick covers the pixel that shows this value. The bar's last
    // pixel is one row above bar.y + bar.h, so the bottom tick sits there.
    (bar.y + t * (bar.h - 1.0).max(0.0)).round()
}

fn major_tick_length(value: f32, span: f32, labeled: bool) -> f32 {
    if !labeled {
        5.0
    } else if value.abs() <= span * 1e-6 {
        9.0
    } else {
        7.0
    }
}

struct ColorScale {
    bar: PlotRect,
    lo: f32,
    hi: f32,
    majors: Vec<f32>,
    minors: Vec<f32>,
    labels: Vec<String>,
    title: String,
    labeled: Vec<bool>,
}

fn label_slots(majors: &[f32], lo: f32, hi: f32, bar: &PlotRect) -> Vec<bool> {
    let font = atlas();
    let mut labeled = vec![false; majors.len()];
    let mut shown = Vec::new();
    let mut order = Vec::with_capacity(majors.len());
    if !majors.is_empty() {
        order.push(0);
    }
    if majors.len() > 1 {
        order.push(majors.len() - 1);
    }
    if majors.len() > 2 {
        order.extend(1..majors.len() - 1);
    }
    for index in order {
        let y = tick_row(majors[index], lo, hi, bar);
        if shown
            .iter()
            .any(|prev: &f32| (y - *prev).abs() < font.line_height)
        {
            continue;
        }
        labeled[index] = true;
        shown.push(y);
    }
    labeled
}

fn color_scale(plot: &Plot, cell: &Cell, line_scale: f32) -> Option<ColorScale> {
    if cell.plot.w <= 0.0 || cell.plot.h <= 0.0 {
        return None;
    }
    let plane = cell_plane(plot, cell)?;
    let (mut lo, mut hi, unit) = presented_limits(plot, cell.panel, plane, line_scale)?;
    if hi < lo {
        std::mem::swap(&mut lo, &mut hi);
    }
    let span = hi - lo;
    if !lo.is_finite() || !hi.is_finite() || !span.is_finite() || span < 1e-8 {
        return None;
    }
    let bar = color_bar_rect(cell);
    let nbins = (bar.h / 52.0).floor() as i32;
    let (majors, minors, labels, offset) = color_axis_ticks(lo, hi, nbins);
    if majors.len() < 2 || labels.len() != majors.len() {
        return None;
    }
    let title = if offset.is_empty() {
        unit
    } else if unit.is_empty() {
        offset
    } else {
        format!("{unit}  {offset}")
    };
    let labeled = label_slots(&majors, lo, hi, &bar);
    Some(ColorScale {
        bar,
        lo,
        hi,
        majors,
        minors,
        labels,
        title,
        labeled,
    })
}

fn screen_rect(x0: f32, y0: f32, x1: f32, y1: f32, color: [f32; 4], heat: f32) -> QuadRec {
    QuadRec {
        a: [x0, y0],
        b: [x1, y1],
        c: None,
        heat,
        color,
        id: 0,
        heatmap: None,
    }
}

fn color_axis_quads(plot: &Plot, cell: &Cell, line_scale: f32) -> (Option<QuadRec>, Vec<QuadRec>) {
    let Some(scale) = color_scale(plot, cell, line_scale) else {
        return (None, Vec::new());
    };
    let color = plot.foreground;
    let ramp = screen_rect(
        scale.bar.x,
        scale.bar.y,
        scale.bar.x + scale.bar.w,
        scale.bar.y + scale.bar.h,
        [1.0, 1.0, 1.0, 1.0],
        COLOR_RAMP_HEAT,
    );
    let mut ticks = Vec::new();
    let x0 = scale.bar.x;
    let y0 = scale.bar.y;
    let x1 = scale.bar.x + scale.bar.w;
    let y1 = scale.bar.y + scale.bar.h;
    ticks.push(screen_rect(x0, y0, x1, y0 + 1.0, color, COLOR_TICK_HEAT));
    ticks.push(screen_rect(x0, y1 - 1.0, x1, y1, color, COLOR_TICK_HEAT));
    ticks.push(screen_rect(x0, y0, x0 + 1.0, y1, color, COLOR_TICK_HEAT));
    ticks.push(screen_rect(x1 - 1.0, y0, x1, y1, color, COLOR_TICK_HEAT));
    let spine = x1;
    let span = scale.hi - scale.lo;
    for value in &scale.minors {
        let y = tick_row(*value, scale.lo, scale.hi, &scale.bar);
        ticks.push(screen_rect(
            spine,
            y,
            spine + 4.0,
            y + 1.0,
            color,
            COLOR_TICK_HEAT,
        ));
    }
    for (index, value) in scale.majors.iter().enumerate() {
        let y = tick_row(*value, scale.lo, scale.hi, &scale.bar);
        let length = major_tick_length(*value, span, scale.labeled[index]);
        ticks.push(screen_rect(
            spine,
            y,
            spine + length,
            y + 1.0,
            color,
            COLOR_TICK_HEAT,
        ));
    }
    (Some(ramp), ticks)
}

fn color_axis_glyphs(plot: &Plot, cell: &Cell, line_scale: f32) -> Vec<GlyphRec> {
    let Some(scale) = color_scale(plot, cell, line_scale) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let spine = scale.bar.x + scale.bar.w;
    let span = scale.hi - scale.lo;
    for (index, label) in scale.labels.iter().enumerate() {
        if !scale.labeled[index] {
            continue;
        }
        let length = major_tick_length(scale.majors[index], span, true);
        let y = tick_row(scale.majors[index], scale.lo, scale.hi, &scale.bar) + 0.5;
        push_text(
            &mut out,
            label,
            [spine + length + 4.0, y, 0.0],
            0.0,
            0.0,
            [0.0, ink_center_shift(label)],
            plot.foreground,
        );
    }
    if !scale.title.is_empty() {
        let font = atlas();
        push_up_text(
            &mut out,
            &scale.title,
            [
                cell.cell.x + cell.cell.w - 4.0 - font.line_height * 0.5,
                scale.bar.y + scale.bar.h * 0.5,
            ],
            plot.foreground,
        );
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn paint_color_axis(
    plot: &Plot,
    frame: &mut [u8],
    width: u32,
    height: u32,
    cell: &Cell,
    line_scale: f32,
) {
    let Some(scale) = color_scale(plot, cell, line_scale) else {
        return;
    };
    let Some(grid) = &plot.dose else {
        return;
    };
    let x0 = scale.bar.x.floor() as i32;
    let x1 = (scale.bar.x + scale.bar.w).ceil() as i32;
    let y0 = scale.bar.y.floor() as i32;
    let y1 = (scale.bar.y + scale.bar.h).ceil() as i32;
    for y in y0..y1 {
        let t = (1.0 - ((y as f32 + 0.5 - scale.bar.y) / scale.bar.h)).clamp(0.0, 1.0);
        let rgb = scan_kit_core::sample(grid.ramp, t);
        // The GPU bar bakes grid.opacity into the ramp-row alpha — the
        // CPU fallback must mirror it.
        let alpha = grid.opacity.clamp(0.0, 1.0);
        for x in x0..x1 {
            blend(
                frame,
                width,
                height,
                x,
                y,
                [rgb[0], rgb[1], rgb[2], alpha],
                None,
            );
        }
    }
    let ink = plot.foreground;
    for x in x0..x1 {
        blend(frame, width, height, x, y0, ink, None);
        blend(frame, width, height, x, y1 - 1, ink, None);
    }
    for y in y0..y1 {
        blend(frame, width, height, x0, y, ink, None);
        blend(frame, width, height, x1 - 1, y, ink, None);
    }
    let spine = (scale.bar.x + scale.bar.w).round() as i32;
    let span = scale.hi - scale.lo;
    for value in &scale.minors {
        let y = tick_row(*value, scale.lo, scale.hi, &scale.bar) as i32;
        for x in spine..(spine + 4) {
            blend(frame, width, height, x, y, ink, None);
        }
    }
    for (index, value) in scale.majors.iter().enumerate() {
        let y = tick_row(*value, scale.lo, scale.hi, &scale.bar) as i32;
        let length = major_tick_length(*value, span, scale.labeled[index]).round() as i32;
        for x in spine..(spine + length) {
            blend(frame, width, height, x, y, ink, None);
        }
    }
}

fn dose_chrome(plot: &Plot, cell: &Cell) -> Vec<GlyphRec> {
    let mut out = Vec::new();
    for label in volume_labels(plot, cell) {
        let mut color = plot.foreground;
        color[3] *= if label.title { 0.75 } else { 0.6 };
        push_text(
            &mut out,
            &label.text,
            [label.at[0], label.at[1], label.angle],
            -1.0,
            0.5,
            [0.0, ink_center_shift(&label.text)],
            color,
        );
    }
    out
}

/// Outward candidates for the X, Y, and depth edges. `tick_near` uses the same pair.
const EDGE_OUT: [[[f32; 3]; 2]; 3] = [
    [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
    [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
];
const AXIS_TITLE: [&str; 3] = ["X (mm)", "Y (mm)", "Depth (mm)"];

fn depth_title(plot: &Plot, panel: usize, axis: usize) -> String {
    if axis == 2 {
        if let Some(label) = plot
            .panels
            .get(panel)
            .map(|item| item.x_label.as_str())
            .filter(|label| !label.is_empty())
        {
            return label.to_string();
        }
    }
    AXIS_TITLE[axis].to_string()
}
const LABEL_GAP_PX: f32 = 14.0;

struct VolumeLabel {
    text: String,
    at: [f32; 2],
    /// Clockwise radians, y down.
    angle: f32,
    title: bool,
}

fn dose_ray(plot: &Plot, grid: &crate::dose::DoseGrid, aspect: f32) -> scan_kit_core::RayView {
    scan_kit_core::RayView {
        azimuth: plot.volume_orbit.azimuth,
        elevation: plot.volume_orbit.elevation,
        zoom: plot.volume_orbit.zoom,
        aspect,
        mode: grid.mode,
        filter: grid.filter,
        gain: grid.gain,
        opacity: grid.opacity,
        lo: grid.lo,
        hi: grid.hi,
        ramp: grid.ramp,
        line_scale: grid.line_scale,
        fov: plot.fov,
        center: plot.pan,
        gantry: grid.gantry,
    }
}

fn lattice_box(volume: &scan_kit_core::Volume) -> ([f32; 3], [f32; 3]) {
    (volume.origin, volume.extent())
}

fn edge_point(axis: usize, mark: f32, origin: [f32; 3], extent: [f32; 3]) -> [f32; 3] {
    let z1 = origin[2] + extent[2];
    match axis {
        0 => [mark, origin[1], z1],
        1 => [origin[0], mark, z1],
        _ => [origin[0], origin[1], mark],
    }
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn mul3(a: [f32; 3], scale: f32) -> [f32; 3] {
    [a[0] * scale, a[1] * scale, a[2] * scale]
}

fn ceil_div(value: i64, step: i64) -> i64 {
    (value + step - 1) / step
}

fn nice_step(raw: i64) -> i64 {
    let mut magnitude = 1i64;
    loop {
        for multiple in [1i64, 2, 5] {
            let step = magnitude * multiple;
            if raw <= step {
                return step;
            }
        }
        magnitude *= 10;
    }
}

/// Tick positions every 10 mm, plus the box ends. Numbered ticks stay under eight
/// per edge; both ends always carry a number.
fn axis_ticks(lo: f32, hi: f32) -> Vec<(f32, bool)> {
    const STEP: f32 = 10.0;
    // Payload-driven extents can be astronomical — the i32 casts saturate and
    // an unbounded count is an unbounded loop. The WGSL hang_ticks caps at 96;
    // match it here.
    const MAX_TICKS: usize = 96;
    let k0f = (lo / STEP - 1e-9).ceil();
    let k1f = (hi / STEP + 1e-9).floor();
    // The i64 casts saturate near ±9e18 — a crafted extent that large would
    // stamp up to 96 ticks at the same saturated position.
    if !k0f.is_finite() || !k1f.is_finite() || k0f < -4.0e18 || k1f > 4.0e18 {
        return vec![(lo, true), (hi, true)];
    }
    let k0 = k0f as i64;
    let k1 = k1f as i64;
    // One-sided saturation (lo = f32::MIN, hi normal) overflows k1 - k0 + 1 —
    // saturate the subtraction before choosing a stride. Long axes stride the
    // 10 mm base lattice instead of truncating after 96 positions.
    let span = k1.saturating_sub(k0).saturating_add(1).max(0);
    let stride = nice_step(ceil_div(span, MAX_TICKS as i64).max(1));
    let positions = ceil_div(span, stride).max(1);
    let every = stride.saturating_mul(nice_step(ceil_div(positions, 8).max(1)));
    let first = {
        let rem = k0.rem_euclid(stride);
        if rem == 0 {
            k0
        } else {
            k0 + stride - rem
        }
    };
    let last = k1 - k1.rem_euclid(stride);
    let mut ticks = Vec::with_capacity(MAX_TICKS + 2);
    let mut k = first;
    while k <= k1 && ticks.len() < MAX_TICKS {
        let gap = (k - k0).min(k1.saturating_sub(k));
        let major = k == first
            || k == last
            || (k.rem_euclid(every) == 0 && gap as f32 >= 0.6 * every as f32);
        ticks.push((k as f32 * STEP, major));
        k = k.saturating_add(stride);
    }
    // Match the WGSL stub threshold — a labeled end tick with no stub
    // under it is a floating number.
    if ticks.first().is_none_or(|(value, _)| *value - lo > 0.05) {
        ticks.insert(0, (lo, true));
    }
    if ticks.last().is_none_or(|(value, _)| hi - *value > 0.05) {
        ticks.push((hi, true));
    }
    ticks
}

fn axis_number(axis: usize, value: f32, hi: f32) -> String {
    format_tick(if axis == 2 { hi - value } else { value })
}

fn film_step(
    volume: &scan_kit_core::Volume,
    view: scan_kit_core::RayView,
    from: [f32; 3],
    to: [f32; 3],
    scale: [f32; 2],
) -> Option<[f32; 2]> {
    let a = scan_kit_core::dose_film_open(volume, view, from)?;
    let b = scan_kit_core::dose_film_open(volume, view, to)?;
    Some([(b[0] - a[0]) * scale[0], (b[1] - a[1]) * scale[1]])
}

fn hypot2(v: [f32; 2]) -> f32 {
    v[0].hypot(v[1])
}

fn clamp_on_film(at: [f32; 2], plot: &PlotRect, half: [f32; 2]) -> [f32; 2] {
    let place = |value: f32, start: f32, span: f32, pad: f32| {
        let lo = start + pad;
        let hi = start + span - pad;
        if lo <= hi {
            value.clamp(lo, hi)
        } else {
            start + span * 0.5
        }
    };
    [
        place(at[0], plot.x, plot.w, half[0]),
        place(at[1], plot.y, plot.h, half[1]),
    ]
}

fn outward_index(edge: [f32; 2], candidates: [[f32; 2]; 2], away: [f32; 2]) -> usize {
    let length = hypot2(edge);
    if length < 1e-6 {
        let score = |cand: [f32; 2]| cand[0] * away[0] + cand[1] * away[1];
        return usize::from(score(candidates[1]) > score(candidates[0]));
    }
    let mut perp = [-edge[1] / length, edge[0] / length];
    if perp[0] * away[0] + perp[1] * away[1] < 0.0 {
        perp = [-perp[0], -perp[1]];
    }
    let score = |cand: [f32; 2]| cand[0] * perp[0] + cand[1] * perp[1];
    usize::from(score(candidates[1]) > score(candidates[0]))
}

fn label_direction(edge: [f32; 2], out: [f32; 2]) -> [f32; 2] {
    let length = hypot2(edge);
    let mut direction = if length > 1e-6 {
        [-edge[1] / length, edge[0] / length]
    } else {
        out
    };
    if length > 1e-6 && direction[0] * out[0] + direction[1] * out[1] < 0.0 {
        direction = [-direction[0], -direction[1]];
    }
    let span = hypot2(direction).max(1e-9);
    [direction[0] / span, direction[1] / span]
}

fn readable_angle(edge: [f32; 2]) -> f32 {
    let mut degrees = edge[1].atan2(edge[0]).to_degrees();
    if degrees > 90.0 {
        degrees -= 180.0;
    } else if degrees < -90.0 {
        degrees += 180.0;
    }
    degrees.to_radians()
}

fn spaced_labels(tips: &[[f32; 2]], need: f32) -> Vec<usize> {
    let count = tips.len();
    if count < 2 {
        return (0..count).collect();
    }
    let mut keep = vec![0];
    for index in 1..count - 1 {
        let previous = tips[keep[keep.len() - 1]];
        if hypot2([tips[index][0] - previous[0], tips[index][1] - previous[1]]) >= need {
            keep.push(index);
        }
    }
    while keep.len() > 1 {
        let previous = tips[keep[keep.len() - 1]];
        let last = tips[count - 1];
        if hypot2([last[0] - previous[0], last[1] - previous[1]]) >= need {
            break;
        }
        keep.pop();
    }
    keep.push(count - 1);
    keep
}

/// Which of [`EDGE_OUT`] faces the camera. Bit 0 is X, bit 1 is Y, bit 2 is depth.
fn axis_sides(volume: &scan_kit_core::Volume, view: scan_kit_core::RayView) -> [usize; 3] {
    let (origin, extent) = lattice_box(volume);
    let center = [
        origin[0] + extent[0] * 0.5,
        origin[1] + extent[1] * 0.5,
        origin[2] + extent[2] * 0.5,
    ];
    let scale = [view.aspect.max(1e-3), 1.0];
    let mut sides = [0; 3];
    let Some(center_uv) = scan_kit_core::dose_film_open(volume, view, center) else {
        return sides;
    };
    for axis in 0..3 {
        let mid = edge_point(axis, origin[axis] + extent[axis] * 0.5, origin, extent);
        let Some(mid_uv) = scan_kit_core::dose_film_open(volume, view, mid) else {
            continue;
        };
        let Some(edge) = film_step(volume, view, mid, add3(mid, axis_along(axis)), scale) else {
            continue;
        };
        let Some(first) = film_step(volume, view, mid, add3(mid, EDGE_OUT[axis][0]), scale) else {
            continue;
        };
        let Some(second) = film_step(volume, view, mid, add3(mid, EDGE_OUT[axis][1]), scale) else {
            continue;
        };
        let away = [
            (mid_uv[0] - center_uv[0]) * scale[0],
            (mid_uv[1] - center_uv[1]) * scale[1],
        ];
        let away = if hypot2(away) > 1e-6 { away } else { first };
        sides[axis] = outward_index(edge, [first, second], away);
    }
    sides
}

fn axis_along(axis: usize) -> [f32; 3] {
    let mut step = [0.0; 3];
    step[axis] = 1.0;
    step
}

fn volume_labels(plot: &Plot, cell: &Cell) -> Vec<VolumeLabel> {
    let Some(grid) = &plot.dose else {
        return Vec::new();
    };
    if plot
        .panels
        .get(cell.panel)
        .and_then(|panel| dose_plane(&panel.title))
        != Some(3)
    {
        return Vec::new();
    }
    let volume = &grid.volume;
    let (origin, extent) = lattice_box(volume);
    if extent.iter().any(|span| *span <= 0.0) {
        return Vec::new();
    }
    let aspect = cell.plot.w / cell.plot.h.max(1.0);
    let view = dose_ray(plot, grid, aspect);
    let sides = axis_sides(volume, view);
    let pixel = [cell.plot.w * crate::dose::FILM_X, cell.plot.h];
    let to_px = |uv: [f32; 2]| -> [f32; 2] {
        [
            cell.plot.x + uv[0] * pixel[0],
            cell.plot.y + uv[1] * pixel[1],
        ]
    };
    let em = atlas().line_height;
    let stub = (0.02 * extent[0].max(extent[1]).max(extent[2])).clamp(1.5, 6.0);
    let mut frames = Vec::new();
    for axis in 0..3 {
        let lo = origin[axis];
        let hi = lo + extent[axis];
        let mid = edge_point(axis, lo + extent[axis] * 0.5, origin, extent);
        let out = EDGE_OUT[axis][sides[axis]];
        let Some(mid_uv) = scan_kit_core::dose_film_open(volume, view, mid) else {
            continue;
        };
        let Some(edge) = film_step(volume, view, mid, add3(mid, axis_along(axis)), pixel) else {
            continue;
        };
        let Some(side) = film_step(volume, view, mid, add3(mid, out), pixel) else {
            continue;
        };
        let per_mm = hypot2(edge);
        frames.push((axis, lo, hi, mid_uv, out, edge, side, per_mm));
    }
    let widest = frames.iter().map(|frame| frame.7).fold(0.0_f32, f32::max);
    let mut labels = Vec::new();
    for (axis, lo, hi, mid_uv, out, edge, side, per_mm) in frames {
        let shown = per_mm * extent[axis] >= 3.0 * em && per_mm >= 0.3 * widest;
        if !shown {
            continue;
        }
        let center = [
            origin[0] + extent[0] * 0.5,
            origin[1] + extent[1] * 0.5,
            origin[2] + extent[2] * 0.5,
        ];
        let away = scan_kit_core::dose_film_open(volume, view, center)
            .map(|uv| {
                let at = to_px(uv);
                let here = to_px(mid_uv);
                [here[0] - at[0], here[1] - at[1]]
            })
            .unwrap_or([0.0, 0.0]);
        let direction = label_direction(
            edge,
            if hypot2(side) >= 0.25 * per_mm {
                side
            } else {
                away
            },
        );
        let angle = readable_angle(edge);
        let gap = LABEL_GAP_PX + 0.8 * em;
        let paired: Vec<(String, [f32; 2])> = axis_ticks(lo, hi)
            .into_iter()
            .filter(|(_, major)| *major)
            .filter_map(|(value, _)| {
                let text = axis_number(axis, value, hi);
                if text.is_empty() {
                    return None;
                }
                let tip = add3(edge_point(axis, value, origin, extent), mul3(out, stub));
                let px = scan_kit_core::dose_film_open(volume, view, tip).map(to_px)?;
                Some((text, px))
            })
            .collect();
        if !paired.is_empty() {
            let wide = paired
                .iter()
                .map(|(text, _)| text::text_width(text))
                .fold(0.0, f32::max);
            let points: Vec<[f32; 2]> = paired.iter().map(|(_, px)| *px).collect();
            for index in spaced_labels(&points, wide + 4.0) {
                let (text, tip) = &paired[index];
                let at = [tip[0] + direction[0] * gap, tip[1] + direction[1] * gap];
                if at[0] < cell.plot.x
                    || at[0] > cell.plot.x + cell.plot.w
                    || at[1] < cell.plot.y
                    || at[1] > cell.plot.y + cell.plot.h
                {
                    continue;
                }
                labels.push(VolumeLabel {
                    text: text.clone(),
                    at,
                    angle,
                    title: false,
                });
            }
        }
        let tick_px = (side[0] * direction[0] + side[1] * direction[1]).abs() * stub;
        let mut title_at = to_px(mid_uv);
        let reach = tick_px + gap + em + LABEL_GAP_PX + 0.6 * em;
        title_at[0] += direction[0] * reach;
        title_at[1] += direction[1] * reach;
        let title = depth_title(plot, cell.panel, axis);
        let (sin_t, cos_t) = angle.sin_cos();
        let width = text::text_width(&title);
        let half = [
            0.5 * width * cos_t.abs() + 0.5 * em * sin_t.abs(),
            0.5 * width * sin_t.abs() + 0.5 * em * cos_t.abs(),
        ];
        title_at = clamp_on_film(title_at, &cell.plot, half);
        labels.push(VolumeLabel {
            text: title,
            at: title_at,
            angle,
            title: true,
        });
    }
    labels
}

fn orbit_labels(panel: &Panel, cell: &Cell, color: [f32; 4], title: bool) -> Vec<GlyphRec> {
    let mut out = Vec::new();
    let font = atlas();
    if title && shows_title(panel) {
        push_text(
            &mut out,
            &panel.title,
            [cell.plot.x, cell.cell.y + font.ascent, 0.0],
            0.0,
            0.0,
            [0.0, 0.0],
            color,
        );
    }
    let mut faint = color;
    faint[3] *= 0.68;
    let (x0, x1) = (panel.xmin, panel.xmax);
    let (y0, y1) = (panel.ymin, panel.ymax);
    let (z0, z1) = (panel.zmin, panel.zmax);
    for tick in ticks(x0, x1) {
        push_text(
            &mut out,
            &format_tick(tick),
            [tick, y0, z0],
            1.0,
            0.5,
            [0.0, 10.0],
            faint,
        );
    }
    for tick in ticks(y0, y1) {
        push_text(
            &mut out,
            &format_tick(tick),
            [x0, tick, z0],
            1.0,
            0.5,
            [0.0, 10.0],
            faint,
        );
    }
    for tick in ticks(z0, z1) {
        push_text(
            &mut out,
            &format_tick(tick),
            [x0, y0, tick],
            1.0,
            1.0,
            [-7.0, 0.0],
            faint,
        );
    }
    let xm = (x0 + x1) * 0.5;
    let ym = (y0 + y1) * 0.5;
    let zm = (z0 + z1) * 0.5;
    if !panel.x_label.is_empty() {
        push_text(
            &mut out,
            &panel.x_label,
            [xm, y0, z0],
            1.0,
            0.5,
            [0.0, 28.0],
            color,
        );
    }
    if !panel.y_label.is_empty() {
        push_text(
            &mut out,
            &panel.y_label,
            [x0, ym, z0],
            1.0,
            0.5,
            [0.0, 28.0],
            color,
        );
    }
    if !panel.z_label.is_empty() {
        push_text(
            &mut out,
            &panel.z_label,
            [x0, y0, zm],
            1.0,
            1.0,
            [-12.0, 0.0],
            color,
        );
    }
    out
}

fn labels_for(
    panel: &Panel,
    camera: &Camera,
    cell: &Cell,
    color: [f32; 4],
    title: bool,
    slice: Option<([f32; 4], u8)>,
) -> Vec<GlyphRec> {
    let mut out = Vec::new();
    let font = atlas();
    if title && shows_title(panel) {
        push_text(
            &mut out,
            &panel.title,
            [cell.plot.x, cell.cell.y + font.ascent, 0.0],
            0.0,
            0.0,
            [0.0, 0.0],
            color,
        );
    }
    if cell.plot.w <= 0.0 || cell.plot.h <= 0.0 {
        // Every data-anchored glyph would project onto the same pixel.
        return out;
    }
    // A rotated dose slice shows source-Y on the x edge (and vice versa)
    // for odd turns; for turns=2 the x edge runs mirrored. Tick the SOURCE
    // millimetre range and map each value to its display position, or the
    // numbers and axis names describe the wrong axis.
    let swapped = slice.is_some_and(|(_, turns)| turns % 2 == 1);
    let (x_label, y_label) = if swapped {
        (&panel.y_label, &panel.x_label)
    } else {
        (&panel.x_label, &panel.y_label)
    };
    let (x_range, y_range) = match slice {
        Some((b, _)) if swapped => ([b[2], b[3]], [b[0], b[1]]),
        Some((b, t)) => {
            // The window is display mm; source_mm un-mirrors it so ticks
            // cover the same span in source coordinates.
            let edge =
                |x: f32, y: f32, axis: usize| crate::dose::source_mm(x, y, b, t).map(|p| p[axis]);
            let span = |pair: (Option<f32>, Option<f32>), lo: f32, hi: f32| match pair {
                (Some(a), Some(c)) => [a.min(c), a.max(c)],
                _ => [lo, hi],
            };
            (
                span(
                    (edge(camera.xmin, 0.0, 0), edge(camera.xmax, 0.0, 0)),
                    camera.xmin,
                    camera.xmax,
                ),
                span(
                    (edge(0.0, camera.ymin, 1), edge(0.0, camera.ymax, 1)),
                    camera.ymin,
                    camera.ymax,
                ),
            )
        }
        None => ([camera.xmin, camera.xmax], [camera.ymin, camera.ymax]),
    };
    let x_at = |v: f32| match slice {
        Some((b, t)) if swapped => crate::dose::display_mm(0.0, v, b, t)[0],
        Some((b, t)) => crate::dose::display_mm(v, 0.0, b, t)[0],
        None => v,
    };
    let y_at = |v: f32| match slice {
        Some((b, t)) if swapped => crate::dose::display_mm(v, 0.0, b, t)[1],
        Some((b, t)) => crate::dose::display_mm(0.0, v, b, t)[1],
        None => v,
    };
    if !y_label.is_empty() {
        push_up_text(
            &mut out,
            y_label,
            [
                cell.cell.x + axis_name_width(y_label) * 0.5,
                cell.plot.y + cell.plot.h * 0.5,
            ],
            color,
        );
    }
    for tick in ticks(y_range[0], y_range[1]) {
        let at = y_at(tick);
        if at < camera.ymin || at > camera.ymax {
            continue;
        }
        let label = format_tick(tick);
        push_text(
            &mut out,
            &label,
            [camera.xmin, at, 0.0],
            1.0,
            1.0,
            [-4.0, ink_center_shift(&label)],
            color,
        );
    }
    if panel.x_labels.is_empty() {
        for tick in ticks(x_range[0], x_range[1]) {
            let at = x_at(tick);
            if at < camera.xmin || at > camera.xmax {
                continue;
            }
            push_text(
                &mut out,
                &format_tick(tick),
                [at, camera.ymin, 0.0],
                1.0,
                0.5,
                [0.0, 4.0 + font.ascent],
                color,
            );
        }
    } else {
        let pitch = (font.line_height * 4.0).max(1.0);
        let stride = panel
            .x_labels
            .len()
            .div_ceil((cell.plot.w / pitch).max(1.0) as usize)
            .max(1);
        for (index, label) in panel.x_labels.iter().enumerate() {
            if index % stride != 0 || label.is_empty() {
                continue;
            }
            push_text(
                &mut out,
                label,
                [index as f32, camera.ymin, 0.0],
                1.0,
                0.5,
                [0.0, 4.0 + font.ascent],
                color,
            );
        }
    }
    if !x_label.is_empty() {
        push_text(
            &mut out,
            x_label,
            [
                cell.plot.x + cell.plot.w * 0.5,
                x_axis_name_y(&cell.plot),
                0.0,
            ],
            0.0,
            0.5,
            [0.0, ink_center_shift(x_label)],
            color,
        );
    }
    out
}

/// Screen y of the x-axis name, centered in the band under the tick labels.
fn x_axis_name_y(plot: &PlotRect) -> f32 {
    let font = atlas();
    plot.y + plot.h + font.line_height + 10.0 + font.line_height * 0.5
}

fn push_text(
    out: &mut Vec<GlyphRec>,
    text: &str,
    anchor: [f32; 3],
    mode: f32,
    align_x: f32,
    extra: [f32; 2],
    color: [f32; 4],
) {
    let (stamps, width) = text::layout(text);
    let shift_x = extra[0] - width * align_x;
    for stamp in stamps {
        out.push(GlyphRec {
            anchor: [anchor[0], anchor[1], anchor[2], mode],
            offset: [shift_x + stamp.x, extra[1] + stamp.y],
            size: [stamp.w, stamp.h],
            uv: stamp.uv,
            color,
        });
    }
}

fn y_tick_width(camera: &Camera) -> f32 {
    tick_span_width(camera.ymin, camera.ymax)
}

fn tick_span_width(lo: f32, hi: f32) -> f32 {
    ticks(lo, hi)
        .into_iter()
        .map(|value| text::text_width(&format_tick(value)))
        .fold(0.0, f32::max)
}

fn axis_name_width(label: &str) -> f32 {
    if label.is_empty() {
        0.0
    } else {
        atlas().line_height + 4.0
    }
}

/// Shift that puts the ink's vertical center on the anchor. Screen y grows down.
fn ink_center_shift(text: &str) -> f32 {
    let (stamps, _) = text::layout(text);
    if stamps.is_empty() {
        return 0.0;
    }
    let top = stamps.iter().map(|stamp| stamp.y).fold(f32::MAX, f32::min);
    let bottom = stamps
        .iter()
        .map(|stamp| stamp.y + stamp.h)
        .fold(f32::MIN, f32::max);
    -0.5 * (top + bottom)
}

fn push_up_text(out: &mut Vec<GlyphRec>, text: &str, anchor: [f32; 2], color: [f32; 4]) {
    let (stamps, width) = text::layout(text);
    if stamps.is_empty() {
        return;
    }
    let top = stamps.iter().map(|stamp| stamp.y).fold(f32::MAX, f32::min);
    let bottom = stamps
        .iter()
        .map(|stamp| stamp.y + stamp.h)
        .fold(f32::MIN, f32::max);
    let mid_y = 0.5 * (top + bottom);
    for stamp in stamps {
        out.push(GlyphRec {
            anchor: [anchor[0], anchor[1], 1.0, 0.0],
            offset: [stamp.x - width * 0.5, stamp.y - mid_y],
            size: [stamp.w, stamp.h],
            uv: stamp.uv,
            color,
        });
    }
}

#[derive(Clone, Copy)]
enum SplitGrab {
    /// Horizontal gap under this row.
    Rows(usize),
    /// Vertical gap inside this row.
    Cols(usize),
}

fn dose_plane(title: &str) -> Option<u8> {
    let title = title.to_ascii_lowercase();
    if title.starts_with("axial") {
        Some(0)
    } else if title.starts_with("coronal") {
        Some(1)
    } else if title.starts_with("sagittal") {
        Some(2)
    } else if title.starts_with("3d") {
        Some(3)
    } else {
        None
    }
}

fn cached_depth_integral(grid: &crate::dose::DoseGrid, y: usize) -> (Vec<f32>, Vec<f32>) {
    let [_, ny, nz] = grid.volume.shape;
    let y = y.min(ny.saturating_sub(1));
    let dz = grid.volume.axis(2);
    let face = grid.volume.origin[2] + nz as f32 * dz;
    let mut depth = Vec::with_capacity(nz);
    let mut dose = Vec::with_capacity(nz);
    for z in (0..nz).rev() {
        depth.push(face - (grid.volume.origin[2] + (z as f32 + 0.5) * dz));
        let sum = grid.integrals[2].get(y + ny * z).copied().unwrap_or(0.0);
        dose.push(sum * grid.volume.axis(1));
    }
    (depth, dose)
}

fn cached_lateral_integral(
    grid: &crate::dose::DoseGrid,
    x: usize,
    z: usize,
) -> (Vec<f32>, Vec<f32>) {
    let [nx, _, nz] = grid.volume.shape;
    let x = x.min(nx.saturating_sub(1));
    let z = z.min(nz.saturating_sub(1));
    let dx = grid.volume.axis(0);
    let x0 = grid.volume.origin[0] + (x as f32 + 0.5) * dx;
    let mut xs = Vec::with_capacity(nx);
    let mut dose = Vec::with_capacity(nx);
    for column in 0..nx {
        xs.push(grid.volume.origin[0] + (column as f32 + 0.5) * dx - x0);
        let sum = grid.integrals[1]
            .get(column + nx * z)
            .copied()
            .unwrap_or(0.0);
        dose.push(sum * grid.volume.axis(2));
    }
    (xs, dose)
}

fn integral_profile_axis(grid: &crate::dose::DoseGrid, kind: u8) -> (f32, f32) {
    let mut lo = 0.0f32;
    let mut hi = 0.0f32;
    let mut any = false;
    let extra = if kind == 1 {
        grid.volume.axis(2)
    } else {
        grid.volume.axis(1)
    };
    let fold = |values: &[f32], lo: &mut f32, hi: &mut f32, any: &mut bool| {
        for value in values {
            if !value.is_finite() {
                continue;
            }
            let shown = value * extra;
            if *any {
                *lo = lo.min(shown);
                *hi = hi.max(shown);
            } else {
                *lo = shown;
                *hi = shown;
                *any = true;
            }
        }
    };
    match kind {
        _ if grid.gamma => fold_cube(&grid.volume, kind, &mut lo, &mut hi, &mut any),
        1 => fold(&grid.integrals[1], &mut lo, &mut hi, &mut any),
        _ => fold(&grid.integrals[2], &mut lo, &mut hi, &mut any),
    }
    for volume in grid
        .sessions
        .iter()
        .chain(grid.companions.iter())
        .chain(grid.plans.iter())
        .flatten()
    {
        fold_cube(volume, kind, &mut lo, &mut hi, &mut any);
    }
    if !any || !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    if (hi - lo).abs() < 1.0e-4 {
        (lo - 0.5, hi + 0.5)
    } else if lo <= hi {
        (lo, hi)
    } else {
        (hi, lo)
    }
}

fn profile_kind(title: &str) -> Option<u8> {
    let title = title.to_ascii_lowercase();
    if title.starts_with("depth") {
        Some(0)
    } else if title.starts_with("lateral") {
        Some(1)
    } else {
        None
    }
}

fn bare_quantity(label: &str) -> &str {
    label.strip_suffix("·mm²").unwrap_or(label).trim()
}

fn profile_quantity(plot: &Plot, panel: usize) -> String {
    if profile_kind(&plot.panels[panel].title).is_some() {
        return bare_quantity(&plot.panels[panel].y_label).to_string();
    }
    plot.panels
        .iter()
        .find_map(|item| {
            let label = bare_quantity(&item.y_label);
            let name = label.to_ascii_lowercase();
            (name.starts_with("gy")
                || name.starts_with("mu")
                || name.starts_with("proton")
                || name.starts_with("gamma"))
            .then(|| label.to_string())
        })
        .unwrap_or_else(|| "Gy".to_string())
}

fn profile_span(plot: &Plot, panel: usize) -> (f32, f32, f32, f32) {
    let mut xmin = f32::MAX;
    let mut xmax = f32::MIN;
    let mut ymin = f32::MAX;
    let mut ymax = f32::MIN;
    for cloud in plot
        .live
        .iter()
        .filter(|cloud| cloud.panel == panel && cloud.dose && !cloud.crosshair)
    {
        for line in &cloud.lines {
            for point in [line.a, line.b] {
                xmin = xmin.min(point[0]);
                xmax = xmax.max(point[0]);
                ymin = ymin.min(point[1]);
                ymax = ymax.max(point[1]);
            }
        }
    }
    if !xmin.is_finite() || !xmax.is_finite() {
        return (0.0, 1.0, 0.0, 1.0);
    }
    if (xmax - xmin).abs() < 1.0e-4 {
        xmin -= 0.5;
        xmax += 0.5;
    }
    if !ymin.is_finite() || !ymax.is_finite() || (ymax - ymin).abs() < 1.0e-4 {
        ymin = if ymin.is_finite() { ymin - 0.5 } else { 0.0 };
        ymax = if ymax.is_finite() { ymax + 0.5 } else { 1.0 };
    }
    (xmin, xmax, ymin, ymax)
}

fn cursor_index(plane: u8, cursor: [usize; 3]) -> usize {
    match plane {
        1 => cursor[1],
        2 => cursor[0],
        _ => cursor[2],
    }
}

fn structure_color(id: u8) -> [f32; 4] {
    const INK: [[f32; 4]; 4] = [
        [0.95, 0.55, 0.2, 0.95],
        [0.35, 0.75, 0.95, 0.95],
        [0.55, 0.9, 0.45, 0.95],
        [0.9, 0.45, 0.7, 0.95],
    ];
    INK[(id as usize).saturating_sub(1) % INK.len()]
}

fn session_volume(dose: scan_kit_core::SessionDose) -> Option<Arc<scan_kit_core::Volume>> {
    if dose.values.is_empty() {
        return None;
    }
    let shape = [
        dose.shape[0] as usize,
        dose.shape[1] as usize,
        dose.shape[2] as usize,
    ];
    let n = shape[0].saturating_mul(shape[1]).saturating_mul(shape[2]);
    if n == 0 || dose.values.len() < n {
        return None;
    }
    let mut values = dose.values;
    values.truncate(n);
    Some(Arc::new(scan_kit_core::Volume {
        origin: dose.origin,
        shape,
        spacing: [dose.voxel.max(1e-3); 3],
        values,
    }))
}

fn fold_cube(volume: &scan_kit_core::Volume, kind: u8, lo: &mut f32, hi: &mut f32, any: &mut bool) {
    let [nx, ny, nz] = volume.shape;
    if nx == 0 || ny == 0 || nz == 0 {
        return;
    }
    // The sum carries (summed-axis spacing) × (fixed-axis spacing):
    // depth_integral uses dx·dy for Σx lines, lateral dy·dz for Σy.
    let along_x = volume.axis(0) * volume.axis(1);
    let along_y = volume.axis(1) * volume.axis(2);
    let mut touch = |sum: f32| {
        if !sum.is_finite() {
            return;
        }
        if *any {
            *lo = lo.min(sum);
            *hi = hi.max(sum);
        } else {
            *lo = sum;
            *hi = sum;
            *any = true;
        }
    };
    let sum_x = kind != 1;
    let sum_y = kind == 1;
    if sum_x {
        for y in 0..ny {
            for z in 0..nz {
                let mut sum = 0.0;
                for x in 0..nx {
                    sum += volume.get(x, y, z);
                }
                touch(sum * along_x);
            }
        }
    }
    if sum_y {
        for z in 0..nz {
            for x in 0..nx {
                let mut sum = 0.0;
                for y in 0..ny {
                    sum += volume.get(x, y, z);
                }
                touch(sum * along_y);
            }
        }
    }
}

fn profile_curves(
    grid: &crate::dose::DoseGrid,
    volume: &scan_kit_core::Volume,
    own: bool,
    kind: u8,
    at: [usize; 3],
    integrate: bool,
) -> Vec<(Vec<f32>, Vec<f32>)> {
    let [ix, iy, iz] = at;
    let mut series = Vec::new();
    match kind {
        // A gamma grid's cached planes are 2D gamma, not sums of this cube.
        0 if integrate && own && !grid.gamma => series.push(cached_depth_integral(grid, iy)),
        0 if integrate => series.push(volume.depth_integral(iy)),
        0 => series.push(volume.depth_profile(ix, iy)),
        _ if integrate && own && !grid.gamma => series.push(cached_lateral_integral(grid, ix, iz)),
        _ if integrate => series.push(volume.lateral_integral(ix, iz)),
        _ => series.push(volume.lateral_profile(ix, iy, iz)),
    }
    series
}

fn profile_lines(
    grid: &crate::dose::DoseGrid,
    kind: u8,
    cursor: [usize; 3],
    integrate: bool,
    fallback: [f32; 4],
) -> Vec<LineRec> {
    let count = grid.sessions.len().max(1);
    let focus = grid.session_focus.min(count - 1);
    let mut order: Vec<usize> = (0..count).filter(|index| *index != focus).collect();
    order.push(focus);
    let home = &grid.volume;
    let mm = [
        home.mm_of(0, cursor[0].min(home.shape[0].saturating_sub(1))),
        home.mm_of(1, cursor[1].min(home.shape[1].saturating_sub(1))),
        home.mm_of(2, cursor[2].min(home.shape[2].saturating_sub(1))),
    ];
    let mut lines = Vec::new();
    for index in order {
        let foreign = grid.sessions.get(index).and_then(|slot| slot.as_ref());
        let at = match foreign {
            Some(volume) => [
                volume.index_of(0, mm[0]),
                volume.index_of(1, mm[1]),
                volume.index_of(2, mm[2]),
            ],
            None => {
                if index != focus {
                    // An empty session has no profile — falling back to home
                    // would draw the focused curve in this session's color.
                    continue;
                }
                cursor
            }
        };
        let color = grid.session_colors.get(index).copied().unwrap_or(fallback);
        let volume = foreign.unwrap_or(home);
        push_profile_curves(
            &mut lines,
            grid,
            volume,
            foreign.is_none(),
            kind,
            at,
            integrate,
            color,
            1.0,
            1.5,
            LINE_SOLID,
        );
        if let Some(extra) = grid.companions.get(index).and_then(|slot| slot.as_ref()) {
            push_profile_curves(
                &mut lines,
                grid,
                extra,
                false,
                kind,
                index_mm(extra, mm),
                integrate,
                color,
                0.55,
                1.5,
                LINE_SOLID,
            );
        }
        if let Some(extra) = grid.plans.get(index).and_then(|slot| slot.as_ref()) {
            push_profile_curves(
                &mut lines,
                grid,
                extra,
                false,
                kind,
                index_mm(extra, mm),
                integrate,
                color,
                1.0,
                1.5,
                LINE_DASH,
            );
        }
    }
    lines
}

fn index_mm(volume: &scan_kit_core::Volume, mm: [f32; 3]) -> [usize; 3] {
    [
        volume.index_of(0, mm[0]),
        volume.index_of(1, mm[1]),
        volume.index_of(2, mm[2]),
    ]
}

fn push_profile_curves(
    lines: &mut Vec<LineRec>,
    grid: &crate::dose::DoseGrid,
    volume: &scan_kit_core::Volume,
    own: bool,
    kind: u8,
    at: [usize; 3],
    integrate: bool,
    color: [f32; 4],
    fade: f32,
    thickness: f32,
    pattern: u8,
) {
    for (curve, (xs, ys)) in profile_curves(grid, volume, own, kind, at, integrate)
        .into_iter()
        .enumerate()
    {
        let mut ink = if curve == 0 {
            color
        } else {
            [color[0], color[1], color[2], color[3] * 0.55]
        };
        ink[3] *= fade;
        stroke_profile(lines, xs, ys, ink, thickness, pattern);
    }
}

fn stroke_profile(
    lines: &mut Vec<LineRec>,
    xs: Vec<f32>,
    ys: Vec<f32>,
    color: [f32; 4],
    thickness: f32,
    pattern: u8,
) {
    let mut prev: Option<[f32; 3]> = None;
    for (x, y) in xs.into_iter().zip(ys) {
        if !x.is_finite() || !y.is_finite() {
            prev = None;
            continue;
        }
        let point = [x, y, 0.0];
        if let Some(start) = prev {
            lines.push(LineRec {
                a: start,
                b: point,
                color,
                thickness,
                id: 0,
                pattern,
                phase: 0.0,
            });
        }
        prev = Some(point);
    }
}

const FIELD_INK: [f32; 4] = [0.95, 0.72, 0.2, 0.95];

fn field_lines(field: [f32; 6], plane: u8, bounds: [f32; 4], turns: u8) -> Vec<LineRec> {
    if plane >= 3 || !(field[1] > field[0] && field[3] > field[2] && field[5] > field[4]) {
        return Vec::new();
    }
    let (x0, x1, y0, y1) = match plane {
        1 => (field[0], field[1], field[4], field[5]),
        2 => (field[2], field[3], field[4], field[5]),
        _ => (field[0], field[1], field[2], field[3]),
    };
    let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
    let end = |px: f32, py: f32| {
        let point = crate::dose::display_mm(px, py, bounds, turns);
        [point[0], point[1], 0.0]
    };
    (0..4)
        .map(|i| {
            let (ax, ay) = corners[i];
            let (bx, by) = corners[(i + 1) % 4];
            LineRec {
                a: end(ax, ay),
                b: end(bx, by),
                color: FIELD_INK,
                thickness: 1.5,
                id: 0,
                pattern: LINE_SOLID,
                phase: 0.0,
            }
        })
        .collect()
}

fn crosshair_lines(
    grid: &crate::dose::DoseGrid,
    plane: u8,
    cursor: [usize; 3],
    bounds: [f32; 4],
    turns: u8,
    color: [f32; 4],
) -> Vec<LineRec> {
    let volume = &grid.volume;
    let (x, y) = match plane {
        1 => (volume.mm_of(0, cursor[0]), volume.mm_of(2, cursor[2])),
        2 => (volume.mm_of(1, cursor[1]), volume.mm_of(2, cursor[2])),
        _ => (volume.mm_of(0, cursor[0]), volume.mm_of(1, cursor[1])),
    };
    let [xmin, xmax, ymin, ymax] = bounds;
    let ink = [color[0], color[1], color[2], 0.85];
    let end = |px: f32, py: f32| {
        let point = crate::dose::display_mm(px, py, bounds, turns);
        [point[0], point[1], 0.0]
    };
    vec![
        LineRec {
            a: end(x, ymin),
            b: end(x, ymax),
            color: ink,
            thickness: 1.0,
            id: 0,
            pattern: LINE_SOLID,
            phase: 0.0,
        },
        LineRec {
            a: end(xmin, y),
            b: end(xmax, y),
            color: ink,
            thickness: 1.0,
            id: 0,
            pattern: LINE_SOLID,
            phase: 0.0,
        },
    ]
}

fn hit_split(
    count: usize,
    width: u32,
    height: u32,
    row_weights: &[f32],
    row_splits: &[f32],
    x: f32,
    y: f32,
) -> Option<SplitGrab> {
    let rects = panel_rects(count, width, height, 2, &[], row_weights, row_splits, 0);
    let rows = count / 2;
    for row in 0..rows {
        let left = &rects[row * 2];
        let right = &rects[row * 2 + 1];
        if y >= left.y && y <= left.y + left.h && x >= left.x + left.w && x <= right.x {
            return Some(SplitGrab::Cols(row));
        }
    }
    for row in 0..rows.saturating_sub(1) {
        let above = &rects[row * 2];
        let below = &rects[(row + 1) * 2];
        if y >= above.y + above.h && y <= below.y && x >= above.x && x <= width as f32 {
            return Some(SplitGrab::Rows(row));
        }
    }
    None
}

fn row_split_layout(count: usize, columns: u32, row_weights: &[f32], row_splits: &[f32]) -> bool {
    columns == 2
        && count >= 2
        && count.is_multiple_of(2)
        && row_splits.len() == count
        && row_weights.len() == count / 2
}

fn panel_rects(
    count: usize,
    width: u32,
    height: u32,
    columns: u32,
    weights: &[f32],
    row_weights: &[f32],
    row_splits: &[f32],
    side: u32,
) -> Vec<PlotRect> {
    if count == 0 {
        return Vec::new();
    }
    if side > 0 && (side as usize) < count {
        // A weight per grid column plus one for the side column means the main
        // panels are a row-major grid and the side panels stack beside it.
        if columns > 1 && weights.len() == columns as usize + 1 {
            return grid_with_side(
                count,
                width,
                height,
                columns as usize,
                weights,
                side as usize,
            );
        }
        return side_column(count, width, height, weights, side as usize);
    }
    if row_split_layout(count, columns, row_weights, row_splits) {
        return split_rows(count, width, height, row_weights, row_splits);
    }
    let cols = if columns == 0 {
        (count as f32).sqrt().ceil() as usize
    } else {
        // Columns beyond the panel count are meaningless — an unvalidated
        // header value would size the weight/layout vectors into an abort.
        (columns.max(1) as usize).min(count.max(1))
    };
    let rows = count.div_ceil(cols);
    let gap = 12.0f32;
    let margin = 8.0f32;
    // Extra room on the right so the 1px frame is not cut by the canvas edge.
    let margin_right = 16.0f32;
    let inner_w = width as f32 - margin - margin_right - gap * (cols.saturating_sub(1) as f32);
    let col_weight: Vec<f32> = if weights.len() == cols {
        weights
            .iter()
            .map(|w| if w.is_finite() { w.max(0.0) } else { 0.0 })
            .collect()
    } else {
        vec![1.0; cols]
    };
    let weight_sum = col_weight.iter().sum::<f32>().max(1.0e-6);
    let mut col_x = Vec::with_capacity(cols);
    let mut col_w = Vec::with_capacity(cols);
    let mut x = margin;
    for (index, weight) in col_weight.iter().enumerate() {
        let cell_w = inner_w * weight / weight_sum;
        col_x.push(x);
        col_w.push(cell_w);
        x += cell_w;
        if index + 1 < cols {
            x += gap;
        }
    }
    let row_weight: Vec<f32> = if row_weights.len() == rows {
        row_weights
            .iter()
            .map(|w| if w.is_finite() { w.max(0.0) } else { 0.0 })
            .collect()
    } else {
        vec![1.0; rows]
    };
    let row_sum = row_weight.iter().sum::<f32>().max(1.0e-6);
    let inner_h = height as f32 - margin * 2.0 - gap * (rows.saturating_sub(1) as f32);
    let mut row_y = Vec::with_capacity(rows);
    let mut row_h = Vec::with_capacity(rows);
    let mut y = margin;
    for (index, weight) in row_weight.iter().enumerate() {
        let cell_h = inner_h * weight / row_sum;
        row_y.push(y);
        row_h.push(cell_h);
        y += cell_h;
        if index + 1 < rows {
            y += gap;
        }
    }
    (0..count)
        .map(|index| {
            let col = index % cols;
            let row = index / cols;
            PlotRect {
                x: col_x[col],
                y: row_y[row],
                w: col_w[col],
                h: row_h[row],
            }
        })
        .collect()
}

/// Three rows of two cells. `row_weights` is the vertical split. Each pair in
/// `row_splits` is that row's own horizontal split.
fn split_rows(
    count: usize,
    width: u32,
    height: u32,
    row_weights: &[f32],
    row_splits: &[f32],
) -> Vec<PlotRect> {
    let rows = count / 2;
    let gap = 12.0f32;
    let margin = 8.0f32;
    let margin_right = 16.0f32;
    let inner_h = height as f32 - margin * 2.0 - gap * (rows.saturating_sub(1) as f32);
    let clean: Vec<f32> = row_weights
        .iter()
        .map(|w| if w.is_finite() { w.max(0.0) } else { 0.0 })
        .collect();
    let row_sum = clean.iter().sum::<f32>().max(1.0e-6);
    let inner_w = width as f32 - margin - margin_right - gap;
    let mut rects = Vec::with_capacity(count);
    let mut y = margin;
    for row in 0..rows {
        let cell_h = inner_h * clean[row] / row_sum;
        let left = if row_splits[row * 2].is_finite() {
            row_splits[row * 2].max(0.0)
        } else {
            0.0
        };
        let right = if row_splits[row * 2 + 1].is_finite() {
            row_splits[row * 2 + 1].max(0.0)
        } else {
            0.0
        };
        let sum = (left + right).max(1.0e-6);
        let left_w = inner_w * left / sum;
        let right_w = inner_w * right / sum;
        rects.push(PlotRect {
            x: margin,
            y,
            w: left_w,
            h: cell_h,
        });
        rects.push(PlotRect {
            x: margin + left_w + gap,
            y,
            w: right_w,
            h: cell_h,
        });
        y += cell_h;
        if row + 1 < rows {
            y += gap;
        }
    }
    rects
}

/// Left column stacks `count - side` panels. The last `side` panels fill the right
/// column and share that same height.
fn side_column(
    count: usize,
    width: u32,
    height: u32,
    weights: &[f32],
    side: usize,
) -> Vec<PlotRect> {
    let main = count - side;
    let gap = 12.0f32;
    let margin = 8.0f32;
    let margin_right = 16.0f32;
    let inner_w = width as f32 - margin - margin_right - gap;
    let col_weight = if weights.len() == 2 {
        [
            if weights[0].is_finite() {
                weights[0].max(0.0)
            } else {
                0.0
            },
            if weights[1].is_finite() {
                weights[1].max(0.0)
            } else {
                0.0
            },
        ]
    } else {
        [1.0, 1.0]
    };
    let weight_sum = (col_weight[0] + col_weight[1]).max(1.0e-6);
    let left_w = inner_w * col_weight[0] / weight_sum;
    let right_w = inner_w * col_weight[1] / weight_sum;
    let inner_h = height as f32 - margin * 2.0;
    let mut rects = Vec::with_capacity(count);
    rects.extend(stack_column(main, margin, left_w, margin, inner_h, gap));
    rects.extend(stack_column(
        side,
        margin + left_w + gap,
        right_w,
        margin,
        inner_h,
        gap,
    ));
    rects
}

/// Main panels fill a row-major grid. The last `side` panels stack in the
/// column to the right of that grid and share its full height.
fn grid_with_side(
    count: usize,
    width: u32,
    height: u32,
    columns: usize,
    weights: &[f32],
    side: usize,
) -> Vec<PlotRect> {
    let main = count - side;
    // Columns beyond the main panels are meaningless, as in the ordinary
    // grid. The side weight is always the last input weight, so keep it
    // beside the clamped grid columns rather than treating it as a grid column.
    let cols = columns.max(1).min(main.max(1));
    let rows = main.div_ceil(cols).max(1);
    let gap = 12.0f32;
    let margin = 8.0f32;
    let margin_right = 16.0f32;
    let bands = cols + 1;
    let inner_w = width as f32 - margin - margin_right - gap * (bands.saturating_sub(1) as f32);
    let last = weights.len().saturating_sub(1);
    let weights: Vec<f32> = weights
        .iter()
        .enumerate()
        .filter(|(index, _)| *index < cols || *index == last)
        .map(|(_, w)| if w.is_finite() { w.max(0.0) } else { 0.0 })
        .collect();
    let weight_sum = weights.iter().sum::<f32>().max(1.0e-6);
    let mut col_x = Vec::with_capacity(bands);
    let mut col_w = Vec::with_capacity(bands);
    let mut x = margin;
    for (index, weight) in weights.iter().enumerate() {
        let cell_w = inner_w * weight / weight_sum;
        col_x.push(x);
        col_w.push(cell_w);
        x += cell_w;
        if index + 1 < bands {
            x += gap;
        }
    }
    let inner_h = height as f32 - margin * 2.0;
    let mut rects = Vec::with_capacity(count);
    let row_gaps = gap * rows.saturating_sub(1) as f32;
    let row_h = ((inner_h - row_gaps) / rows as f32).max(1.0);
    for index in 0..main {
        let col = index % cols;
        let row = index / cols;
        rects.push(PlotRect {
            x: col_x[col],
            y: margin + row as f32 * (row_h + gap),
            w: col_w[col],
            h: row_h,
        });
    }
    rects.extend(stack_column(
        side,
        col_x[cols],
        col_w[cols],
        margin,
        inner_h,
        gap,
    ));
    rects
}

fn stack_column(rows: usize, x: f32, w: f32, top: f32, inner_h: f32, gap: f32) -> Vec<PlotRect> {
    let rows = rows.max(1);
    let gaps = gap * rows.saturating_sub(1) as f32;
    let h = ((inner_h - gaps) / rows as f32).max(1.0);
    (0..rows)
        .map(|row| PlotRect {
            x,
            y: top + row as f32 * (h + gap),
            w,
            h,
        })
        .collect()
}

fn hit_cell(layout: &[Cell], x: f32, y: f32) -> Option<usize> {
    layout.iter().position(|cell| inside(cell.cell, x, y))
}

fn hit_plot(layout: &[Cell], x: f32, y: f32) -> Option<usize> {
    layout.iter().position(|cell| inside(cell.plot, x, y))
}

fn inside(rect: PlotRect, x: f32, y: f32) -> bool {
    x >= rect.x && y >= rect.y && x < rect.x + rect.w && y < rect.y + rect.h
}

fn scissor(plot: PlotRect, width: u32, height: u32) -> (u32, u32, u32, u32) {
    // `snap_plot` makes this an exact pixel range. Truncation is that range.
    let x = (plot.x.max(0.0) as u32).min(width.saturating_sub(1));
    let y = (plot.y.max(0.0) as u32).min(height.saturating_sub(1));
    if plot.w <= 0.0 || plot.h <= 0.0 {
        // A dead cell owns no pixels — a forced 1-px scissor still paints
        // the collapsed mark dot into the neighbor's gutter.
        return (x, y, 0, 0);
    }
    let w = (plot.w.max(1.0) as u32).min(width.saturating_sub(x)).max(1);
    let h = (plot.h.max(1.0) as u32)
        .min(height.saturating_sub(y))
        .max(1);
    (x, y, w, h)
}

/// Inclusive pixel bounds of the scissor, in i64 so clamped loops can't wrap.
#[cfg(not(target_arch = "wasm32"))]
fn clip_pixels(plot: PlotRect, width: u32, height: u32) -> (i64, i64, i64, i64) {
    let (sx, sy, sw, sh) = scissor(plot, width, height);
    (
        sx as i64,
        sy as i64,
        sx as i64 + sw as i64 - 1,
        sy as i64 + sh as i64 - 1,
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn fill_quad_cpu(
    frame: &mut [u8],
    width: u32,
    height: u32,
    matrix: &[f32; 16],
    quad: &QuadRec,
    marks: &Marks,
    plot: PlotRect,
) {
    // The GPU clip discards any primitive a NaN projects from — a NaN
    // ordinate would cast to 0 and smear or erase across the scissor.
    if !quad.a.iter().all(|v| v.is_finite())
        || !quad.b.iter().all(|v| v.is_finite())
        || quad.c.is_some_and(|c| !c.iter().all(|v| v.is_finite()))
    {
        return;
    }
    if let Some(c) = quad.c {
        let p0 = project(
            *matrix,
            [quad.a[0], quad.a[1], 0.0],
            width as f32,
            height as f32,
        );
        let p1 = project(
            *matrix,
            [quad.b[0], quad.b[1], 0.0],
            width as f32,
            height as f32,
        );
        let p2 = project(*matrix, [c[0], c[1], 0.0], width as f32, height as f32);
        let pts = [p0, p1, p2];
        let (x_lo, y_lo, x_hi, y_hi) = clip_pixels(plot, width, height);
        let min_x = pts.iter().map(|p| p[0]).fold(f32::MAX, f32::min).floor() as i64;
        let max_x = pts.iter().map(|p| p[0]).fold(f32::MIN, f32::max).ceil() as i64;
        let min_y = pts.iter().map(|p| p[1]).fold(f32::MAX, f32::min).floor() as i64;
        let max_y = pts.iter().map(|p| p[1]).fold(f32::MIN, f32::max).ceil() as i64;
        for y in min_y.max(y_lo)..=max_y.min(y_hi) {
            for x in min_x.max(x_lo)..=max_x.min(x_hi) {
                if owns_pixel_px([x as f32 + 0.5, y as f32 + 0.5], pts[0], pts[1], pts[2]) {
                    blend(
                        frame,
                        width,
                        height,
                        x as i32,
                        y as i32,
                        quad.color,
                        Some(plot),
                    );
                }
            }
        }
        return;
    }
    let p0 = project(
        *matrix,
        [quad.a[0], quad.a[1], 0.0],
        width as f32,
        height as f32,
    );
    let p1 = project(
        *matrix,
        [quad.b[0], quad.b[1], 0.0],
        width as f32,
        height as f32,
    );
    let left = p0[0].min(p1[0]);
    let right = p0[0].max(p1[0]);
    let top = p0[1].min(p1[1]);
    let bottom = p0[1].max(p1[1]);
    // The GPU pass produces no fragments for a zero-area quad — the CPU
    // coverage math would still paint a sliver at a pixel center.
    if right == left || bottom == top {
        return;
    }
    let span_x = (right - left).max(1.0);
    let span_y = (bottom - top).max(1.0);
    let (x_lo, y_lo, x_hi, y_hi) = clip_pixels(plot, width, height);
    for y in (top.floor() as i64).max(y_lo)..=(bottom.ceil() as i64).min(y_hi) {
        for x in (left.floor() as i64).max(x_lo)..=(right.ceil() as i64).min(x_hi) {
            let x = x as i32;
            let y = y as i32;
            // fs_quad feathers the grown quad's edge the same way.
            let outside = (left - (x as f32 + 0.5))
                .max((x as f32 + 0.5) - right)
                .max((top - (y as f32 + 0.5)).max((y as f32 + 0.5) - bottom));
            let coverage = (0.5 - outside).clamp(0.0, 1.0);
            // NaN coverage must not reach blend — a NaN alpha erases.
            if coverage <= 0.0 || coverage.is_nan() {
                continue;
            }
            let mut color = if let Some(index) = quad.heatmap.filter(|_| quad.heat > 0.5) {
                // uv interpolates the +1px-grown quad — the same mapping the
                // shader samples mark_tex with.
                let u = (x as f32 + 0.5 - left + 1.0) / (span_x + 2.0);
                let v = (y as f32 + 0.5 - top + 1.0) / (span_y + 2.0);
                let (cols, rows) = marks.heatmap_size[index];
                heat_texel(&marks.heatmaps[index], cols, rows, u, v)
            } else {
                quad.color
            };
            color[3] *= coverage;
            blend(frame, width, height, x, y, color, Some(plot));
        }
    }
}

fn stamp_panel_dashes(
    live: &mut [LiveCloud],
    panel: usize,
    matrix: [f32; 16],
    width: u32,
    height: u32,
) {
    for cloud in live.iter_mut().filter(|cloud| cloud.panel == panel) {
        stamp_dash(&mut cloud.lines, matrix, width, height);
    }
}

/// Pixel phase along each patterned polyline, for the camera that is about to draw.
fn stamp_dash(lines: &mut [LineRec], matrix: [f32; 16], width: u32, height: u32) {
    let mut prev: Option<[f32; 3]> = None;
    let mut acc = 0.0f32;
    for line in lines.iter_mut() {
        let joins = prev.is_some_and(|point| point == line.a);
        if !joins || line.pattern == LINE_SOLID {
            acc = 0.0;
        }
        if line.pattern == LINE_SOLID {
            line.phase = 0.0;
        } else {
            line.phase = acc;
            let mut pa = project(matrix, line.a, width as f32, height as f32);
            let mut pb = project(matrix, line.b, width as f32, height as f32);
            snap_hairline(&mut pa, &mut pb);
            acc += (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
        }
        prev = Some(line.b);
    }
}

/// Same rule as `vs_line`: an axis-aligned stroke moves onto one pixel center.
fn snap_hairline(pa: &mut [f32; 2], pb: &mut [f32; 2]) {
    let dx = (pa[0] - pb[0]).abs();
    let dy = (pa[1] - pb[1]).abs();
    if dx < 0.05 && dy >= dx {
        let x = ((pa[0] + pb[0]) * 0.5).floor() + 0.5;
        pa[0] = x;
        pb[0] = x;
    } else if dy < 0.05 {
        let y = ((pa[1] + pb[1]) * 0.5).floor() + 0.5;
        pa[1] = y;
        pb[1] = y;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn stroke_cpu(
    frame: &mut [u8],
    width: u32,
    height: u32,
    matrix: &[f32; 16],
    line: &LineRec,
    plot: PlotRect,
) {
    let mut pa = project(*matrix, line.a, width as f32, height as f32);
    let mut pb = project(*matrix, line.b, width as f32, height as f32);
    snap_hairline(&mut pa, &mut pb);
    let radius = line.thickness.max(1.0) * 0.5;
    // Clip to the padded scissor first — a far-offscreen endpoint saturates
    // project() to i32::MAX and the clipped segment is all that can paint.
    let (x_lo, y_lo, x_hi, y_hi) = clip_pixels(plot, width, height);
    let pad = radius + 2.0;
    let (bx_lo, by_lo) = (x_lo as f32 - pad, y_lo as f32 - pad);
    let (bx_hi, by_hi) = (x_hi as f32 + pad, y_hi as f32 + pad);
    if !pa[0].is_finite() || !pa[1].is_finite() || !pb[0].is_finite() || !pb[1].is_finite() {
        return;
    }
    let d = [pb[0] - pa[0], pb[1] - pa[1]];
    let full_len = d[0].hypot(d[1]);
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (p, q) in [
        (-d[0], pa[0] - bx_lo),
        (d[0], bx_hi - pa[0]),
        (-d[1], pa[1] - by_lo),
        (d[1], by_hi - pa[1]),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
            if t0 > t1 {
                return;
            }
        }
    }
    let a = [pa[0] + d[0] * t0, pa[1] + d[1] * t0];
    let b = [pa[0] + d[0] * t1, pa[1] + d[1] * t1];
    pa = a;
    pb = b;
    // The pattern is stamped along the unclipped segment — a clipped a-side
    // still phases dashes/dots from the true start, matching fs_line.
    let phase = line.phase + t0 * full_len;
    let ab = [pb[0] - pa[0], pb[1] - pa[1]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1];
    let len = len2.sqrt().max(0.001);
    let pad = radius + 1.5;
    let x0 = ((pa[0].min(pb[0]) - pad).floor() as i64).max(x_lo);
    let y0 = ((pa[1].min(pb[1]) - pad).floor() as i64).max(y_lo);
    let x1 = ((pa[0].max(pb[0]) + pad).ceil() as i64).min(x_hi);
    let y1 = ((pa[1].max(pb[1]) + pad).ceil() as i64).min(y_hi);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let point = [x as f32 + 0.5, y as f32 + 0.5];
            let t = if len2 < 1.0e-6 {
                0.0
            } else {
                (((point[0] - pa[0]) * ab[0] + (point[1] - pa[1]) * ab[1]) / len2).clamp(0.0, 1.0)
            };
            let q = [pa[0] + ab[0] * t, pa[1] + ab[1] * t];
            let dist = (point[0] - q[0]).hypot(point[1] - q[1]);
            let coverage = pattern_coverage(dist, radius, phase + t * len, line.pattern);
            // An inf/NaN phase yields NaN coverage — skip, don't erase.
            if coverage <= 0.0 || coverage.is_nan() {
                continue;
            }
            let mut ink = line.color;
            ink[3] *= coverage;
            blend(frame, width, height, x as i32, y as i32, ink, Some(plot));
        }
    }
}

fn pattern_code(pattern: u8) -> f32 {
    match pattern {
        LINE_DASH => 1.0,
        LINE_DOT => 2.0,
        _ => 0.0,
    }
}

/// Same filter as `stroke_coverage` in the plot shader.
#[cfg(not(target_arch = "wasm32"))]
fn pattern_coverage(dist: f32, radius: f32, along: f32, pattern: u8) -> f32 {
    let body = (radius + 0.5 - dist).clamp(0.0, 1.0);
    match pattern {
        LINE_DOT => {
            let period = 5.0;
            let u = along - period * (along / period).floor();
            let along_d = u.min(period - u);
            let dot = radius.max(1.25);
            (dot + 0.5 - along_d.hypot(dist)).clamp(0.0, 1.0)
        }
        LINE_DASH => {
            let on = 8.0;
            let period = 12.0;
            let u = along - period * (along / period).floor();
            let edge = 0.65;
            let gate = smoothstep(0.0, edge, u) * (1.0 - smoothstep(on - edge, on, u));
            body * gate
        }
        _ => body,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    let t = if span.abs() < 1.0e-6 {
        if x < edge0 {
            0.0
        } else {
            1.0
        }
    } else {
        ((x - edge0) / span).clamp(0.0, 1.0)
    };
    t * t * (3.0 - 2.0 * t)
}

/// Bilinear fetch matching `mark_samp` (Linear + clamp). uv covers the grown
/// quad; texel space is `uv * dim - 0.5`.
#[cfg(not(target_arch = "wasm32"))]
fn heat_texel(px: &[u8], cols: u32, rows: u32, u: f32, v: f32) -> [f32; 4] {
    let fx = (u * cols as f32 - 0.5).clamp(0.0, cols as f32 - 1.0);
    let fy = (v * rows as f32 - 0.5).clamp(0.0, rows as f32 - 1.0);
    let x0 = fx as u32;
    let y0 = fy as u32;
    let x1 = (x0 + 1).min(cols.saturating_sub(1));
    let y1 = (y0 + 1).min(rows.saturating_sub(1));
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    debug_assert_eq!(px.len(), (cols * rows * 4) as usize);
    let read = |x: u32, y: u32| {
        let i = (y * cols + x) as usize * 4;
        [
            px[i] as f32 / 255.0,
            px[i + 1] as f32 / 255.0,
            px[i + 2] as f32 / 255.0,
            px[i + 3] as f32 / 255.0,
        ]
    };
    let mix4 = |a: [f32; 4], b: [f32; 4], t: f32| {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            a[3] + (b[3] - a[3]) * t,
        ]
    };
    mix4(
        mix4(read(x0, y0), read(x1, y0), tx),
        mix4(read(x0, y1), read(x1, y1), tx),
        ty,
    )
}

/// Bilinear fetch matching `mark_samp` (Linear + clamp) on the R8 glyph
/// atlas — the coverage `fs_text` reads at the interpolated uv.
#[cfg(not(target_arch = "wasm32"))]
fn glyph_texel(pixels: &[u8], size: u32, u: f32, v: f32) -> f32 {
    let fx = (u * size as f32 - 0.5).clamp(0.0, size as f32 - 1.0);
    let fy = (v * size as f32 - 0.5).clamp(0.0, size as f32 - 1.0);
    let x0 = fx as u32;
    let y0 = fy as u32;
    let x1 = (x0 + 1).min(size.saturating_sub(1));
    let y1 = (y0 + 1).min(size.saturating_sub(1));
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    debug_assert_eq!(pixels.len(), (size * size) as usize);
    let read = |x: u32, y: u32| pixels[(y * size + x) as usize] as f32 / 255.0;
    let top = read(x0, y0) + (read(x1, y0) - read(x0, y0)) * tx;
    let bottom = read(x0, y1) + (read(x1, y1) - read(x0, y1)) * tx;
    top + (bottom - top) * ty
}

#[cfg(not(target_arch = "wasm32"))]
fn disc_cpu(
    frame: &mut [u8],
    width: u32,
    height: u32,
    center: [f32; 2],
    radius: f32,
    color: [f32; 4],
    plot: PlotRect,
) {
    // A NaN center would cast to the origin — the GPU discards the point.
    if !center.iter().all(|v| v.is_finite()) || !radius.is_finite() {
        return;
    }
    let (x_lo, y_lo, x_hi, y_hi) = clip_pixels(plot, width, height);
    // A payload radius can exceed i64::MAX — a disc bigger than the canvas
    // covers it anyway, so clamp before the cast, not after.
    let r = radius.min(width.max(height) as f32 + 4.0).ceil() as i64 + 1;
    let cx = center[0].round() as i64;
    let cy = center[1].round() as i64;
    // Extreme payload centers saturate the cast — saturate the bounding box
    // the same way so cx + r can't wrap back inside the clip window.
    let (y0, y1) = (
        cy.saturating_sub(r).max(y_lo),
        cy.saturating_add(r).min(y_hi),
    );
    let (x0, x1) = (
        cx.saturating_sub(r).max(x_lo),
        cx.saturating_add(r).min(x_hi),
    );
    if x0 > x1 || y0 > y1 {
        return;
    }
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - center[0];
            let dy = y as f32 + 0.5 - center[1];
            let dist = (dx * dx + dy * dy).sqrt();
            let coverage = (radius + 0.5 - dist).clamp(0.0, 1.0);
            if coverage <= 0.0 {
                continue;
            }
            let mut ink = color;
            ink[3] *= coverage;
            blend(frame, width, height, x as i32, y as i32, ink, Some(plot));
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn blit_glyph(frame: &mut [u8], width: u32, height: u32, matrix: &[f32; 16], glyph: &GlyphRec) {
    // A NaN anchor, offset, size, or uv floors to 0 and stamps the glyph at
    // the corner — the GPU discards the vertex.
    if !glyph.anchor.iter().all(|v| v.is_finite())
        || !glyph.offset.iter().all(|v| v.is_finite())
        || !glyph.size.iter().all(|v| v.is_finite())
        || !glyph.uv.iter().all(|v| v.is_finite())
    {
        return;
    }
    let origin = if glyph.anchor[3] > 0.5 {
        project(
            *matrix,
            [glyph.anchor[0], glyph.anchor[1], glyph.anchor[2]],
            width as f32,
            height as f32,
        )
    } else {
        [glyph.anchor[0], glyph.anchor[1]]
    };
    if !origin[0].is_finite() || !origin[1].is_finite() {
        // NaN as i32 is 0 — an unprojectable anchor would stamp the
        // glyph's pixels at the frame corner.
        return;
    }
    // A zero-size quad emits no fragments.
    if glyph.size[0] <= 0.0 || glyph.size[1] <= 0.0 {
        return;
    }
    let font = atlas();
    let (sin_t, cos_t) = glyph.anchor[2].sin_cos();
    let turned = glyph.anchor[3] < 0.5 && glyph.anchor[2] > 0.5;
    let spun = glyph.anchor[3] < -0.5;
    // vs_text turns `offset + xy * size` about the anchor and fs_text samples
    // the atlas bilinearly at the interpolated uv. Walk the quad's pixel
    // bbox, invert the turn per pixel center, and fetch the same way so the
    // CPU fallback matches the GPU picture.
    let turn = |x: f32, y: f32| -> [f32; 2] {
        if spun {
            [cos_t * x - sin_t * y, sin_t * x + cos_t * y]
        } else if turned {
            [y, -x]
        } else {
            [x, y]
        }
    };
    let unturn = |x: f32, y: f32| -> [f32; 2] {
        if spun {
            [cos_t * x + sin_t * y, -sin_t * x + cos_t * y]
        } else if turned {
            [-y, x]
        } else {
            [x, y]
        }
    };
    let corner = turn(glyph.offset[0], glyph.offset[1]);
    let base = [origin[0] + corner[0], origin[1] + corner[1]];
    let edge_x = turn(glyph.size[0], 0.0);
    let edge_y = turn(0.0, glyph.size[1]);
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for cx in [0.0, 1.0] {
        for cy in [0.0, 1.0] {
            let px = base[0] + cx * edge_x[0] + cy * edge_y[0];
            let py = base[1] + cx * edge_x[1] + cy * edge_y[1];
            min_x = min_x.min(px);
            min_y = min_y.min(py);
            max_x = max_x.max(px);
            max_y = max_y.max(py);
        }
    }
    // A pixel of pad covers fp noise on the quad edges; the xy test below
    // still decides coverage and blend() bounds-checks.
    let x_lo = (min_x.floor() as i64).saturating_sub(1).max(0);
    let x_hi = (max_x.ceil() as i64)
        .saturating_add(1)
        .min(i64::from(width) - 1);
    let y_lo = (min_y.floor() as i64).saturating_sub(1).max(0);
    let y_hi = (max_y.ceil() as i64)
        .saturating_add(1)
        .min(i64::from(height) - 1);
    if x_lo > x_hi || y_lo > y_hi {
        return;
    }
    for y in y_lo..=y_hi {
        for x in x_lo..=x_hi {
            // The pixel center back into quad coords: unturn yields
            // (xy.x * w, xy.y * h) for the fragment's interpolated uv.
            let local = unturn(x as f32 + 0.5 - base[0], y as f32 + 0.5 - base[1]);
            let fx = local[0] / glyph.size[0];
            let fy = local[1] / glyph.size[1];
            if !(0.0..=1.0).contains(&fx) || !(0.0..=1.0).contains(&fy) {
                continue;
            }
            let u = glyph.uv[0] + fx * (glyph.uv[2] - glyph.uv[0]);
            let v = glyph.uv[1] + fy * (glyph.uv[3] - glyph.uv[1]);
            let coverage = glyph_texel(&font.pixels, font.size, u, v);
            if coverage <= 0.0 {
                continue;
            }
            let mut color = glyph.color;
            color[3] *= coverage;
            blend(frame, width, height, x as i32, y as i32, color, None);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn blend(
    frame: &mut [u8],
    width: u32,
    height: u32,
    x: i32,
    y: i32,
    color: [f32; 4],
    plot: Option<PlotRect>,
) {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
        return;
    }
    if let Some(plot) = plot {
        let (sx, sy, sw, sh) = scissor(plot, width, height);
        let (x, y) = (x as u32, y as u32);
        if x < sx || y < sy || x >= sx + sw || y >= sy + sh {
            return;
        }
    }
    let index = (y as u32 * width + x as u32) as usize;
    if index >= frame.len() / 4 {
        return;
    }
    let alpha = color[3].clamp(0.0, 1.0);
    // clamp propagates NaN — a NaN alpha passes the gate below and a NaN
    // rgb writes 0 into the destination: a crafted mark could erase pixels.
    if !alpha.is_finite() || alpha < 0.004 {
        return;
    }
    let pixel = index * 4;
    for channel in 0..3 {
        let rgb = if color[channel].is_finite() {
            color[channel].clamp(0.0, 1.0)
        } else {
            0.0
        };
        let src = rgb * alpha * 255.0;
        let dst = frame[pixel + channel] as f32;
        frame[pixel + channel] = (src + dst * (1.0 - alpha)).round().clamp(0.0, 255.0) as u8;
    }
    // Premultiplied-alpha blending keeps the composited alpha — a transparent
    // background must not turn opaque wherever a mark touched.
    let dst_a = frame[pixel + 3] as f32 / 255.0;
    frame[pixel + 3] = ((alpha + dst_a * (1.0 - alpha)) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8;
}

// Instance word layouts. Words past the `*_ATTRS` tables (`id`, the heatmap
// index, padding) never reach the shader. Only the payload and hover read them.

pub(crate) fn encode_lines(lines: &[LineRec]) -> Vec<u8> {
    let mut out = Vec::with_capacity(lines.len() * LINE_STRIDE as usize);
    for line in lines {
        push_line_word(&mut out, line);
    }
    debug_assert_eq!(out.len(), lines.len() * LINE_STRIDE as usize);
    out
}

fn push_line_word(out: &mut Vec<u8>, line: &LineRec) {
    let mut word = [0u8; LINE_STRIDE as usize];
    store_line(&mut word, line);
    out.extend_from_slice(&word);
}

fn store_line(word: &mut [u8], line: &LineRec) {
    word.fill(0);
    store_f32(word, 0, line.a[0]);
    store_f32(word, 1, line.a[1]);
    store_f32(word, 2, line.a[2]);
    store_f32(word, 3, pattern_code(line.pattern));
    store_f32(word, 4, line.b[0]);
    store_f32(word, 5, line.b[1]);
    store_f32(word, 6, line.b[2]);
    store_f32(word, 7, line.phase);
    store_f32(word, 8, line.color[0]);
    store_f32(word, 9, line.color[1]);
    store_f32(word, 10, line.color[2]);
    store_f32(word, 11, line.color[3]);
    store_f32(word, 12, line.thickness);
    store_u32(word, 13, line.id);
}

fn store_f32(word: &mut [u8], index: usize, value: f32) {
    let start = index * 4;
    word[start..start + 4].copy_from_slice(&value.to_le_bytes());
}

fn store_u32(word: &mut [u8], index: usize, value: u32) {
    let start = index * 4;
    word[start..start + 4].copy_from_slice(&value.to_le_bytes());
}

pub(crate) fn decode_lines(bytes: &[u8]) -> Vec<LineRec> {
    let (chunks, _) = bytes.as_chunks::<{ LINE_STRIDE as usize }>();
    chunks
        .iter()
        .map(|chunk| LineRec {
            a: [f32_at(chunk, 0), f32_at(chunk, 1), f32_at(chunk, 2)],
            b: [f32_at(chunk, 4), f32_at(chunk, 5), f32_at(chunk, 6)],
            color: f32x4_at(chunk, 8),
            thickness: f32_at(chunk, 12),
            id: u32_at(chunk, 13),
            pattern: {
                let pattern = f32_at(chunk, 3);
                if pattern < 0.5 {
                    LINE_SOLID
                } else if pattern > 1.5 {
                    LINE_DOT
                } else {
                    LINE_DASH
                }
            },
            phase: f32_at(chunk, 7),
        })
        .collect()
}

pub(crate) fn encode_points(points: &[PointRec]) -> Vec<u8> {
    let mut out = Vec::with_capacity(points.len() * POINT_STRIDE as usize);
    for point in points {
        push4(&mut out, [point.p[0], point.p[1], point.p[2], point.radius]);
        push4(&mut out, point.color);
        push_u32(&mut out, point.id);
        push_f32(&mut out, point.time);
        push_u32(&mut out, 0);
        push_u32(&mut out, 0);
    }
    debug_assert_eq!(out.len(), points.len() * POINT_STRIDE as usize);
    out
}

pub(crate) fn decode_points(bytes: &[u8]) -> Vec<PointRec> {
    let (chunks, _) = bytes.as_chunks::<{ POINT_STRIDE as usize }>();
    chunks
        .iter()
        .map(|chunk| PointRec {
            p: [f32_at(chunk, 0), f32_at(chunk, 1), f32_at(chunk, 2)],
            radius: f32_at(chunk, 3),
            color: f32x4_at(chunk, 4),
            id: u32_at(chunk, 8),
            time: f32_at(chunk, 9),
        })
        .collect()
}

pub(crate) fn encode_quads(quads: &[QuadRec]) -> Vec<u8> {
    let mut out = Vec::with_capacity(quads.len() * QUAD_STRIDE as usize);
    for quad in quads {
        let [cx, cy] = quad.c.unwrap_or([0.0, 0.0]);
        push4(
            &mut out,
            [
                quad.a[0],
                quad.a[1],
                quad.heat,
                if quad.c.is_some() { 1.0 } else { 0.0 },
            ],
        );
        push4(&mut out, [quad.b[0], quad.b[1], cx, cy]);
        push4(&mut out, quad.color);
        push_u32(&mut out, quad.id);
        // 0 is a solid quad, so the heatmap index is stored plus 1.
        push_u32(&mut out, quad.heatmap.map_or(0, |index| index as u32 + 1));
        push_u32(&mut out, 0);
        push_u32(&mut out, 0);
    }
    debug_assert_eq!(out.len(), quads.len() * QUAD_STRIDE as usize);
    out
}

pub(crate) fn decode_quads(bytes: &[u8]) -> Vec<QuadRec> {
    let (chunks, _) = bytes.as_chunks::<{ QUAD_STRIDE as usize }>();
    chunks
        .iter()
        .map(|chunk| QuadRec {
            a: [f32_at(chunk, 0), f32_at(chunk, 1)],
            heat: f32_at(chunk, 2),
            b: [f32_at(chunk, 4), f32_at(chunk, 5)],
            c: if f32_at(chunk, 3) > 0.5 {
                Some([f32_at(chunk, 6), f32_at(chunk, 7)])
            } else {
                None
            },
            color: f32x4_at(chunk, 8),
            id: u32_at(chunk, 12),
            heatmap: u32_at(chunk, 13).checked_sub(1).map(|index| index as usize),
        })
        .collect()
}

fn f32_at(chunk: &[u8], word: usize) -> f32 {
    f32::from_le_bytes(chunk[word * 4..word * 4 + 4].try_into().unwrap())
}

fn f32x4_at(chunk: &[u8], word: usize) -> [f32; 4] {
    std::array::from_fn(|offset| f32_at(chunk, word + offset))
}

fn u32_at(chunk: &[u8], word: usize) -> u32 {
    u32::from_le_bytes(chunk[word * 4..word * 4 + 4].try_into().unwrap())
}

fn encode_glyphs(glyphs: &[GlyphRec]) -> Vec<u8> {
    let mut out = Vec::with_capacity(glyphs.len() * GLYPH_STRIDE as usize);
    for glyph in glyphs {
        push4(&mut out, glyph.anchor);
        push4(
            &mut out,
            [
                glyph.offset[0],
                glyph.offset[1],
                glyph.size[0],
                glyph.size[1],
            ],
        );
        push4(&mut out, glyph.uv);
        push4(&mut out, glyph.color);
    }
    out
}

fn encode_uniform(
    matrix: [f32; 16],
    width: f32,
    height: f32,
    dose: [[f32; 4]; 10],
    spacing_yz: [f32; 2],
) -> [u8; UNIFORM_BYTES] {
    let mut out = [0u8; UNIFORM_BYTES];
    for (index, value) in matrix.iter().enumerate() {
        out[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    out[64..68].copy_from_slice(&width.to_le_bytes());
    out[68..72].copy_from_slice(&height.to_le_bytes());
    out[72..76].copy_from_slice(&spacing_yz[0].to_le_bytes());
    out[76..80].copy_from_slice(&spacing_yz[1].to_le_bytes());
    for (index, row) in dose.iter().enumerate() {
        for (lane, value) in row.iter().enumerate() {
            let at = 80 + (index * 4 + lane) * 4;
            out[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    out
}

fn push4(out: &mut Vec<u8>, value: [f32; 4]) {
    for channel in value {
        push_f32(out, channel);
    }
}

fn push_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn uniform_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("uniform"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: Some(NonZeroU64::new(UNIFORM_BYTES as u64).unwrap()),
            }),
        }],
    })
}

fn textured_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    texture: &wgpu::Texture,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let view = texture.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("texture"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn reuse_line_buffer(
    previous: &mut Plot,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    offset: u64,
    suffix: &[u8],
) -> wgpu::Buffer {
    let gpu = previous
        .gpu
        .as_mut()
        .expect("trace lines are already uploaded");
    let needed = (offset + suffix.len() as u64).max(4);
    let dummy = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lines-moved"),
        size: 4,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let current = std::mem::replace(&mut gpu.lines, dummy);
    if current.size() >= needed {
        if !suffix.is_empty() {
            queue.write_buffer(&current, offset, suffix);
        }
        return current;
    }
    let next = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lines"),
        size: needed,
        usage: wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    if offset > 0 && current.size() >= offset {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(&current, 0, &next, 0, offset);
        queue.submit(Some(encoder.finish()));
    }
    if !suffix.is_empty() {
        queue.write_buffer(&next, offset, suffix);
    }
    next
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn stitched_line_bytes(previous: &Plot, prefix_bytes: usize, suffix: &[u8]) -> Option<Vec<u8>> {
    let encoded = previous.encoded.as_ref()?;
    if encoded.lines.len() < prefix_bytes {
        return None;
    }
    let mut bytes = Vec::with_capacity(prefix_bytes + suffix.len());
    bytes.extend_from_slice(&encoded.lines[..prefix_bytes]);
    bytes.extend_from_slice(suffix);
    Some(bytes)
}

fn upload_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    bytes: &[u8],
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.len().max(4) as u64,
        usage: wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        queue.write_buffer(&buffer, 0, bytes);
    }
    buffer
}

// Grow-only: bytes past the new prefix are stale from prior frames — every
// draw range must be recomputed and bounded to the bytes just written.
fn write_grow(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    slot: &mut Option<wgpu::Buffer>,
    bytes: &[u8],
) {
    if bytes.is_empty() {
        return;
    }
    let needed = bytes.len() as u64;
    if slot
        .as_ref()
        .map(|buffer| buffer.size() < needed)
        .unwrap_or(true)
    {
        *slot = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dynamic"),
            size: needed,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
    queue.write_buffer(slot.as_ref().unwrap(), 0, bytes);
}

fn write_rgba_row(queue: &wgpu::Queue, texture: &wgpu::Texture, row: &[u8], cols: u32, y: u32) {
    let cols = cols.max(1);
    let row_bytes = cols * 4;
    let stride = row_bytes.next_multiple_of(256);
    let mut padded = vec![0u8; stride as usize];
    let take = row.len().min(row_bytes as usize);
    padded[..take].copy_from_slice(&row[..take]);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d { x: 0, y, z: 0 },
            aspect: wgpu::TextureAspect::All,
        },
        &padded,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: cols,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
}

fn write_rgba(queue: &wgpu::Queue, texture: &wgpu::Texture, pixels: &[u8], cols: u32, rows: u32) {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let row_bytes = cols * 4;
    let stride = row_bytes.next_multiple_of(256);
    let mut padded = vec![0u8; (stride * rows) as usize];
    for row in 0..rows {
        let src = (row * row_bytes) as usize;
        let dst = (row * stride) as usize;
        let end = src + row_bytes as usize;
        if end <= pixels.len() {
            padded[dst..dst + row_bytes as usize].copy_from_slice(&pixels[src..end]);
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &padded,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride),
            rows_per_image: Some(rows),
        },
        wgpu::Extent3d {
            width: cols,
            height: rows,
            depth_or_array_layers: 1,
        },
    );
}

fn volume_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    dose: &wgpu::Texture,
    bricks: &wgpu::Texture,
    integral: &wgpu::Texture,
) -> wgpu::BindGroup {
    let dose_view = dose.create_view(&Default::default());
    let brick_view = bricks.create_view(&Default::default());
    let integral_view = integral.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dose-volume"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&dose_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&brick_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&integral_view),
            },
        ],
    })
}

fn integral_planes(grid: &crate::dose::DoseGrid) -> (Vec<f32>, u32, u32) {
    let [nx, ny, nz] = grid.volume.shape;
    let width = nx.max(ny).max(1);
    let height = (ny + nz + nz).max(1);
    let mut image = vec![0.0f32; width * height];
    for (index, value) in grid.integrals[0].iter().enumerate() {
        let x = index % nx.max(1);
        let y = index / nx.max(1);
        if x < width && y < height {
            image[x + width * y] = *value;
        }
    }
    for (index, value) in grid.integrals[1].iter().enumerate() {
        let x = index % nx.max(1);
        let z = index / nx.max(1);
        let row = ny + z;
        if x < width && row < height {
            image[x + width * row] = *value;
        }
    }
    for (index, value) in grid.integrals[2].iter().enumerate() {
        let y = index % ny.max(1);
        let z = index / ny.max(1);
        let row = ny + nz + z;
        if y < width && row < height {
            image[y + width * row] = *value;
        }
    }
    (image, width as u32, height as u32)
}

/// Two zero voxels on every side, so linear and cubic taps that fall outside
/// the box read 0. The march box stays the unpadded shape.
/// Half-float rows of the lattice with a 2-voxel zero border, padded to the copy stride.
pub(crate) fn f16_lattice(values: &[f32], shape: [usize; 3]) -> Vec<u8> {
    let nx = shape[0].max(1);
    let ny = shape[1].max(1);
    let nz = shape[2].max(1);
    let height = ny + 4;
    let depth = nz + 4;
    let stride = f16_stride(nx);
    // A zero dim in an unclamped upstream shape must not size this
    // allocation from the other two dims.
    if shape.contains(&0) {
        return Vec::new();
    }
    let mut padded = vec![0u8; stride * height * depth];
    {
        for z in 0..nz {
            for y in 0..ny {
                let src = nx * (y + ny * z);
                if src >= values.len() {
                    continue;
                }
                let count = nx.min(values.len() - src);
                let row_at = ((z + 2) * height + (y + 2)) * stride + 4;
                write_f16_row(
                    &values[src..src + count],
                    &mut padded[row_at..row_at + count * 2],
                );
            }
        }
    }
    padded
}

fn f16_stride(nx: usize) -> usize {
    ((nx.max(1) + 4) * 2).next_multiple_of(256)
}

/// `padded` is [`f16_lattice`] of a cube with this `shape`.
fn upload_dose_f16(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    padded: &[u8],
    shape: [usize; 3],
) -> Result<wgpu::Texture, GpuError> {
    if padded.is_empty() {
        // A zero-dim source yields an empty lattice — the write below would
        // fail wgpu size validation.
        return Err(GpuError::Message("empty dose lattice".into()));
    }
    let nx = shape[0].max(1);
    let ny = shape[1].max(1);
    let nz = shape[2].max(1);
    let width = nx + 4;
    let height = ny + 4;
    let depth = nz + 4;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dose-volume"),
        size: wgpu::Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: depth as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let stride = f16_stride(nx) as u32;
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        padded,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride),
            rows_per_image: Some(height as u32),
        },
        wgpu::Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: depth as u32,
        },
    );
    Ok(texture)
}

#[inline(always)]
fn write_f16_row(src: &[f32], dst: &mut [u8]) {
    let (slots, _) = dst.as_chunks_mut::<2>();
    for (slot, value) in slots.iter_mut().zip(src) {
        *slot = f32_to_f16(*value).to_le_bytes();
    }
}

#[inline(always)]
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut mantissa = bits & 0x007f_ffff;
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if (bits & 0x7fff_ffff) == 0 {
        return sign;
    }
    if ((bits >> 23) & 0xff) == 255 {
        return sign | 0x7c00 | if mantissa == 0 { 0 } else { 0x200 };
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        // Half subnormals still carry dose magnitudes below 2^-14 — flushing
        // them to zero erases a correctly windowed small signal.
        let full = (bits & 0x7f_ffff) | 0x80_0000;
        let shift = (14 - exp) as u32;
        let mut half = full >> shift;
        if (full >> (shift - 1)) & 1 == 1
            && (half & 1 == 1 || (full & ((1 << (shift - 1)) - 1)) != 0)
        {
            half += 1;
        }
        return sign | half as u16;
    }
    let dropped = mantissa & 0x1fff;
    mantissa >>= 13;
    if dropped > 0x1000 || (dropped == 0x1000 && mantissa & 1 == 1) {
        mantissa += 1;
        if mantissa == 0x400 {
            mantissa = 0;
            exp += 1;
            if exp >= 31 {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((exp as u16) << 10) | (mantissa as u16)
}

fn upload_r32_2d(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    values: &[f32],
    width: u32,
    height: u32,
) -> Result<wgpu::Texture, GpuError> {
    let limit = device.limits().max_texture_dimension_2d.max(1);
    if width > limit || height > limit {
        return Err(GpuError::Message(format!(
            "integral image {width}x{height} exceeds the 2D texture limit {limit}"
        )));
    }
    let width = width.max(1);
    let height = height.max(1);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dose-integral"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let stride = (width * 4).next_multiple_of(256);
    let mut padded = vec![0u8; (stride * height) as usize];
    for y in 0..height {
        let row = (y * stride) as usize;
        for x in 0..width {
            let value = values.get((x + width * y) as usize).copied().unwrap_or(0.0);
            let at = row + x as usize * 4;
            padded[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &padded,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    Ok(texture)
}

fn upload_r32_3d(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    values: &[f32],
    shape: [usize; 3],
) -> Result<wgpu::Texture, GpuError> {
    let width = shape[0].max(1) as u32;
    let height = shape[1].max(1) as u32;
    let depth = shape[2].max(1) as u32;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dose-volume"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: depth,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let stride = (width * 4).next_multiple_of(256);
    let mut padded = vec![0u8; (stride * height * depth) as usize];
    for z in 0..depth {
        for y in 0..height {
            let row = ((z * height + y) * stride) as usize;
            for x in 0..width {
                let index =
                    x as usize + width as usize * (y as usize + height as usize * z as usize);
                let value = values.get(index).copied().unwrap_or(0.0);
                let at = row + x as usize * 4;
                padded[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &padded,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: depth,
        },
    );
    Ok(texture)
}

/// Average voxels by one integer factor on every axis so the grid fits a 3D texture.
fn pool_volume(volume: &scan_kit_core::Volume, limit: u32) -> scan_kit_core::Volume {
    let factor = volume
        .shape
        .iter()
        .copied()
        .max()
        .unwrap_or(1)
        .div_ceil(limit.max(1) as usize)
        .max(1);
    let shape = [
        volume.shape[0].div_ceil(factor),
        volume.shape[1].div_ceil(factor),
        volume.shape[2].div_ceil(factor),
    ];
    let mut values = vec![0.0f32; shape[0] * shape[1] * shape[2]];
    for z in 0..shape[2] {
        for y in 0..shape[1] {
            for x in 0..shape[0] {
                let mut sum = 0.0f32;
                let mut count = 0.0f32;
                for dz in 0..factor {
                    for dy in 0..factor {
                        for dx in 0..factor {
                            let xx = x * factor + dx;
                            let yy = y * factor + dy;
                            let zz = z * factor + dz;
                            if xx < volume.shape[0] && yy < volume.shape[1] && zz < volume.shape[2]
                            {
                                sum += volume.get(xx, yy, zz);
                                count += 1.0;
                            }
                        }
                    }
                }
                values[x + shape[0] * (y + shape[1] * z)] =
                    if count > 0.0 { sum / count } else { 0.0 };
            }
        }
    }
    scan_kit_core::Volume {
        origin: volume.origin,
        shape,
        spacing: volume.spacing.map(|mm| mm * factor as f32),
        values,
    }
}

fn upload_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pixels: &[u8],
    cols: u32,
    rows: u32,
) -> Result<wgpu::Texture, GpuError> {
    let limit = device.limits().max_texture_dimension_2d.max(1);
    if cols > limit || rows > limit {
        return Err(GpuError::Message(format!(
            "heatmap {cols}x{rows} exceeds the 2D texture limit {limit}"
        )));
    }
    let cols = cols.max(1);
    let rows = rows.max(1);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("rgba"),
        size: wgpu::Extent3d {
            width: cols,
            height: rows,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_rgba(queue, &texture, pixels, cols, rows);
    Ok(texture)
}

fn upload_r8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pixels: &[u8],
    cols: u32,
    rows: u32,
) -> Result<wgpu::Texture, GpuError> {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let stride = cols.next_multiple_of(256);
    let mut padded = vec![0u8; (stride * rows) as usize];
    for row in 0..rows {
        let src = (row * cols) as usize;
        let dst = (row * stride) as usize;
        let end = src + cols as usize;
        if end <= pixels.len() {
            padded[dst..dst + cols as usize].copy_from_slice(&pixels[src..end]);
        }
    }
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("r8"),
        size: wgpu::Extent3d {
            width: cols,
            height: rows,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &padded,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(stride),
            rows_per_image: Some(rows),
        },
        wgpu::Extent3d {
            width: cols,
            height: rows,
            depth_or_array_layers: 1,
        },
    );
    Ok(texture)
}

#[cfg(not(target_arch = "wasm32"))]
fn target_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn color_attachment(
    view: &wgpu::TextureView,
    color: [f32; 4],
) -> wgpu::RenderPassColorAttachment<'_> {
    wgpu::RenderPassColorAttachment {
        view,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color {
                r: f64::from(color[0]),
                g: f64::from(color[1]),
                b: f64::from(color[2]),
                a: f64::from(color[3]),
            }),
            store: wgpu::StoreOp::Store,
        },
        depth_slice: None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_buffer(
    device: &wgpu::Device,
    readback: &wgpu::Buffer,
    width: u32,
    height: u32,
    padded: u32,
    submission: &wgpu::SubmissionIndex,
) -> Result<Vec<u8>, GpuError> {
    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    // A wedged driver must not hang the frame read forever — poll in slices
    // and fail past the same bound collect_read uses.
    let started = std::time::Instant::now();
    loop {
        match device.poll(wgpu::PollType::Wait {
            // This frame's submission, not the newest on the shared queue —
            // a concurrent render must not stretch this readback's wait.
            submission_index: Some(submission.clone()),
            timeout: Some(std::time::Duration::from_millis(50)),
        }) {
            Ok(_) | Err(wgpu::PollError::Timeout) => {}
            Err(err) => {
                // readback may be a persistent stage buffer — unmap aborts the
                // pending map so a later frame can reuse it.
                readback.unmap();
                return Err(GpuError::Message(err.to_string()));
            }
        }
        match receiver.try_recv() {
            Ok(Ok(())) => break,
            Ok(Err(err)) => {
                readback.unmap();
                return Err(GpuError::Message(err.to_string()));
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(err) => {
                readback.unmap();
                return Err(GpuError::Message(err.to_string()));
            }
        }
        if started.elapsed() > std::time::Duration::from_secs(30) {
            readback.unmap();
            return Err(GpuError::Message("GPU readback timed out".into()));
        }
    }
    // readback is a persistent stage buffer — an error without unmap leaves
    // it pending-mapped and every later frame fails map_async forever.
    let mapped = match slice.get_mapped_range() {
        Ok(mapped) => mapped,
        Err(err) => {
            readback.unmap();
            return Err(GpuError::Message(err.to_string()));
        }
    };
    let mut frame = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height {
        let start = (row * padded) as usize;
        frame.extend_from_slice(&mapped[start..start + (width * 4) as usize]);
    }
    drop(mapped);
    readback.unmap();
    Ok(frame)
}

#[cfg(not(target_arch = "wasm32"))]
fn rgba_bytes(color: [f32; 4]) -> [u8; 4] {
    color.map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8)
}

#[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
fn axes_close(before: Camera, after: Camera) -> bool {
    axis_close(before.xmin, before.xmax, after.xmin, after.xmax)
        && axis_close(before.ymin, before.ymax, after.ymin, after.ymax)
}

#[cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]
fn axis_close(a0: f32, a1: f32, b0: f32, b1: f32) -> bool {
    let a_span = (a1 - a0).abs().max(1.0e-6);
    let b_span = (b1 - b0).abs().max(1.0e-6);
    let ratio = (a_span / b_span).max(b_span / a_span);
    let mid_delta = ((a0 + a1) - (b0 + b1)).abs() * 0.5;
    ratio <= 3.0 && mid_delta <= a_span.max(b_span)
}

/// Vispy key name, or the DOM name, to the next azimuth, elevation, fov, and saved perspective fov.
fn orbit_digit(key: &str) -> Option<char> {
    match key {
        "1" | "Digit1" | "Numpad1" | "End" => Some('1'),
        "2" | "Digit2" | "Numpad2" | "ArrowDown" | "Down" => Some('2'),
        "3" | "Digit3" | "Numpad3" | "PageDown" => Some('3'),
        "4" | "Digit4" | "Numpad4" | "ArrowLeft" | "Left" => Some('4'),
        "5" | "Digit5" | "Numpad5" | "Clear" => Some('5'),
        "6" | "Digit6" | "Numpad6" | "ArrowRight" | "Right" => Some('6'),
        "7" | "Digit7" | "Numpad7" | "Home" => Some('7'),
        "8" | "Digit8" | "Numpad8" | "ArrowUp" | "Up" => Some('8'),
        "9" | "Digit9" | "Numpad9" | "PageUp" => Some('9'),
        _ => None,
    }
}

/// Blender-style orientation keys shared by every turntable. Zoom is pose
/// state and rides through unchanged; perspective remains volume-specific.
fn turntable_step(mut pose: TurntablePose, key: &str, ctrl: bool) -> Option<TurntablePose> {
    let digit = orbit_digit(key)?;
    if digit == '5' {
        return None;
    }
    if digit == '9' {
        if pose.elevation.abs() >= 80.0_f32.to_radians() {
            pose.elevation = -pose.elevation;
        } else {
            pose.azimuth = (pose.azimuth + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU);
        }
        return Some(pose);
    }
    if matches!(digit, '2' | '4' | '6' | '8') && !ctrl {
        let (daz, del) = match digit {
            '4' => (ORBIT_STEP, 0.0),
            '6' => (-ORBIT_STEP, 0.0),
            '8' => (0.0, ORBIT_STEP),
            _ => (0.0, -ORBIT_STEP),
        };
        pose.azimuth += daz;
        pose.elevation =
            (pose.elevation + del).clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
        return Some(pose);
    }
    let (azimuth, elevation) = match (digit, ctrl) {
        ('1', false) => (180.0_f32.to_radians(), 0.0),
        ('1', true) => (0.0, 0.0),
        ('3', false) => (90.0_f32.to_radians(), 0.0),
        ('3', true) => ((-90.0_f32).to_radians(), 0.0),
        ('7', false) => (0.0, std::f32::consts::FRAC_PI_2),
        ('7', true) => (0.0, -std::f32::consts::FRAC_PI_2),
        _ => return None,
    };
    pose.azimuth = azimuth;
    pose.elevation = elevation;
    Some(pose)
}

fn blender_step(
    azimuth: f32,
    elevation: f32,
    fov: f32,
    persp: f32,
    key: &str,
    ctrl: bool,
) -> Option<(f32, f32, f32, f32)> {
    if orbit_digit(key)? == '5' {
        return Some(if fov <= 1.0e-4 {
            (azimuth, elevation, persp.max(1.0e-3), persp)
        } else {
            (azimuth, elevation, 0.0, fov)
        });
    }
    let pose = turntable_step(
        TurntablePose {
            azimuth,
            elevation,
            zoom: 1.0,
        },
        key,
        ctrl,
    )?;
    Some((pose.azimuth, pose.elevation, fov, persp))
}

fn turntable_axes(azimuth: f32, elevation: f32) -> ([f32; 3], [f32; 3]) {
    let (sa, ca) = azimuth.sin_cos();
    let (se, ce) = elevation.sin_cos();
    let look = unit([-ce * sa, ce * ca, -se]);
    let right = unit([ca, sa, 0.0]);
    let up = [
        right[1] * look[2] - right[2] * look[1],
        right[2] * look[0] - right[0] * look[2],
        right[0] * look[1] - right[1] * look[0],
    ];
    (right, unit(up))
}

/// Slice index on a new lattice, in the same millimetres as the old one.
fn carried_cursor(
    previous: [usize; 3],
    from_origin: [f32; 3],
    from_spacing: [f32; 3],
    from_shape: [usize; 3],
    to_origin: [f32; 3],
    to_spacing: [f32; 3],
    to_shape: [usize; 3],
) -> [usize; 3] {
    let mut cursor = [0; 3];
    for axis in 0..3 {
        let next = to_shape[axis];
        if next == 0 {
            continue;
        }
        let last = next - 1;
        if from_shape[axis] == 0 || from_spacing[axis] <= 0.0 || to_spacing[axis] <= 0.0 {
            cursor[axis] = previous[axis].min(last);
            continue;
        }
        let mm = from_origin[axis] + (previous[axis] as f32 + 0.5) * from_spacing[axis];
        let index = ((mm - to_origin[axis]) / to_spacing[axis] - 0.5).round();
        // NaN payload origins reach here — clamp panics on NaN, so fall back
        // to the previous cursor like the non-positive spacing arm does.
        cursor[axis] = if index.is_finite() {
            index.clamp(0.0, last as f32) as usize
        } else {
            previous[axis].min(last)
        };
    }
    cursor
}

fn unit(value: [f32; 3]) -> [f32; 3] {
    let length = (value[0] * value[0] + value[1] * value[1] + value[2] * value[2])
        .sqrt()
        .max(1.0e-8);
    [value[0] / length, value[1] / length, value[2] / length]
}

#[cfg(test)]
mod cursor_tests {
    use super::carried_cursor;

    #[test]
    fn a_nan_target_origin_keeps_the_previous_cursor() {
        // `NaN as usize` is 0 — the carried cursor would snap to the first
        // slice instead of staying where the user left it.
        let cursor = carried_cursor(
            [5, 7, 9],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [10, 10, 10],
            [f32::NAN, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [10, 10, 10],
        );
        assert_eq!(cursor, [5, 7, 9]);
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn fold_cube_uses_the_summed_axis_spacing() {
        // dx=dy=1, dz=2.5: a Σx line carries dx·dy, a Σy line dy·dz.
        let volume = scan_kit_core::Volume {
            origin: [0.0; 3],
            shape: [4, 2, 3],
            spacing: [1.0, 1.0, 2.5],
            values: vec![1.0; 24],
        };
        let (mut lo, mut hi, mut any) = (0.0f32, 0.0f32, false);
        fold_cube(&volume, 0, &mut lo, &mut hi, &mut any);
        assert!(any && (hi - 4.0).abs() < 0.5, "Σx·dx·dy: {hi}");
        let (mut lo2, mut hi2, mut any2) = (0.0f32, 0.0f32, false);
        fold_cube(&volume, 1, &mut lo2, &mut hi2, &mut any2);
        assert!(any2 && (hi2 - 5.0).abs() < 0.5, "Σy·dy·dz: {hi2}");
    }

    #[test]
    fn garbage_row_weights_cannot_break_the_grid() {
        // Negative and NaN weights used to place cells billions of pixels
        // off-canvas or NaN the whole stack.
        for rects in [
            split_rows(4, 1000, 800, &[-1.0, 1.0], &[0.5; 4]),
            split_rows(4, 1000, 800, &[f32::NAN, 1.0], &[0.5; 4]),
            panel_rects(4, 1000, 800, 2, &[1.0, 1.0], &[-1.0, 1.0], &[], 0),
        ] {
            assert_eq!(rects.len(), 4);
            for rect in &rects {
                assert!(rect.x.is_finite() && rect.y.is_finite());
                assert!(rect.w >= 0.0 && rect.h >= 0.0);
            }
        }
    }

    #[test]
    fn a_zero_weight_column_holds_no_plot() {
        // The dead column's forced 8 px plot used to paint inside the live
        // neighbor's axis gutter.
        let rects = panel_rects(4, 1000, 800, 2, &[0.0, 1.0], &[1.0, 1.0], &[], 0);
        assert_eq!(rects.len(), 4);
        assert_eq!(rects[0].w, 0.0);
        assert_eq!(rects[2].w, 0.0);
        assert!(rects[1].w > 0.0);
    }

    use super::*;

    #[test]
    fn blender_keys_match_the_turntable() {
        let azimuth = 30.0_f32.to_radians();
        let elevation = 25.0_f32.to_radians();
        let fov = scan_kit_core::FOV_Y;
        let (front, flat, same, _) =
            blender_step(azimuth, elevation, fov, fov, "1", false).unwrap();
        assert!((front - 180.0_f32.to_radians()).abs() < 1.0e-5);
        assert!(flat.abs() < 1.0e-5);
        assert!((same - fov).abs() < 1.0e-5);
        let (back, _, _, _) = blender_step(azimuth, elevation, fov, fov, "Digit1", true).unwrap();
        assert!(back.abs() < 1.0e-5);
        let (_, top, _, _) = blender_step(azimuth, elevation, fov, fov, "Home", false).unwrap();
        assert!((top - std::f32::consts::FRAC_PI_2).abs() < 1.0e-5);
        let (turned, _, _, _) = blender_step(0.0, 0.0, fov, fov, "ArrowLeft", false).unwrap();
        assert!((turned - ORBIT_STEP).abs() < 1.0e-5);
        let (_, _, ortho, saved) = blender_step(azimuth, elevation, fov, fov, "5", false).unwrap();
        assert!(ortho.abs() < 1.0e-6);
        assert!((saved - fov).abs() < 1.0e-5);
        let (_, _, restored, _) =
            blender_step(azimuth, elevation, 0.0, saved, "Numpad5", false).unwrap();
        assert!((restored - fov).abs() < 1.0e-5);
        assert!(blender_step(azimuth, elevation, fov, fov, "KeyA", false).is_none());
    }

    #[test]
    fn a_coarser_slice_lands_on_the_same_depth() {
        let cursor = carried_cursor(
            [4, 2, 10],
            [0.0, 0.0, -40.0],
            [2.0, 2.0, 2.0],
            [8, 4, 20],
            [0.0, 0.0, -40.0],
            [1.0, 1.0, 1.0],
            [16, 8, 40],
        );
        assert_eq!(cursor, [9, 5, 21]);
        assert_eq!(
            carried_cursor(
                [3, 1, 4],
                [0.0, 0.0, -8.0],
                [1.0, 1.0, 1.0],
                [8, 4, 16],
                [0.0, 0.0, -8.0],
                [1.0, 1.0, 1.0],
                [8, 4, 16],
            ),
            [3, 1, 4]
        );
        assert_eq!(
            carried_cursor(
                [100, 0, 0],
                [0.0; 3],
                [1.0, 1.0, 1.0],
                [120, 4, 4],
                [0.0; 3],
                [1.0, 1.0, 1.0],
                [8, 4, 4],
            )[0],
            7
        );
    }

    fn line_scene() -> PlotScene {
        PlotScene {
            title: "line".into(),
            panels: vec![Panel {
                title: String::new(),
                y_label: String::new(),
                x_label: String::new(),
                xmin: 0.0,
                xmax: 10.0,
                ymin: 0.0,
                ymax: 10.0,
                series: vec![Series::Polyline {
                    xs: vec![0.0, 10.0],
                    ys: vec![5.0, 5.0],
                    color: [1.0, 0.0, 0.0, 1.0],
                    thickness: 4.0,
                }],
                x_labels: Vec::new(),
                equal: false,
                orbit: false,
                zmin: 0.0,
                zmax: 1.0,
                z_label: String::new(),
            }],
            controls: Vec::new(),
            table: None,
            columns: 0,
            column_weights: Vec::new(),
            row_weights: Vec::new(),
            side: 0,
            row_splits: Vec::new(),
            volume: scan_kit_core::VolumeMark::default(),
        }
    }

    #[test]
    fn the_top_row_can_take_half_the_height() {
        let mut scene = line_scene();
        let panel = scene.panels[0].clone();
        scene.panels.push(panel.clone());
        scene.panels.push(panel);
        scene.columns = 1;
        scene.row_weights = vec![2.0, 1.0, 1.0];
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(400, 420);
        let top = layout[0].cell.h;
        let middle = layout[1].cell.h;
        let bottom = layout[2].cell.h;
        assert!(
            (top - (middle + bottom)).abs() < 1.0,
            "{top} {middle} {bottom}"
        );
        assert!((middle - bottom).abs() < 1.0, "{middle} {bottom}");
    }

    #[test]
    fn each_row_keeps_its_own_horizontal_split() {
        let mut scene = line_scene();
        let panel = scene.panels[0].clone();
        while scene.panels.len() < 6 {
            scene.panels.push(panel.clone());
        }
        scene.columns = 2;
        scene.row_weights = vec![1.4, 1.4, 1.0];
        scene.row_splits = vec![3.0, 1.0, 1.0, 1.0, 1.0, 3.0];
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(600, 480);
        let top_gap = layout[0].cell.x + layout[0].cell.w;
        let bottom_gap = layout[4].cell.x + layout[4].cell.w;
        assert!(
            top_gap > bottom_gap + 40.0,
            "top {top_gap} bottom {bottom_gap}"
        );
        assert!(layout[0].cell.h > layout[4].cell.h);
    }

    #[test]
    fn window_range_spans_a_duplicated_vertex() {
        let line = |a: f32, b: f32| LineRec {
            a: [a, 0.0, 0.0],
            b: [b, 0.0, 0.0],
            color: [0.0; 4],
            thickness: 1.0,
            id: 0,
            pattern: LINE_SOLID,
            phase: 0.0,
        };
        // xs = [0, 1, 1, 2]: the duplicate segment's `a` NaNs out — but the
        // valid 1→2 segment must survive the window binary search.
        let series = [line(0.0, 1.0), line(f32::NAN, 1.0), line(1.0, 2.0)];
        assert_eq!(window_range(&series, 0.0, 2.0), (0, 3));
    }

    #[test]
    fn header_panels_clamp_non_finite_extents() {
        // serde_json writes NaN/inf as null, which the payload decoder
        // refuses — one degenerate panel would sink the whole frame.
        let scene = line_scene();
        let mut panel = scene.panels[0].clone();
        panel.xmin = f32::NAN;
        panel.xmax = f32::INFINITY;
        let headers = header_panels(&[panel]);
        assert_eq!(headers[0].xmin, 0.0);
        assert_eq!(headers[0].xmax, 0.0);
    }

    #[test]
    fn a_drag_pans_the_panel_it_started_in() {
        // Pointer capture keeps motion events flowing after the pointer
        // leaves the start panel — re-hit-testing per event used to hijack
        // the neighbor across the gutter.
        let mut scene = line_scene();
        let panel = scene.panels[0].clone();
        scene.panels.push(panel);
        scene.columns = 2;
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(600, 480);
        let left = layout[0].plot;
        let right = layout[1].plot;
        let home_left = plot.cameras[layout[0].panel];
        let home_right = plot.cameras[layout[1].panel];
        plot.apply(
            600,
            480,
            &PlotInput {
                x: left.x + left.w * 0.5,
                y: left.y + left.h * 0.5,
                dx: 10.0,
                drag: true,
                ..PlotInput::default()
            },
        );
        plot.apply(
            600,
            480,
            &PlotInput {
                x: right.x + right.w * 0.5,
                y: right.y + right.h * 0.5,
                dx: 10.0,
                drag: true,
                ..PlotInput::default()
            },
        );
        assert_ne!(plot.cameras[layout[0].panel], home_left);
        assert_eq!(plot.cameras[layout[1].panel], home_right);
        // Releasing drops the capture — a new drag in the right panel pans it.
        plot.apply(600, 480, &PlotInput::default());
        plot.apply(
            600,
            480,
            &PlotInput {
                x: right.x + right.w * 0.5,
                y: right.y + right.h * 0.5,
                dx: 10.0,
                drag: true,
                ..PlotInput::default()
            },
        );
        assert_ne!(plot.cameras[layout[1].panel], home_right);
    }

    #[test]
    fn dragging_a_gap_resizes_that_split_only() {
        let mut scene = line_scene();
        let panel = scene.panels[0].clone();
        while scene.panels.len() < 6 {
            scene.panels.push(panel.clone());
        }
        scene.columns = 2;
        scene.row_weights = vec![1.0, 1.0, 1.0];
        scene.row_splits = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(600, 480);
        let vertical = layout[0].cell.y + layout[0].cell.h + 6.0;
        let before_bottom = plot.row_weights[2];
        plot.apply(
            600,
            480,
            &PlotInput {
                x: 200.0,
                y: vertical,
                dy: 30.0,
                drag: true,
                ..PlotInput::default()
            },
        );
        assert!(plot.row_weights[0] > 1.0);
        assert!((plot.row_weights[2] - before_bottom).abs() < 1.0e-4);
        plot.apply(600, 480, &PlotInput::default());
        let layout = plot.layout(600, 480);
        let gap_x = layout[2].cell.x + layout[2].cell.w + 4.0;
        let gap_y = layout[2].cell.y + layout[2].cell.h * 0.5;
        let other = plot.row_splits[0];
        plot.apply(
            600,
            480,
            &PlotInput {
                x: gap_x,
                y: gap_y,
                dx: 40.0,
                drag: true,
                ..PlotInput::default()
            },
        );
        assert!(plot.row_splits[2] > plot.row_splits[3]);
        assert!((plot.row_splits[0] - other).abs() < 1.0e-4);
    }

    #[test]
    fn a_solo_cell_fills_its_canvas_and_ignores_the_grid_gap() {
        let mut scene = line_scene();
        let panel = scene.panels[0].clone();
        while scene.panels.len() < 6 {
            scene.panels.push(panel.clone());
        }
        scene.columns = 2;
        scene.row_weights = vec![1.35, 1.35, 1.0];
        scene.row_splits = vec![1.0; 6];
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        assert!(plot.dose_cursor().is_empty());
        plot.set_dose_cursor([1, 2, 3]);
        assert!(plot.dose_cursor().is_empty());
        plot.set_solo(Some(4));
        let layout = plot.layout(600, 480);
        assert_eq!(layout.len(), 1);
        assert_eq!(layout[0].panel, 4);
        assert_eq!(
            layout[0].cell,
            PlotRect {
                x: 0.0,
                y: 0.0,
                w: 600.0,
                h: 480.0
            }
        );
        let splits = plot.row_splits.clone();
        let weights = plot.row_weights.clone();
        let home = plot.cameras[0];
        let line = plot.cameras[4];
        plot.apply(
            600,
            480,
            &PlotInput {
                x: 300.0,
                y: 240.0,
                dx: 40.0,
                dy: 12.0,
                drag: true,
                ..PlotInput::default()
            },
        );
        assert_eq!(plot.row_splits, splits);
        assert_eq!(plot.row_weights, weights);
        assert_eq!(plot.cameras[0], home);
        assert_ne!(plot.cameras[4], line);
    }

    #[test]
    fn an_out_of_range_solo_index_keeps_every_panel() {
        // A garbage solo index must not filter every panel away — the canvas
        // would stay blank forever with no way back.
        let mut plot = Plot::new(&line_scene(), [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        plot.set_solo(Some(usize::MAX));
        assert!(!plot.layout(600, 480).is_empty());
    }

    #[test]
    fn a_non_object_paint_spec_changes_nothing() {
        // Malformed or non-object JSON must be rejected outright — parsing it
        // as Null and applying defaults silently resets the scale.
        let scene = dose_scene(4, vec![1.0; 64], 1, 0);
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        assert!(plot.paint("not json").is_empty());
        assert!(plot.paint("[1,2]").is_empty());
        assert!(!plot.paint("{}").is_empty());
    }

    #[test]
    fn a_solo_cell_paints_its_picture() {
        let scene = dose_scene(4, vec![1.0; 64], 1, 0);
        let (width, height) = (240u32, 180u32);
        for panel in [0usize, 1] {
            let mut plot = Plot::new(&scene, [0.05, 0.05, 0.05, 1.0], [0.92, 0.92, 0.92, 1.0]);
            plot.set_solo(Some(panel));
            let layout = plot.layout(width, height);
            assert_eq!(layout.len(), 1, "panel {panel}");
            assert_eq!(layout[0].panel, panel);
            let frame = plot.paint_cpu(width, height, &layout);
            let ink = frame
                .chunks(4)
                .filter(|px| px[0] > 40 || px[1] > 40 || px[2] > 40)
                .count();
            assert!(ink > 20, "panel {panel} painted {ink} pixels");
        }
    }

    #[test]
    fn paging_a_slice_does_not_upload_the_volume_again() {
        let mut scene = line_scene();
        let panel = scene.panels[0].clone();
        scene.panels.clear();
        for title in [
            "Axial",
            "3D",
            "Coronal",
            "Sagittal",
            "Depth dose",
            "Lateral profile",
        ] {
            let mut next = panel.clone();
            next.title = title.into();
            scene.panels.push(next);
        }
        scene.columns = 2;
        scene.row_weights = vec![1.0, 1.0, 1.0];
        scene.row_splits = vec![1.0; 6];
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            shape: [2, 2, 2],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let stamp = plot.atlas_stamp();
        let before = plot.cursor[2];
        let layout = plot.layout(600, 480);
        let cell = layout[0].cell;
        plot.apply(
            600,
            480,
            &PlotInput {
                x: cell.x + cell.w * 0.5,
                y: cell.y + cell.h * 0.5,
                wheel: 1.0,
                ..PlotInput::default()
            },
        );
        assert_eq!(plot.atlas_stamp(), stamp);
        assert!(plot.cursor[2] > before);
    }

    #[test]
    fn switching_a_line_plot_does_not_rebuild_the_volume() {
        let mut scene = line_scene();
        let panel = scene.panels[0].clone();
        scene.panels.clear();
        for title in [
            "Axial",
            "3D",
            "Coronal",
            "Sagittal",
            "Depth dose",
            "Lateral profile",
        ] {
            let mut next = panel.clone();
            next.title = title.into();
            next.y_label = "Gy".into();
            scene.panels.push(next);
        }
        scene.columns = 2;
        scene.row_weights = vec![1.0, 1.0, 1.0];
        scene.row_splits = vec![1.0; 6];
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            shape: [2, 2, 2],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let stamp = plot.atlas_stamp();
        let ptr = plot.dose.as_ref().unwrap().volume.values.as_ptr();
        assert!(plot.set_line(4, "Lateral Profile"));
        assert_eq!(plot.panels[4].title, "Lateral Profile");
        assert_eq!(
            plot.panels[4].x_label,
            "Across the beam from the crosshair (mm)"
        );
        assert!(
            plot.cameras[4].xmin.abs() < 1.0e-3,
            "{}",
            plot.cameras[4].xmin
        );
        assert_eq!(plot.atlas_stamp(), stamp);
        assert_eq!(plot.dose.as_ref().unwrap().volume.values.as_ptr(), ptr);
        let held = plot.cameras[4].ymax;
        plot.cameras[4].ymax = held + 10.0;
        assert!(plot.set_line(4, "Lateral profile"));
        assert!((plot.cameras[4].ymax - (held + 10.0)).abs() < 1.0e-4);
        assert!(plot.set_line(4, "Depth Dose"));
        assert!(plot.cameras[4].xmin > 0.2, "{}", plot.cameras[4].xmin);
        assert!(!plot.set_line(4, "DVH"));
        assert_eq!(plot.panels[4].title, "Depth Dose");
    }

    #[test]
    fn a_color_change_does_not_rebuild_the_volume() {
        let mut scene = line_scene();
        scene.panels[0].title = "Axial".into();
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0; 8],
            shape: [2, 2, 2],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ramp: 1,
            lo: 0.0,
            hi: 4.0,
            base_lo: 0.0,
            base_hi: 4.0,
            gain: 1.0,
            unit: "Gy·mm".into(),
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let stamp = plot.atlas_stamp();
        let ptr = plot.dose.as_ref().unwrap().volume.values.as_ptr();
        let before = ramp_corner(&plot);
        let window = plot.paint(r#"{"auto":"Off","level":"1.5","ray":"Maximum"}"#);
        let grid = plot.dose.as_ref().unwrap();
        assert_eq!(grid.volume.values.as_ptr(), ptr);
        assert_eq!(plot.atlas_stamp(), stamp);
        assert!((grid.hi - 1.5).abs() < 1e-4);
        assert!((grid.gain - 1.0).abs() < 1e-4);
        assert_eq!(grid.mode, 1);
        assert_eq!(grid.unit, "Gy");
        assert!(window.contains("Window"));
        assert!(window.contains("\"max\":\"8\""));
        assert_eq!(
            ramp_corner(&plot),
            before,
            "gain and window leave the ramp row"
        );
        plot.paint(r#"{"scale":"Viridis","auto":"On"}"#);
        assert_ne!(ramp_corner(&plot), before);
        assert_eq!(
            plot.dose.as_ref().unwrap().ramp,
            scan_kit_core::index("viridis")
        );
        assert_eq!(plot.atlas_stamp(), stamp);
        assert_eq!(plot.dose.as_ref().unwrap().volume.values.as_ptr(), ptr);
    }

    fn ramp_corner(plot: &Plot) -> [u8; 3] {
        let index = plot.dose_atlas.expect("dose atlas");
        let pixels = &plot.marks.heatmaps[index];
        let (cols, rows) = plot.marks.heatmap_size[index];
        let dst = (((rows - 1) * cols + 255) * 4) as usize;
        [pixels[dst], pixels[dst + 1], pixels[dst + 2]]
    }

    #[test]
    fn scrolling_down_on_the_volume_zooms_out() {
        let mut scene = line_scene();
        scene.panels[0].title = "3D".into();
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0],
            shape: [1, 1, 1],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(600, 480);
        let picture = layout[0].plot;
        plot.apply(
            600,
            480,
            &PlotInput {
                x: picture.x + picture.w * 0.5,
                y: picture.y + picture.h * 0.5,
                wheel: 120.0,
                ..PlotInput::default()
            },
        );
        assert!(plot.volume_orbit.zoom > 1.0);
    }

    #[test]
    fn the_field_box_shows_on_every_dose_view() {
        let mut scene = line_scene();
        let mut panel = scene.panels[0].clone();
        panel.series = vec![Series::Heatmap {
            values: vec![1.0; 64],
            cols: 8,
            rows: 8,
            ramp: 0,
            color: [1.0; 4],
            lo: 0.0,
            hi: 1.0,
        }];
        panel.xmin = 0.0;
        panel.xmax = 8.0;
        panel.ymin = 0.0;
        panel.ymax = 8.0;
        panel.equal = false;
        scene.panels = ["Axial", "Coronal", "Sagittal", "3D"]
            .into_iter()
            .map(|title| {
                let mut cell = panel.clone();
                cell.title = title.into();
                cell
            })
            .collect();
        scene.columns = 2;
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0; 512],
            shape: [8, 8, 8],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            field: [1.0, 3.0, 0.0, 2.0, 4.0, 6.0],
            ..scan_kit_core::VolumeMark::default()
        };
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let expect = [
            (0usize, 1.0, 3.0, 0.0, 2.0),
            (1, 1.0, 3.0, 4.0, 6.0),
            (2, 0.0, 2.0, 4.0, 6.0),
        ];
        for (panel, x0, x1, y0, y1) in expect {
            let mut lines = Vec::new();
            for cloud in plot.live.iter().filter(|cloud| cloud.panel == panel) {
                for line in &cloud.lines {
                    if line.color[0] > 0.9 && line.color[1] > 0.6 && line.color[2] < 0.4 {
                        lines.push(line);
                    }
                }
            }
            assert_eq!(lines.len(), 4, "panel {panel}");
            let span = |axis: usize| {
                lines
                    .iter()
                    .flat_map(|line| [line.a[axis], line.b[axis]])
                    .fold((f32::MAX, f32::MIN), |(lo, hi), value| {
                        (lo.min(value), hi.max(value))
                    })
            };
            let (got_x0, got_x1) = span(0);
            let (got_y0, got_y1) = span(1);
            assert!(
                (got_x0 - x0).abs() < 1e-3 && (got_x1 - x1).abs() < 1e-3,
                "{panel}"
            );
            assert!(
                (got_y0 - y0).abs() < 1e-3 && (got_y1 - y1).abs() < 1e-3,
                "{panel}"
            );
        }
        let uniform = plot.dose_uniform(3, 1.0, 0.0);
        assert_eq!(uniform[8][3], 1.0);
        assert_eq!(uniform[8][..3], [1.0, 0.0, 4.0]);
        assert_eq!(uniform[9][..3], [3.0, 2.0, 6.0]);
        let mut plot = plot;
        let ptr = plot.dose.as_ref().unwrap().volume.values.as_ptr();
        plot.paint(r#"{"field":"Off"}"#);
        assert_eq!(plot.dose.as_ref().unwrap().volume.values.as_ptr(), ptr);
        assert_eq!(plot.dose_uniform(3, 1.0, 0.0)[8][3], 0.0);
        for panel in 0..3 {
            let amber = plot
                .live
                .iter()
                .filter(|cloud| cloud.panel == panel)
                .any(|cloud| {
                    cloud.lines.iter().any(|line| {
                        line.color[0] > 0.9 && line.color[1] > 0.6 && line.color[2] < 0.4
                    })
                });
            assert!(!amber, "panel {panel}");
        }
        plot.paint(r#"{"field":"On"}"#);
        assert_eq!(plot.dose.as_ref().unwrap().volume.values.as_ptr(), ptr);
        assert_eq!(plot.dose_uniform(3, 1.0, 0.0)[8][3], 1.0);
        assert_eq!(
            plot.live
                .iter()
                .filter(|cloud| cloud.panel == 0)
                .flat_map(|cloud| &cloud.lines)
                .filter(|line| line.color[0] > 0.9 && line.color[1] > 0.6 && line.color[2] < 0.4)
                .count(),
            4
        );
    }

    fn box_edges(lo: [f32; 3], hi: [f32; 3]) -> [([f32; 3], [f32; 3]); 12] {
        let corner = |bits: i32| {
            [
                if (bits & 1) == 0 { lo[0] } else { hi[0] },
                if (bits & 2) == 0 { lo[1] } else { hi[1] },
                if (bits & 4) == 0 { lo[2] } else { hi[2] },
            ]
        };
        let mut edges = [([0.0; 3], [0.0; 3]); 12];
        let mut at = 0;
        for axis in 0..3 {
            let bit = 1 << axis;
            for i in 0..4 {
                let low = if axis == 0 {
                    (i % 2) * 2 + (i / 2) * 4
                } else if axis == 1 {
                    (i % 2) + (i / 2) * 4
                } else {
                    i
                };
                edges[at] = (corner(low), corner(low + bit));
                at += 1;
            }
        }
        edges
    }

    fn seg_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
        let ab = [b[0] - a[0], b[1] - a[1]];
        let len2 = ab[0] * ab[0] + ab[1] * ab[1];
        if len2 < 1.0e-6 {
            return (p[0] - a[0]).hypot(p[1] - a[1]);
        }
        let t = (((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / len2).clamp(0.0, 1.0);
        let q = [a[0] + ab[0] * t, a[1] + ab[1] * t];
        (p[0] - q[0]).hypot(p[1] - q[1])
    }

    /// `(crisp, fat, sample)`. A station on the edge whose nearest pixel is the
    /// stroke, and whose inward neighbor is the empty picture. Ticks hang outward.
    /// An occluded edge never lights a pixel, so it counts as neither.
    fn wires_near(
        frame: &[u8],
        width: u32,
        plot: &PlotRect,
        edges: &[([f32; 2], [f32; 2])],
        avoid: &[([f32; 2], [f32; 2])],
        toward: [f32; 2],
        background: [u8; 3],
    ) -> (usize, usize, [u8; 3]) {
        let height = frame.len() / 4 / width as usize;
        let mut crisp = 0usize;
        let mut fat = 0usize;
        let mut sample = [0u8; 3];
        let rgb_at = |x: i32, y: i32| -> Option<[u8; 3]> {
            if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
                return None;
            }
            let index = (y as usize * width as usize + x as usize) * 4;
            Some([frame[index], frame[index + 1], frame[index + 2]])
        };
        let contrast = |rgb: [u8; 3]| {
            rgb.iter()
                .zip(background)
                .map(|(got, bg)| (*got as i32 - bg as i32).abs())
                .max()
                .unwrap_or(0)
        };
        let inside = |center: [f32; 2]| {
            center[0] > plot.x + 1.0
                && center[0] < plot.x + plot.w - 1.0
                && center[1] > plot.y + 1.0
                && center[1] < plot.y + plot.h - 1.0
        };
        for &(a, b) in edges {
            let mut lo = None;
            let mut hi = None;
            for i in 0..=16 {
                let t = i as f32 / 16.0;
                let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                if inside(p) {
                    if lo.is_none() {
                        lo = Some(p);
                    }
                    hi = Some(p);
                }
            }
            let (Some(a), Some(b)) = (lo, hi) else {
                continue;
            };
            if (a[0] - b[0]).hypot(a[1] - b[1]) < 8.0 {
                continue;
            }
            let mut saw_line = false;
            let mut saw_fat = false;
            for step in [0.35_f32, 0.5, 0.65] {
                let at = [a[0] + (b[0] - a[0]) * step, a[1] + (b[1] - a[1]) * step];
                let x0 = (at[0].floor() as i32 - 2).max(0);
                let y0 = (at[1].floor() as i32 - 2).max(0);
                let x1 = (at[0].ceil() as i32 + 2).min(width as i32 - 1);
                let y1 = (at[1].ceil() as i32 + 2).min(height as i32 - 1);
                let mut best_d = f32::MAX;
                let mut best = background;
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let center = [x as f32 + 0.5, y as f32 + 0.5];
                        if !inside(center) {
                            continue;
                        }
                        let dist = seg_dist(center, a, b);
                        if dist < best_d {
                            best_d = dist;
                            best = rgb_at(x, y).unwrap_or(best);
                        }
                    }
                }
                if best_d > 0.9 || contrast(best) < 40 {
                    continue;
                }
                saw_line = true;
                sample = best;
                let inward = [toward[0] - at[0], toward[1] - at[1]];
                let span = inward[0].hypot(inward[1]);
                if span < 6.0 {
                    continue;
                }
                let probe = [
                    at[0] + inward[0] / span * 2.5,
                    at[1] + inward[1] / span * 2.5,
                ];
                if !inside(probe) {
                    continue;
                }
                let crowded = edges
                    .iter()
                    .chain(avoid)
                    .any(|&(c, d)| seg_dist(probe, c, d) < 1.6);
                if crowded {
                    continue;
                }
                let Some(far) = rgb_at(probe[0] as i32, probe[1] as i32) else {
                    continue;
                };
                let same = best
                    .iter()
                    .zip(far)
                    .all(|(near, away)| (*near as i32 - away as i32).abs() < 28);
                if contrast(far) >= 20 && same {
                    saw_fat = true;
                }
            }
            if saw_fat {
                fat += 1;
            } else if saw_line {
                crisp += 1;
            }
        }
        (crisp, fat, sample)
    }

    fn beam_scene(gantry: f32) -> PlotScene {
        let mut scene = dose_scene(2, vec![0.0; 2 * 2 * 16], 1, 0);
        scene.volume.shape = [2, 2, 16];
        scene.volume.origin = [0.0, 0.0, -16.0];
        scene.volume.gantry = gantry;
        scene
    }

    #[test]
    fn a_right_drag_does_not_pan_a_planar_panel() {
        let scene = line_scene();
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(600, 480);
        let cell = layout[0].plot;
        let home = plot.cameras[layout[0].panel];
        plot.apply(
            600,
            480,
            &PlotInput {
                x: cell.x + cell.w * 0.5,
                y: cell.y + cell.h * 0.5,
                dx: 10.0,
                drag: true,
                buttons: 2,
                ..PlotInput::default()
            },
        );
        assert_eq!(plot.cameras[layout[0].panel], home);
    }

    #[test]
    fn adopt_view_drops_a_solo_past_the_new_panel_count() {
        let mut two = line_scene();
        two.panels.push(two.panels[0].clone());
        let bytes = crate::encode_plot(&two, [0.0; 4], [1.0; 4]).unwrap();
        let mut previous = Plot::from_payload(&bytes).unwrap();
        previous.set_solo(Some(1));
        assert_eq!(previous.solo, Some(1));
        let one = crate::encode_plot(&line_scene(), [0.0; 4], [1.0; 4]).unwrap();
        let mut plot = Plot::from_payload(&one).unwrap();
        plot.adopt_view(&previous);
        assert_eq!(plot.solo, None);
        assert!(!plot.layout(400, 300).is_empty());
    }

    #[test]
    fn adopt_view_keeps_profile_integral_off_a_non_profile_panel() {
        // Depth dose and DVH both have no dose plane, so the plane gate
        // alone treats them as matching — only the profile-kind gate keeps
        // the integral flag (and its unit suffix) off the DVH.
        let mut scene = dose_scene(2, vec![0.0; 8], 1, 0);
        scene.panels[4].y_label = "Gy".into();
        let bytes = crate::encode_plot(&scene, [0.0; 4], [1.0; 4]).unwrap();
        let mut previous = Plot::from_payload(&bytes).unwrap();
        assert_eq!(previous.panels[4].title, "Depth dose");
        previous.profile_integral[4] = true;

        let mut other = dose_scene(2, vec![0.0; 8], 1, 0);
        other.panels[4].title = "DVH".into();
        other.panels[4].y_label = "Volume (%)".into();
        let bytes = crate::encode_plot(&other, [0.0; 4], [1.0; 4]).unwrap();
        let mut next = Plot::from_payload(&bytes).unwrap();
        next.adopt_view(&previous);
        assert!(!next.profile_integral[4]);
        assert_eq!(next.panels[4].y_label, "Volume (%)");

        let mut same =
            Plot::from_payload(&crate::encode_plot(&scene, [0.0; 4], [1.0; 4]).unwrap()).unwrap();
        same.adopt_view(&previous);
        assert!(same.profile_integral[4]);
        assert!(
            same.panels[4].y_label.ends_with("·mm²"),
            "{:?}",
            same.panels[4].y_label
        );
    }

    #[test]
    fn a_failed_adopt_lines_drops_pending_guides() {
        let Ok(gpu) = crate::native_gpu() else {
            return;
        };
        let mut scene = dose_scene(2, vec![0.0; 8], 1, 0);
        scene.panels[0].series.push(Series::Polyline {
            xs: vec![0.0, 1.0],
            ys: vec![0.0, 1.0],
            color: [1.0; 4],
            thickness: 1.0,
        });
        let bytes = crate::encode_plot(&scene, [0.0; 4], [1.0; 4]).unwrap();
        let mut previous = Plot::from_payload(&bytes).unwrap();
        let token = previous.line_token.to_string();
        let again =
            crate::encode_plot_reusing(&scene, [0.0; 4], [1.0; 4], "final", Some(&token)).unwrap();
        let mut plot = Plot::from_payload(&again).unwrap();
        assert!(plot.reuse_lines);
        assert!(!plot.pending_guides.is_empty());
        plot.line_token = 0;
        assert!(plot
            .adopt_lines(&mut previous, &gpu.device, &gpu.queue)
            .is_err());
        assert!(plot.pending_guides.is_empty());
    }

    #[test]
    fn attach_parts_replaces_pending_guides_instead_of_accumulating() {
        let mut scene = dose_scene(2, vec![0.0; 8], 1, 0);
        scene.panels[0].series.push(Series::Polyline {
            xs: vec![0.0, 1.0],
            ys: vec![0.0, 1.0],
            color: [1.0; 4],
            thickness: 1.0,
        });
        let bytes = crate::encode_plot(&scene, [0.0; 4], [1.0; 4]).unwrap();
        let token = Plot::from_payload(&bytes).unwrap().line_token.to_string();
        let again =
            crate::encode_plot_reusing(&scene, [0.0; 4], [1.0; 4], "final", Some(&token)).unwrap();
        let mut plot = Plot::from_payload(&again).unwrap();
        let count = plot.pending_guides.len();
        assert!(count > 0);
        plot.pending_guides.push((0, 0, 0));
        let parts = dose_parts(scene.volume.clone(), None).unwrap();
        plot.attach_parts(parts);
        assert_eq!(plot.pending_guides.len(), count);
    }

    #[test]
    fn a_reuse_lines_payload_defers_slice_guides_until_the_splice() {
        // Dose-plane guide ranges index the full line buffer — on a
        // reuse_lines payload marks.lines is suffix-only at attach_parts
        // time, so the capture must run after the splice.
        let mut scene = dose_scene(2, vec![0.0; 8], 1, 0);
        scene.panels[0].series.push(Series::Polyline {
            xs: vec![0.0, 1.0],
            ys: vec![0.0, 1.0],
            color: [1.0; 4],
            thickness: 1.0,
        });
        scene.panels[1].series.push(Series::Polyline {
            xs: vec![5.0, 6.0],
            ys: vec![5.0, 6.0],
            color: [1.0; 4],
            thickness: 1.0,
        });
        let bytes = crate::encode_plot(&scene, [0.0; 4], [1.0; 4]).unwrap();
        let mut previous = Plot::from_payload(&bytes).unwrap();
        let token = previous.line_token.to_string();
        let again =
            crate::encode_plot_reusing(&scene, [0.0; 4], [1.0; 4], "final", Some(&token)).unwrap();
        let mut plot = Plot::from_payload(&again).unwrap();
        assert!(plot.reuse_lines);
        plot.splice_cached_lines(&mut previous);
        assert_eq!(
            plot.guides[0].len(),
            1,
            "the axial guide captured on splice"
        );
        assert!(plot.pending_guides.is_empty());
    }

    #[test]
    fn dose_cells_from_one_decode_share_the_cube() {
        let mut scene = beam_scene(90.0);
        scene.volume.values[5] = 2.0;
        scene.volume.plans = vec![scan_kit_core::SessionDose {
            values: vec![1.0; 2 * 2 * 16],
            shape: [2, 2, 16],
            origin: [0.0, 0.0, -16.0],
            voxel: 1.0,
        }];
        let bytes = crate::encode_plot(&scene, [0.0; 4], [1.0; 4]).unwrap();
        let decoded = crate::payload::Decoded::new(&bytes).unwrap();
        let mut one = Plot::from_decoded(decoded.clone());
        let mut two = Plot::from_decoded(decoded.clone());
        let alone = Plot::from_payload(&bytes).unwrap();
        if crate::native_gpu().is_ok() {
            let mut profile = Plot::from_decoded(decoded);
            profile.set_solo(Some(4));
            profile.draw(64, 64, &PlotInput::default()).unwrap();
            assert!(profile.volume_draw.is_none());
            for plot in [&mut one, &mut two] {
                plot.set_solo(Some(0));
                plot.draw(64, 64, &PlotInput::default()).unwrap();
                assert!(plot.volume_draw.is_some());
            }
            let lattice = &one.dose.as_ref().unwrap().lattice_f16;
            assert!(lattice.get().is_some());
            assert!(Arc::ptr_eq(
                lattice,
                &profile.dose.as_ref().unwrap().lattice_f16
            ));
        }
        let (a, b) = (one.dose.as_ref().unwrap(), two.dose.as_ref().unwrap());
        assert!(Arc::ptr_eq(&a.volume, &b.volume));
        assert!(Arc::ptr_eq(
            a.plans[0].as_ref().unwrap(),
            b.plans[0].as_ref().unwrap()
        ));
        assert_eq!(a.volume.values, alone.dose.as_ref().unwrap().volume.values);
        assert_eq!(one.marks, alone.marks);
        assert_eq!(one.cursor, alone.cursor);
        assert!((one.volume_orbit.azimuth - alone.volume_orbit.azimuth).abs() < 1.0e-6);
        one.set_dose_cursor([9, 0, 40]);
        assert_eq!(one.cursor, [1, 0, 15]);
    }

    #[test]
    fn the_march_box_uses_the_true_lattice_extent_not_the_pooled_shape() {
        let Ok(_gpu) = crate::native_gpu() else {
            return;
        };
        let mut scene = dose_scene(5, vec![1.0; 125], 1, 0);
        scene.volume.voxel = 2.0;
        let bytes = crate::encode_plot(&scene, [0.0; 4], [1.0; 4]).unwrap();
        let mut plot = Plot::from_payload(&bytes).unwrap();
        plot.set_solo(Some(1));
        plot.draw(64, 64, &PlotInput::default()).unwrap();
        // Simulate a pooled upload: div_ceil(5, 2) = 3 cells at 4 mm pad the
        // march box out to 12 mm where the lattice really spans 10 mm.
        let draw = plot.volume_draw.as_mut().unwrap();
        draw.shape = [3.0, 3.0, 3.0];
        draw.spacing = [4.0, 4.0, 4.0];
        let uniform = plot.dose_uniform(1, 1.0, 0.0);
        assert_eq!(uniform[6][..3], [10.0, 10.0, 10.0]);
    }

    #[test]
    fn dose_view_opens_across_the_beam() {
        let background = [0.0, 0.0, 0.0, 1.0];
        let foreground = [1.0, 1.0, 1.0, 1.0];
        let sky = Plot::new(&beam_scene(0.0), background, foreground);
        assert!((sky.volume_orbit.azimuth - HOME_AZIMUTH).abs() < 1.0e-5);
        for gantry in [90.0_f32, 270.0] {
            let mut plot = Plot::new(&beam_scene(gantry), background, foreground);
            let (width, height) = (640u32, 480u32);
            let layout = plot.layout(width, height);
            let cell = layout
                .iter()
                .find(|cell| plot.panels[cell.panel].title == "3D")
                .expect("3D cell");
            let aspect = cell.plot.w / cell.plot.h.max(1.0);
            let (entrance, distal, low, high, x_lo, x_hi) = {
                let grid = plot.dose.as_ref().expect("volume");
                let view = dose_ray(&plot, grid, aspect);
                let film = |point: [f32; 3]| {
                    scan_kit_core::dose_film_open(&grid.volume, view, point).expect("on film")
                };
                (
                    film([1.0, 1.0, 0.0]),
                    film([1.0, 1.0, -16.0]),
                    film([1.0, 0.0, -8.0]),
                    film([1.0, 2.0, -8.0]),
                    film([0.0, 1.0, -8.0]),
                    film([2.0, 1.0, -8.0]),
                )
            };
            for uv in [entrance, distal, low, high, x_lo, x_hi] {
                assert!(
                    (0.02..0.98).contains(&uv[0]) && (0.02..0.98).contains(&uv[1]),
                    "gantry {gantry}: the volume should sit inside the picture, uv {uv:?}"
                );
            }
            let depth_x = distal[0] - entrance[0];
            let depth_y = (distal[1] - entrance[1]).abs();
            assert!(
                depth_x > 0.5,
                "gantry {gantry}: depth should cross the picture, span {depth_x}"
            );
            assert!(
                depth_x > depth_y * 2.0,
                "gantry {gantry}: depth should lie across the view ({depth_x} vs {depth_y})"
            );
            if gantry == 90.0 {
                assert!(high[1] < low[1], "Y should point up the picture");
                let dx = [x_hi[0] - x_lo[0], x_hi[1] - x_lo[1]];
                let dy = [high[0] - low[0], high[1] - low[1]];
                let nx = dx[0].hypot(dx[1]).max(1.0e-6);
                let ny = dy[0].hypot(dy[1]).max(1.0e-6);
                let cross = (dx[0] / nx) * (dy[1] / ny) - (dx[1] / nx) * (dy[0] / ny);
                assert!(
                    cross.abs() > 0.2,
                    "the opening view should show the corner, not a flat side ({cross})"
                );
            }
            plot.volume_orbit.azimuth = 0.2;
            plot.apply(
                width,
                height,
                &PlotInput {
                    reset: true,
                    ..PlotInput::default()
                },
            );
            assert!((plot.volume_orbit.azimuth - opening_azimuth(gantry)).abs() < 1.0e-5);
            let mut reframed = Plot::new(&beam_scene(0.0), background, foreground);
            reframed.adopt_view(&Plot::new(&beam_scene(gantry), background, foreground));
            assert!(
                (reframed.volume_orbit.azimuth - HOME_AZIMUTH).abs() < 1.0e-4,
                "changing gantry from the opening view reframes the beam"
            );
            let mut orbited = Plot::new(&beam_scene(gantry), background, foreground);
            orbited.volume_orbit.azimuth = 0.4;
            let mut kept = Plot::new(&beam_scene(gantry), background, foreground);
            kept.adopt_view(&orbited);
            assert!((kept.volume_orbit.azimuth - 0.4).abs() < 1.0e-5);
        }
    }

    #[test]
    fn dose_view_drag_follows_the_pointer() {
        let mut plot = Plot::new(&beam_scene(90.0), [0.0; 4], [1.0; 4]);
        let (width, height) = (640u32, 480u32);
        let layout = plot.layout(width, height);
        let cell = layout
            .iter()
            .find(|cell| plot.panels[cell.panel].title == "3D")
            .expect("3D cell");
        let x = cell.plot.x + cell.plot.w * 0.5;
        let y = cell.plot.y + cell.plot.h * 0.5;
        let aspect = cell.plot.w / cell.plot.h.max(1.0);
        let point = [1.0, 1.0, -8.0];
        let before = {
            let grid = plot.dose.as_ref().expect("volume");
            scan_kit_core::dose_film_open(&grid.volume, dose_ray(&plot, grid, aspect), point)
                .expect("before")
        };
        let (dx, dy) = (24.0_f32, 40.0_f32);
        plot.apply(
            width,
            height,
            &PlotInput {
                x,
                y,
                dx,
                dy,
                drag: true,
                shift: true,
                buttons: 1,
                ..PlotInput::default()
            },
        );
        let after = {
            let grid = plot.dose.as_ref().expect("volume");
            scan_kit_core::dose_film_open(&grid.volume, dose_ray(&plot, grid, aspect), point)
                .expect("after")
        };
        assert!(
            after[0] > before[0] + 0.01,
            "drag right moves the dose right"
        );
        assert!(
            after[1] > before[1] + 0.01,
            "drag down moves the dose down ({before:?} -> {after:?})"
        );
        let lattice = [2.0, 2.0, 16.0];
        let turned = scan_kit_core::gantry_extent(lattice, 90.0);
        let fy = scan_kit_core::film_height(turned, aspect, 1.0);
        let flat = scan_kit_core::film_height(lattice, aspect, 1.0);
        assert!(
            (fy - flat).abs() > 1.0,
            "pan scale has to use the gantry box"
        );
        let scale = fy / cell.plot.h.max(1.0);
        let (right, up) = turntable_axes(plot.volume_orbit.azimuth, plot.volume_orbit.elevation);
        for axis in 0..3 {
            let expected = -(right[axis] * dx - up[axis] * dy) * scale;
            assert!(
                (plot.pan[axis] - expected).abs() < 1.0e-3,
                "axis {axis}: pan {} expected {expected}",
                plot.pan[axis]
            );
        }
    }

    #[test]
    fn a_right_drag_does_not_move_a_dose_slice_cursor() {
        let mut plot = Plot::new(&dose_scene(4, vec![0.0; 64], 1, 0), [0.0; 4], [1.0; 4]);
        let (width, height) = (640u32, 480u32);
        let layout = plot.layout(width, height);
        let cell = layout
            .iter()
            .find(|cell| plot.panels[cell.panel].title == "Axial")
            .expect("axial cell")
            .plot;
        let x = cell.x + cell.w * 0.25;
        let y = cell.y + cell.h * 0.75;
        let before = plot.cursor;
        plot.apply(
            width,
            height,
            &PlotInput {
                x,
                y,
                dx: 8.0,
                drag: true,
                buttons: 2,
                ..PlotInput::default()
            },
        );
        assert_eq!(plot.cursor, before);
        plot.apply(width, height, &PlotInput::default());
        plot.apply(
            width,
            height,
            &PlotInput {
                x,
                y,
                dx: 8.0,
                drag: true,
                buttons: 1,
                ..PlotInput::default()
            },
        );
        assert_ne!(plot.cursor, before);
    }

    #[test]
    fn dose_view_plot_has_a_border() {
        let mut scene = dose_scene(2, vec![0.0; 8], 1, 0);
        scene.panels.retain(|panel| panel.title == "3D");
        scene.columns = 1;
        scene.row_weights = vec![1.0];
        scene.row_splits = vec![1.0];
        let mut plot = Plot::new(&scene, [0.05, 0.05, 0.05, 1.0], [0.92, 0.92, 0.92, 1.0]);
        let (width, height) = (240u32, 180u32);
        let layout = plot.layout(width, height);
        let frame = plot.paint_cpu(width, height, &layout);
        let rect = layout[0].plot;
        let luma = |x: u32, y: u32| {
            let index = ((y * width + x) * 4) as usize;
            frame[index].max(frame[index + 1]).max(frame[index + 2])
        };
        let x0 = rect.x as u32;
        let y0 = rect.y as u32;
        let x1 = x0 + rect.w as u32 - 1;
        let y1 = y0 + rect.h as u32 - 1;
        let mid_x = x0 + rect.w as u32 / 2;
        let mid_y = y0 + rect.h as u32 / 2;
        for (edge, inward) in [
            ((mid_x, y0), (mid_x, y0 + 1)),
            ((mid_x, y1), (mid_x, y1 - 1)),
            ((x0, mid_y), (x0 + 1, mid_y)),
            ((x1, mid_y), (x1 - 1, mid_y)),
        ] {
            let on = luma(edge.0, edge.1);
            let inside = luma(inward.0, inward.1);
            assert!(on > 40, "missing frame pixel {edge:?} luma {on}");
            assert!(
                on > inside + 15,
                "frame at {edge:?} is not a 1px stroke ({on} vs {inside})"
            );
        }
    }

    #[test]
    fn the_3d_box_stays_visible_as_the_camera_moves() {
        let n = 8usize;
        let mut scene = dose_scene(n, vec![0.0; n * n * n], 1, 0);
        scene.volume.field = [2.0, 6.0, 2.0, 6.0, 2.0, 6.0];
        scene.volume.gantry = 90.0;
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let Ok(gpu) = crate::native_gpu() else {
            eprintln!("skipping: no usable GPU adapter");
            return;
        };
        let (width, height) = (960u32, 640u32);
        let lattice = box_edges([0.0; 3], [n as f32; 3]);
        let field = box_edges([2.0, 2.0, 2.0], [6.0, 6.0, 6.0]);
        let views = [
            (HOME_AZIMUTH, HOME_ELEVATION, 1.0_f32, "home"),
            (HOME_AZIMUTH + 0.9, HOME_ELEVATION - 0.2, 4.0, "zoomed out"),
            (0.15, 1.15, 0.4, "close"),
        ];
        for (azimuth, elevation, zoom, name) in views {
            plot.volume_orbit.azimuth = azimuth;
            plot.volume_orbit.elevation = elevation;
            plot.volume_orbit.zoom = zoom;
            let layout = plot.layout(width, height);
            let cell = layout
                .iter()
                .find(|cell| plot.panels[cell.panel].title == "3D")
                .expect("3D cell");
            let old = 1.5 * cell.plot.h / height as f32;
            assert!(
                old < 0.65,
                "{name}: the 3D picture fills the frame, so this no longer tests a short cell"
            );
            let frame = plot
                .paint_offscreen(gpu, width, height)
                .expect("dose shader");
            let project = |point: [f32; 3]| {
                let grid = plot.dose.as_ref().expect("volume");
                let aspect = cell.plot.w / cell.plot.h.max(1.0);
                let uv = scan_kit_core::dose_film_open(
                    &grid.volume,
                    dose_ray(&plot, grid, aspect),
                    point,
                )?;
                Some([
                    cell.plot.x + uv[0] * cell.plot.w,
                    cell.plot.y + uv[1] * cell.plot.h,
                ])
            };
            let on_film = |edge: ([f32; 3], [f32; 3])| {
                let (a, b) = (project(edge.0)?, project(edge.1)?);
                ((a[0] - b[0]).hypot(a[1] - b[1]) >= 10.0).then_some((a, b))
            };
            let lattice_px: Vec<_> = lattice.iter().copied().filter_map(on_film).collect();
            let field_px: Vec<_> = field.iter().copied().filter_map(on_film).collect();
            let center = project([4.0, 4.0, 4.0]).expect("cube center");
            let bg_index =
                ((cell.plot.y as u32 + 4) * width + (cell.plot.x as u32 + 4)) as usize * 4;
            let background = [frame[bg_index], frame[bg_index + 1], frame[bg_index + 2]];
            let (box_crisp, box_fat, box_at) = wires_near(
                &frame,
                width,
                &cell.plot,
                &lattice_px,
                &[],
                center,
                background,
            );
            let (field_crisp, field_fat, field_at) = wires_near(
                &frame,
                width,
                &cell.plot,
                &field_px,
                &lattice_px,
                center,
                background,
            );
            assert!(
                box_crisp >= 3 && box_fat == 0,
                "{name}: bounding box crisp {box_crisp} fat {box_fat} sample {box_at:?}"
            );
            assert!(
                field_crisp >= 2 && field_fat == 0,
                "{name}: field bounds crisp {field_crisp} fat {field_fat} sample {field_at:?}"
            );
        }
    }

    #[test]
    fn the_sagittal_dose_sits_inside_its_field_box() {
        let (nx, ny, nz) = (3usize, 8usize, 16usize);
        let (hx, hy, hz) = (1usize, 6usize, 2usize);
        let mut values = vec![0.0f32; nx * ny * nz];
        values[hx + nx * (hy + ny * hz)] = 8.0;
        let heat = |cols: u32, rows: u32| Series::Heatmap {
            values: vec![0.0; (cols * rows) as usize],
            cols,
            rows,
            ramp: 1,
            color: [1.0; 4],
            lo: 0.0,
            hi: 8.0,
        };
        let mut scene = line_scene();
        let mut sagittal = scene.panels[0].clone();
        sagittal.title = "Sagittal".into();
        sagittal.xmin = 0.0;
        sagittal.xmax = ny as f32;
        sagittal.ymin = 0.0;
        sagittal.ymax = nz as f32;
        sagittal.series = vec![heat(ny as u32, nz as u32)];
        let mut coronal = sagittal.clone();
        coronal.title = "Coronal".into();
        coronal.xmin = 0.0;
        coronal.xmax = nx as f32;
        coronal.series = vec![heat(nx as u32, nz as u32)];
        scene.panels = vec![sagittal, coronal];
        scene.columns = 2;
        scene.volume = scan_kit_core::VolumeMark {
            values,
            shape: [nx as u32, ny as u32, nz as u32],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ramp: 1,
            hi: 8.0,
            field: [
                hx as f32,
                (hx + 1) as f32,
                hy as f32,
                (hy + 1) as f32,
                hz as f32,
                (hz + 1) as f32,
            ],
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let (width, height) = (480u32, 320u32);
        let layout = plot.layout(width, height);
        let cpu = plot.paint_cpu(width, height, &layout);
        let device = crate::native_gpu();
        let gpu = device.as_ref().map(|gpu| {
            plot.paint_offscreen(gpu, width, height)
                .expect("dose shader")
        });
        let hot = scan_kit_core::sample(1, 1.0).map(|channel| (channel * 255.0).round() as u8);
        let pixel = |frame: &[u8], x: f32, y: f32| {
            let x = x.round().clamp(0.0, width as f32 - 1.0) as usize;
            let y = y.round().clamp(0.0, height as f32 - 1.0) as usize;
            let index = (y * width as usize + x) * 4;
            [frame[index], frame[index + 1], frame[index + 2]]
        };
        let near = |got: [u8; 3], label: &str| {
            assert!(
                got.iter()
                    .zip(hot)
                    .all(|(channel, want)| (*channel as i32 - want as i32).abs() <= 8),
                "{label} {got:?} expect {hot:?}"
            );
        };
        // Off the crosshair, still inside the hot voxel and inside the field box.
        let sagittal_at = plot.project_data(0, hy as f32 + 0.7, hz as f32 + 0.2, width, height);
        near(pixel(&cpu, sagittal_at[0], sagittal_at[1]), "cpu sagittal");
        let coronal_at = plot.project_data(1, hx as f32 + 0.7, hz as f32 + 0.2, width, height);
        near(pixel(&cpu, coronal_at[0], coronal_at[1]), "cpu coronal");
        if let Ok(frame) = gpu {
            near(
                pixel(&frame, sagittal_at[0], sagittal_at[1]),
                "gpu sagittal",
            );
            near(pixel(&frame, coronal_at[0], coronal_at[1]), "gpu coronal");
        }
    }

    #[test]
    fn dose_profiles_overlay_each_session_color() {
        let mut scene = line_scene();
        scene.panels[0].title = "Depth dose".into();
        scene.panels[0].series.clear();
        scene.panels[0].y_label = "Gy".into();
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0, 4.0],
            shape: [1, 1, 2],
            origin: [0.0; 3],
            voxel: 1.0,
            session_colors: vec![[0.1, 0.2, 0.8, 1.0], [0.9, 0.4, 0.1, 1.0]],
            session_focus: 0,
            sessions: vec![
                scan_kit_core::SessionDose {
                    values: Vec::new(),
                    shape: [1, 1, 2],
                    origin: [0.0; 3],
                    voxel: 1.0,
                },
                scan_kit_core::SessionDose {
                    values: vec![9.0, 2.0],
                    shape: [1, 1, 2],
                    origin: [0.0; 3],
                    voxel: 1.0,
                },
            ],
            ..scan_kit_core::VolumeMark::default()
        };
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let lines: Vec<_> = plot
            .live
            .iter()
            .filter(|cloud| cloud.panel == 0)
            .flat_map(|cloud| cloud.lines.iter())
            .collect();
        assert_eq!(lines.len(), 2);
        let blue = lines.iter().find(|line| line.color[2] > 0.5).unwrap();
        let orange = lines.iter().find(|line| line.color[0] > 0.5).unwrap();
        assert!((blue.a[1].max(blue.b[1]) - 4.0).abs() < 1e-3);
        assert!((orange.a[1].max(orange.b[1]) - 9.0).abs() < 1e-3);
    }

    #[test]
    fn an_empty_companion_session_draws_no_profile() {
        // Only the focused session may borrow the home volume — an empty
        // companion used to draw the focused curve again in its color.
        let mut scene = line_scene();
        scene.panels[0].title = "Depth dose".into();
        scene.panels[0].series.clear();
        scene.panels[0].y_label = "Gy".into();
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0, 4.0],
            shape: [1, 1, 2],
            origin: [0.0; 3],
            voxel: 1.0,
            session_colors: vec![[0.1, 0.2, 0.8, 1.0], [0.9, 0.4, 0.1, 1.0]],
            session_focus: 0,
            sessions: vec![
                scan_kit_core::SessionDose {
                    values: Vec::new(),
                    shape: [1, 1, 2],
                    origin: [0.0; 3],
                    voxel: 1.0,
                },
                scan_kit_core::SessionDose {
                    values: Vec::new(),
                    shape: [1, 1, 2],
                    origin: [0.0; 3],
                    voxel: 1.0,
                },
            ],
            ..scan_kit_core::VolumeMark::default()
        };
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let lines: Vec<_> = plot
            .live
            .iter()
            .filter(|cloud| cloud.panel == 0)
            .flat_map(|cloud| cloud.lines.iter())
            .collect();
        assert_eq!(lines.len(), 1, "focus line only, not one per empty session");
    }

    #[test]
    fn a_plan_is_dashed_on_the_measured_samples() {
        let mut scene = line_scene();
        scene.panels[0].title = "Depth dose".into();
        scene.panels[0].series.clear();
        scene.panels[0].y_label = "Gy".into();
        let color = [0.1, 0.2, 0.8, 1.0];
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0; 8],
            shape: [1, 1, 8],
            origin: [0.0; 3],
            voxel: 1.0,
            session_colors: vec![color],
            plans: vec![scan_kit_core::SessionDose {
                values: vec![2.0; 8],
                shape: [1, 1, 8],
                origin: [0.0; 3],
                voxel: 1.0,
            }],
            companions: vec![scan_kit_core::SessionDose {
                values: vec![3.0; 8],
                shape: [1, 1, 8],
                origin: [0.0; 3],
                voxel: 1.0,
            }],
            ..scan_kit_core::VolumeMark::default()
        };
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let lines: Vec<_> = plot
            .live
            .iter()
            .filter(|cloud| cloud.panel == 0)
            .flat_map(|cloud| cloud.lines.iter())
            .collect();
        let measured: Vec<_> = lines
            .iter()
            .filter(|line| line.pattern == LINE_SOLID && line.color[3] > 0.9)
            .collect();
        let plan: Vec<_> = lines
            .iter()
            .filter(|line| line.pattern == LINE_DASH)
            .collect();
        let faded = lines.iter().filter(|line| line.color[3] < 0.7).count();
        assert_eq!(measured.len(), 7);
        assert_eq!(plan.len(), 7);
        assert_eq!(faded, 7);
        assert!(measured.iter().all(|line| line.color == color));
        assert!(plan
            .iter()
            .all(|line| line.color == color && line.thickness == 1.5));
        assert!(plan.iter().zip(measured.iter()).all(|(plan, measured)| {
            (plan.a[0] - measured.a[0]).abs() < 1.0e-4
                && (plan.b[0] - measured.b[0]).abs() < 1.0e-4
                && (plan.a[1] - measured.a[1]).abs() > 0.1
        }));
        let first_dash = lines
            .iter()
            .position(|line| line.pattern == LINE_DASH)
            .unwrap();
        let last_measured = lines
            .iter()
            .rposition(|line| line.pattern == LINE_SOLID && line.color[3] > 0.9)
            .unwrap();
        assert!(first_dash > last_measured);
    }

    #[test]
    fn a_dash_and_a_dot_follow_the_stroke() {
        let camera = scan_kit_core::Camera::new(0.0, 80.0, 0.0, 24.0);
        let plot = PlotRect {
            x: 0.0,
            y: 0.0,
            w: 80.0,
            h: 24.0,
        };
        let matrix = camera.clip_from_data(plot, 80.0, 24.0);
        let paint = |pattern: u8, points: &[[f32; 3]]| {
            let mut lines = Vec::new();
            for pair in points.windows(2) {
                lines.push(LineRec {
                    a: pair[0],
                    b: pair[1],
                    color: [0.0, 1.0, 0.0, 1.0],
                    thickness: 1.5,
                    id: 0,
                    pattern,
                    phase: 0.0,
                });
            }
            stamp_dash(&mut lines, matrix, 80, 24);
            let mut frame = vec![0u8; 80 * 24 * 4];
            for line in &lines {
                stroke_cpu(&mut frame, 80, 24, &matrix, line, plot);
            }
            (lines, frame)
        };
        let row = |frame: &[u8], x: i32| {
            let index = (12usize * 80 + x as usize) * 4;
            frame[index + 1]
        };
        let (solid_lines, solid) = paint(LINE_SOLID, &[[4.0, 12.0, 0.0], [76.0, 12.0, 0.0]]);
        assert_eq!(solid_lines[0].phase, 0.0);
        let (dash_lines, dash) = paint(
            LINE_DASH,
            &[[4.0, 12.0, 0.0], [14.0, 12.0, 0.0], [76.0, 12.0, 0.0]],
        );
        assert!((dash_lines[1].phase - 10.0).abs() < 0.6);
        let mut on = 0usize;
        let mut off = 0usize;
        for x in 8..72 {
            assert!(row(&solid, x) > 200, "solid {x}");
            if row(&dash, x) > 200 {
                on += 1;
            } else {
                off += 1;
            }
        }
        assert!(on > 20, "dash on {on}");
        assert!(off > 10, "dash off {off}");
        // Period is 12px with 8px on. along 10 sits in the gap, so a restarted
        // pattern would light the joint and a continuous one leaves it open.
        assert!(row(&dash, 14) < 40, "joint {}", row(&dash, 14));
        assert!(row(&dash, 6) > 200);
        let (_, dots) = paint(LINE_DOT, &[[4.0, 12.0, 0.0], [76.0, 12.0, 0.0]]);
        let dot_on = (8..72).filter(|x| row(&dots, *x) > 200).count();
        assert!(dot_on < on, "dots {dot_on} dashes {on}");
        assert!(dot_on > 4, "dots {dot_on}");
    }

    #[test]
    fn the_shader_dash_opens_gaps_on_the_stroke() {
        let Ok(gpu) = crate::native_gpu() else {
            eprintln!("skipping: no usable GPU adapter");
            return;
        };
        let mut scene = line_scene();
        scene.panels[0].series.clear();
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = 80.0;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = 24.0;
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        plot.live.push(LiveCloud {
            panel: 0,
            quads: Vec::new(),
            lines: vec![LineRec {
                a: [4.0, 12.0, 0.0],
                b: [76.0, 12.0, 0.0],
                color: [0.0, 1.0, 0.0, 1.0],
                thickness: 2.0,
                id: 0,
                pattern: LINE_DASH,
                phase: 0.0,
            }],
            dose: false,
            crosshair: false,
        });
        let (width, height) = (160u32, 80u32);
        let frame = plot.paint_offscreen(gpu, width, height).expect("dash");
        let a = plot.project_data(0, 4.0, 12.0, width, height);
        let b = plot.project_data(0, 76.0, 12.0, width, height);
        let mut on = 0usize;
        let mut off = 0usize;
        for step in 1..48 {
            let t = step as f32 / 48.0;
            let x = (a[0] + (b[0] - a[0]) * t).floor() as i32;
            let y = (a[1] + (b[1] - a[1]) * t).floor() as i32;
            if x < 1 || y < 1 || x >= width as i32 - 1 || y >= height as i32 - 1 {
                continue;
            }
            let index = (y as usize * width as usize + x as usize) * 4;
            if frame[index + 1] > 180 && frame[index] < 80 {
                on += 1;
            } else {
                off += 1;
            }
        }
        assert!(on > 8 && off > 4, "shader dash on {on} off {off}");
    }

    #[test]
    fn a_toolbar_hides_the_canvas_title() {
        let panel = Panel {
            title: "Depth dose".into(),
            y_label: "Gy".into(),
            x_label: String::new(),
            xmin: 0.0,
            xmax: 1.0,
            ymin: 0.0,
            ymax: 1.0,
            series: Vec::new(),
            x_labels: Vec::new(),
            equal: false,
            orbit: false,
            zmin: 0.0,
            zmax: 1.0,
            z_label: String::new(),
        };
        let camera = Camera::new(0.0, 1.0, 0.0, 1.0);
        let cell = Cell {
            cell: PlotRect {
                x: 0.0,
                y: 0.0,
                w: 200.0,
                h: 160.0,
            },
            plot: PlotRect {
                x: 40.0,
                y: 28.0,
                w: 120.0,
                h: 100.0,
            },
            panel: 0,
        };
        let ink = [1.0, 1.0, 1.0, 1.0];
        let shown = labels_for(&panel, &camera, &cell, ink, true, None);
        let hidden = labels_for(&panel, &camera, &cell, ink, false, None);
        let title_y = cell.cell.y + atlas().ascent;
        let on_title = |glyphs: &[GlyphRec]| {
            glyphs
                .iter()
                .filter(|glyph| (glyph.anchor[1] - title_y).abs() < 0.5 && glyph.anchor[3] < 0.5)
                .count()
        };
        assert!(on_title(&shown) >= 8);
        assert_eq!(on_title(&hidden), 0);
        assert!(!hidden.is_empty(), "axis labels stay");
    }

    #[test]
    fn the_crosshair_sits_on_the_slice_picture() {
        let mut scene = line_scene();
        scene.panels.truncate(1);
        scene.panels[0].title = "Axial".into();
        scene.panels[0].equal = false;
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = 2.0;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = 2.0;
        scene.panels[0].series = vec![
            Series::Heatmap {
                values: vec![0.0; 4],
                cols: 2,
                rows: 2,
                ramp: 0,
                color: [1.0; 4],
                lo: 0.0,
                hi: 1.0,
            },
            Series::Guide {
                xs: vec![0.0, 2.0, 2.0, 0.0, 0.0],
                ys: vec![0.0, 0.0, 2.0, 2.0, 0.0],
                color: [0.95, 0.72, 0.2, 0.9],
                thickness: 1.0,
            },
        ];
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0, 0.0, 0.0, 0.0],
            shape: [2, 2, 1],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let bounds = [0.0, 2.0, 0.0, 2.0];
        let volume = &plot.dose.as_ref().unwrap().volume;
        let x = volume.mm_of(0, plot.cursor[0]);
        let y = volume.mm_of(1, plot.cursor[1]);
        let expected = crate::dose::display_mm(x, y, bounds, 0);
        let cross = plot
            .live
            .iter()
            .find(|cloud| cloud.panel == 0 && cloud.lines.len() == 2)
            .unwrap();
        let hit = line_crossing(&cross.lines);
        assert!((hit[0] - expected[0]).abs() < 1e-3);
        assert!((hit[1] - expected[1]).abs() < 1e-3);
        assert!((hit[0] - x).abs() < 1e-3);
        let guide = plot
            .live
            .iter()
            .find(|cloud| cloud.panel == 0 && cloud.lines.len() > 2)
            .unwrap();
        let right = guide
            .lines
            .iter()
            .map(|line| line.a[0].max(line.b[0]))
            .fold(0.0, f32::max);
        assert!((right - 2.0 * crate::dose::FILM_X).abs() < 1e-3);

        let layout = plot.layout(200, 200);
        let cell = &layout[0];
        let matrix = plot
            .view_camera(0, &cell.plot)
            .clip_from_data(cell.plot, 200.0, 200.0);
        let data_x = 1.5;
        let data_y = 1.0;
        let ndc_x = matrix[0] * data_x + matrix[12];
        let ndc_y = matrix[5] * data_y + matrix[13];
        plot.apply(
            200,
            200,
            &PlotInput {
                x: (ndc_x + 1.0) * 0.5 * 200.0,
                y: (1.0 - ndc_y) * 0.5 * 200.0,
                drag: true,
                ..PlotInput::default()
            },
        );
        assert_eq!(plot.cursor[0], 1);

        let x = plot.dose.as_ref().unwrap().volume.mm_of(0, plot.cursor[0]);
        let y = plot.dose.as_ref().unwrap().volume.mm_of(1, plot.cursor[1]);
        plot.dose_action(0, "rotate");
        let expected = crate::dose::display_mm(x, y, bounds, 1);
        let cross = plot
            .live
            .iter()
            .find(|cloud| cloud.panel == 0 && cloud.lines.len() == 2)
            .unwrap();
        let hit = line_crossing(&cross.lines);
        assert!((hit[0] - expected[0]).abs() < 1e-3);
        assert!((hit[1] - expected[1]).abs() < 1e-3);
    }

    fn pixel_rgb(frame: &[u8], width: u32, x: i32, y: i32) -> [u8; 3] {
        if x < 0 || y < 0 {
            return [0; 3];
        }
        let index = ((y as u32 * width) + x as u32) as usize * 4;
        if index + 2 >= frame.len() {
            return [0; 3];
        }
        [frame[index], frame[index + 1], frame[index + 2]]
    }

    #[test]
    fn a_wide_slice_paints_zero_and_the_crosshair_past_the_volume() {
        let mut scene = line_scene();
        scene.panels[0].title = "Axial".into();
        scene.panels[0].equal = false;
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = 4.0;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = 4.0;
        scene.panels[0].series = vec![Series::Heatmap {
            values: vec![0.0; 16],
            cols: 4,
            rows: 4,
            ramp: 1,
            color: [1.0; 4],
            lo: 0.0,
            hi: 4.0,
        }];
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![4.0; 16],
            shape: [4, 4, 1],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ramp: 1,
            lo: 0.0,
            hi: 4.0,
            mode: 0,
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let dose = plot
            .marks
            .quads
            .iter()
            .find(|quad| quad.heat > 1.5 && quad.heat < 2.5)
            .unwrap();
        assert!((dose.a[0]).abs() < 1e-3 && (dose.b[0] - 4.0).abs() < 1e-3);
        let layout = plot.layout(480, 160);
        let camera = plot.view_camera(0, &layout[0].plot);
        assert!(
            camera.xmin < -0.5,
            "the window opens past the volume, xmin {}",
            camera.xmin
        );
        let cpu = plot.paint_cpu(480, 160, &layout);
        let cross = plot.live.iter().find(|cloud| cloud.crosshair).unwrap();
        let horizontal = cross
            .lines
            .iter()
            .find(|line| (line.a[1] - line.b[1]).abs() < 1e-3)
            .unwrap();
        assert!(horizontal.a[0] <= camera.xmin + 1e-3);
        assert!(horizontal.b[0] >= camera.xmax - 1e-3);
        let margin_x = camera.xmin * 0.5;
        let quiet = plot.project_data(0, margin_x, 3.0, 480, 160);
        let zero = scan_kit_core::sample(1, 0.0).map(|channel| (channel * 255.0).round() as u8);
        let got = pixel_rgb(&cpu, 480, quiet[0] as i32, quiet[1] as i32);
        assert!(
            got.iter()
                .zip(zero)
                .all(|(got, want)| (*got as i32 - want as i32).abs() <= 2),
            "margin {got:?} zero {zero:?}"
        );
        let inside = plot.project_data(0, 2.0, 2.0, 480, 160);
        let hot = pixel_rgb(&cpu, 480, inside[0] as i32, inside[1] as i32);
        assert!(
            hot.iter()
                .zip(zero)
                .any(|(got, want)| (*got as i32 - want as i32).abs() > 20),
            "the volume stays on its bounds, pixel {hot:?}"
        );
        let on_line = plot.project_data(0, margin_x, horizontal.a[1], 480, 160);
        let mut brightest = 0i32;
        for dy in -2..=2 {
            let rgb = pixel_rgb(&cpu, 480, on_line[0] as i32, on_line[1] as i32 + dy);
            brightest = brightest.max(rgb.iter().map(|channel| *channel as i32).sum());
        }
        let quiet_sum: i32 = got.iter().map(|channel| *channel as i32).sum();
        assert!(
            brightest > quiet_sum + 80,
            "crosshair sum {brightest} beside zero sum {quiet_sum}"
        );
    }

    #[test]
    fn an_integrated_profile_stays_in_the_frame() {
        let mut scene = line_scene();
        scene.panels.truncate(1);
        scene.panels[0].title = "Depth dose".into();
        scene.panels[0].y_label = "Gy".into();
        scene.panels[0].x_label = String::new();
        scene.panels[0].series = vec![Series::Polyline {
            xs: vec![0.0, 1.0],
            ys: vec![1.0, 4.0],
            color: [1.0; 4],
            thickness: 1.5,
        }];
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = 1.0;
        scene.panels[0].ymin = 1.0;
        scene.panels[0].ymax = 4.0;
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![4.0, 0.0, 1.0, 0.0],
            shape: [2, 1, 2],
            origin: [0.0, 0.0, 0.0],
            voxel: 2.0,
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        plot.cameras[0].ymin = 2.0;
        plot.cameras[0].ymax = 3.5;
        let before = plot.cameras[0].ymax;
        plot.dose_action(0, "integral");
        let top = plot
            .live
            .iter()
            .find(|cloud| cloud.panel == 0)
            .unwrap()
            .lines
            .iter()
            .map(|line| line.a[1].max(line.b[1]))
            .fold(f32::MIN, f32::max);
        assert!(top > before);
        assert!(plot.cameras[0].ymax + 1e-3 >= top);
        assert!(plot.cameras[0].ymin - 1e-3 <= 4.0);
        assert_eq!(plot.panels[0].y_label, "Gy·mm²");
        let mut again = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        again.adopt_view(&plot);
        again.dose_action(0, "integral");
        assert!((again.cameras[0].ymax - before).abs() < 1e-3);
        assert!((again.cameras[0].ymin - 2.0).abs() < 1e-3);
        assert_eq!(again.panels[0].y_label, "Gy");
        let mut wide = scene.clone();
        wide.panels[0].ymin = 0.0;
        wide.panels[0].ymax = 80.0;
        let mut reloaded = Plot::new(&wide, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        reloaded.adopt_view(&plot);
        assert_eq!(reloaded.panels[0].y_label, "Gy·mm²");
        reloaded.dose_action(0, "integral");
        assert!((reloaded.cameras[0].ymax - 80.0).abs() < 1e-3);
        assert!((reloaded.cameras[0].ymin).abs() < 1e-3);
        assert_eq!(reloaded.panels[0].y_label, "Gy");
        plot.dose_action(0, "integral");
        assert!((plot.cameras[0].ymax - before).abs() < 1e-3);
        assert!((plot.cameras[0].ymin - 2.0).abs() < 1e-3);
        assert_eq!(plot.panels[0].y_label, "Gy");
    }

    fn line_crossing(lines: &[LineRec]) -> [f32; 2] {
        let vertical = lines
            .iter()
            .find(|line| (line.a[0] - line.b[0]).abs() < 1e-3)
            .unwrap();
        let horizontal = lines
            .iter()
            .find(|line| (line.a[1] - line.b[1]).abs() < 1e-3)
            .unwrap();
        [vertical.a[0], horizontal.a[1]]
    }

    #[test]
    fn the_3d_cell_paints_the_dose_box() {
        let n = 16usize;
        let mut values = vec![0.0f32; n * n * n];
        for z in 5..11 {
            for y in 5..11 {
                for x in 5..11 {
                    values[x + n * (y + n * z)] = 4.0;
                }
            }
        }
        let mut scene = line_scene();
        scene.panels[0].title = "3D".into();
        scene.panels[0].equal = true;
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = n as f32;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = n as f32;
        scene.panels[0].series = vec![Series::Heatmap {
            values: vec![0.0; n * n],
            cols: n as u32,
            rows: n as u32,
            ramp: 1,
            color: [1.0; 4],
            lo: 0.0,
            hi: 4.0,
        }];
        scene.volume = scan_kit_core::VolumeMark {
            values,
            shape: [n as u32, n as u32, n as u32],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ramp: 1,
            hi: 4.0,
            mode: 1,
            ..scan_kit_core::VolumeMark::default()
        };
        let expect = scan_kit_core::sample(1, 1.0).map(|channel| (channel * 255.0).round() as u8);
        for filter in [0u8, 1] {
            scene.volume.filter = filter;
            let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
            let layout = plot.layout(320, 320);
            let rect = layout[0].plot;
            let x = (rect.x + rect.w * 0.5) as u32;
            let y = (rect.y + rect.h * 0.5) as u32;
            let cpu = plot.paint_cpu(320, 320, &layout);
            let cpu_px = &cpu[((y * 320 + x) * 4) as usize..][..3];
            assert!(
                cpu_px
                    .iter()
                    .zip(expect)
                    .all(|(got, want)| (*got as i32 - want as i32).abs() <= 2),
                "cpu filter {filter} {cpu_px:?} expect {expect:?}"
            );
            let frame =
                render_plot(&scene, 320, 320, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]).unwrap();
            if frame.is_empty() {
                return;
            }
            let gpu_px = &frame[((y * 320 + x) * 4) as usize..][..3];
            assert!(
                gpu_px
                    .iter()
                    .zip(expect)
                    .all(|(got, want)| (*got as i32 - want as i32).abs() <= 2),
                "gpu filter {filter} {gpu_px:?} expect {expect:?}"
            );
        }
    }

    #[test]
    fn the_3d_axes_hang_readable_titles() {
        let short = axis_ticks(0.0, 4.0);
        assert_eq!(short, vec![(0.0, true), (4.0, true)]);
        let partial = axis_ticks(0.0, 16.0);
        assert_eq!(partial.last().map(|tick| tick.0), Some(16.0));
        assert!(partial.last().is_some_and(|tick| tick.1));
        let century = axis_ticks(0.0, 100.0);
        assert_eq!(century.first().map(|tick| tick.0), Some(0.0));
        assert_eq!(century.last().map(|tick| tick.0), Some(100.0));
        let numbered = century.iter().filter(|tick| tick.1).count();
        assert!(numbered <= 8, "{numbered} numbered ticks");
        assert!(century.iter().any(|tick| !tick.1), "minor ticks");
        let long = axis_ticks(0.0, 1200.0);
        assert!(long.len() <= 98, "{} ticks", long.len());
        assert!(
            long[..long.len() - 1]
                .iter()
                .any(|(value, _)| *value > 1000.0),
            "long axes must not stop at the first 96 centimetre marks: {long:?}"
        );

        let n = 8usize;
        let mut scene = line_scene();
        scene.panels[0].title = "3D".into();
        scene.panels[0].series.clear();
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0; n * n * n],
            shape: [n as u32, n as u32, n as u32],
            origin: [0.0, 0.0, 0.0],
            voxel: 10.0,
            ramp: 1,
            hi: 1.0,
            mode: 1,
            ..scan_kit_core::VolumeMark::default()
        };
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(360, 360);
        let cell = &layout[0];
        let labels = volume_labels(&plot, cell);
        let titles: Vec<_> = labels
            .iter()
            .filter(|label| label.title)
            .map(|label| label.text.as_str())
            .collect();
        assert_eq!(titles, ["X (mm)", "Y (mm)", "Depth (mm)"]);
        assert!(
            labels.iter().any(|label| label.angle.abs() > 0.05),
            "titles follow the edge"
        );
        for title in labels.iter().filter(|label| label.title) {
            assert!(
                title.at[0] > cell.plot.x && title.at[0] < cell.plot.x + cell.plot.w,
                "{} left the film",
                title.text
            );
        }
        assert!(
            labels.iter().any(|label| !label.title && label.text == "0"),
            "an edge starts at 0"
        );
        assert!(
            labels
                .iter()
                .any(|label| !label.title && label.text == "80"),
            "an edge names its far end"
        );
        let grid = plot.dose.as_ref().expect("volume");
        let view = dose_ray(&plot, grid, cell.plot.w / cell.plot.h.max(1.0));
        let corner = scan_kit_core::dose_film_open(&grid.volume, view, [0.0, 0.0, 80.0])
            .expect("entrance corner");
        let corner = [
            cell.plot.x + corner[0] * cell.plot.w,
            cell.plot.y + corner[1] * cell.plot.h,
        ];
        let hung = labels.iter().any(|label| {
            !label.title
                && label.text == "0"
                && (label.at[0] - corner[0]).hypot(label.at[1] - corner[1]) > 10.0
        });
        assert!(hung, "numbers hang off the tick");
        let glyphs = dose_chrome(&plot, cell);
        assert!(glyphs.iter().all(|glyph| glyph.anchor[3] < -0.5));
        let bits = plot.dose_uniform(0, cell.plot.w / cell.plot.h.max(1.0), 0.0)[6][3];
        let sides = axis_sides(&grid.volume, view);
        let packed = (sides[0] + sides[1] * 2 + sides[2] * 4) as f32;
        assert_eq!(bits, packed, "the march ticks use the same outward side");
    }

    #[test]
    fn a_dead_dose_plot_has_no_color_scale() {
        let scene = dose_scene(4, vec![1.0; 64], 1, 0);
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(48, 160);
        assert!(
            layout[0].plot.w <= 0.0 || layout[0].plot.h <= 0.0,
            "test needs a dead plot, got {:?}",
            layout[0].plot
        );
        assert!(color_scale(&plot, &layout[0], 0.0).is_none());
    }

    #[test]
    fn a_color_scale_with_an_overflowing_span_is_not_drawn() {
        let mut scene = dose_scene(4, vec![1.0; 64], 1, 0);
        scene.volume.lo = -3.0e38;
        scene.volume.hi = 3.0e38;
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(400, 160);
        assert!(color_scale(&plot, &layout[0], 0.0).is_none());
    }

    #[test]
    fn a_wider_recalculated_y_axis_does_not_resurrect_the_plot() {
        let mut scene = dose_scene(4, vec![1.0; 64], 1, 0);
        scene.panels.truncate(1);
        scene.columns = 1;
        scene.row_weights.clear();
        scene.row_splits.clear();
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = 1.0;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = 1.0;
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(77, 5000);
        assert_eq!(layout[0].plot.w, 0.0, "{:?}", layout[0].plot);
    }

    #[test]
    fn dose_views_fill_the_cell_and_the_color_axis_is_numbered() {
        let (majors, _, labels, offset) = color_axis_ticks(0.0, 4.0, 6);
        assert!((majors[0]).abs() < 1e-4);
        assert!((majors[majors.len() - 1] - 4.0).abs() < 1e-4);
        assert_eq!(labels[0], "0");
        assert_eq!(labels[labels.len() - 1], "4");
        assert!(offset.is_empty(), "{offset}");
        let (crossed, _, _, _) = color_axis_ticks(-1.0, 1.0, 6);
        assert!(crossed.iter().any(|value| value.abs() < 1e-4));
        let (_, _, _, offset) = color_axis_ticks(0.0, 1.0e-6, 4);
        assert!(offset.contains('⁻'), "{offset}");
        let (_, _, labels, _) = color_axis_ticks(-2.0, 0.0, 4);
        assert!(labels.iter().any(|label| label.contains('−')), "{labels:?}");
        let (_, _, close, _) = color_axis_ticks(1.000001, 1.000002, 4);
        assert_eq!(
            close.iter().collect::<std::collections::HashSet<_>>().len(),
            close.len(),
            "close color-axis endpoints collapsed: {close:?}"
        );

        let mut scene = line_scene();
        scene.panels[0].title = "Axial".into();
        scene.panels[0].equal = true;
        scene.panels[0].x_label = "X (mm)".into();
        scene.panels[0].y_label = "Y (mm)".into();
        let mut axial_plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let axial = axial_plot.layout(400, 160);
        let cell = &axial[0];
        assert!(
            cell.plot.w > cell.plot.h * 1.3,
            "a wide slice fills the cell, plot {}x{}",
            cell.plot.w,
            cell.plot.h
        );
        assert!(cell.plot.x > cell.cell.x + 8.0, "y ticks sit on the border");
        let origin = axial_plot.project_data(0, 0.0, 0.0, 400, 160);
        let east = axial_plot.project_data(0, 1.0, 0.0, 400, 160);
        let north = axial_plot.project_data(0, 0.0, 1.0, 400, 160);
        let dx = (east[0] - origin[0]).abs();
        let dy = (origin[1] - north[1]).abs();
        assert!(
            (dx - dy).abs() < 0.05,
            "a millimetre is {dx} px across and {dy} px up"
        );
        axial_plot.cameras[0] = scan_kit_core::Camera::new(0.0, 20.0, 0.0, 10.0);
        axial_plot.turns[0] = 1;
        let bounds = [0.0, 20.0, 0.0, 10.0];
        let here = crate::dose::display_mm(5.0, 5.0, bounds, 1);
        let along = crate::dose::display_mm(6.0, 5.0, bounds, 1);
        let across = crate::dose::display_mm(5.0, 6.0, bounds, 1);
        let p0 = axial_plot.project_data(0, here[0], here[1], 400, 160);
        let p1 = axial_plot.project_data(0, along[0], along[1], 400, 160);
        let p2 = axial_plot.project_data(0, across[0], across[1], 400, 160);
        let turned_x = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
        let turned_y = (p2[0] - p0[0]).hypot(p2[1] - p0[1]);
        assert!(
            (turned_x - turned_y).abs() < 0.05,
            "a turned millimetre is {turned_x} px by {turned_y} px"
        );

        scene.panels[0].title = "3D".into();
        scene.panels[0].x_label.clear();
        scene.panels[0].y_label.clear();
        let volume = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]).layout(400, 160);
        let cell = &volume[0];
        assert!(cell.plot.x < cell.cell.x + 12.0, "3D has no y axis gutter");
        assert!(cell.plot.w > cell.cell.w - color_column_width() - 16.0);

        let mut band = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let open = band.layout(400, 160);
        band.set_chrome(40.0);
        let held = band.layout(400, 160);
        assert!(
            held[0].plot.y >= open[0].cell.y + 40.0,
            "the picture starts under the toolbar"
        );

        let n = 4usize;
        scene.panels[0].series = vec![Series::Heatmap {
            values: vec![0.0; n * n],
            cols: n as u32,
            rows: n as u32,
            ramp: 1,
            color: [1.0; 4],
            lo: 0.0,
            hi: 4.0,
        }];
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0; n * n * n],
            shape: [n as u32, n as u32, n as u32],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ramp: 1,
            hi: 4.0,
            mode: 1,
            unit: "Gy".into(),
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(160, 160);
        let glyphs = color_axis_glyphs(&plot, &layout[0], 0.0);
        assert!(glyphs.len() > 4, "tick labels");
        let (_, ticks) = color_axis_quads(&plot, &layout[0], 0.0);
        let bar = color_bar_rect(&layout[0]);
        // The first four quads are the bar frame — including them makes the
        // fold equal the bound by construction, so skip to the real ticks.
        let lowest = ticks
            .iter()
            .skip(4)
            .map(|tick| tick.a[1].max(tick.b[1]))
            .fold(bar.y, f32::max);
        assert!(
            (lowest - (bar.y + bar.h)).abs() < 1e-3,
            "the bottom tick ends at {lowest}, the bar at {}",
            bar.y + bar.h
        );
        assert!(
            glyphs.iter().any(|glyph| glyph.anchor[2] > 0.5),
            "unit title"
        );
        assert!(glyphs
            .iter()
            .any(|glyph| glyph.anchor[0] > layout[0].plot.x + layout[0].plot.w));
        let cpu = plot.paint_cpu(160, 160, &layout);
        let bar = color_bar_rect(&layout[0]);
        let x = (bar.x + 2.0) as u32;
        let y = (bar.y + 2.0) as u32;
        let t = (1.0 - ((y as f32 + 0.5 - bar.y) / bar.h)).clamp(0.0, 1.0);
        let expect = scan_kit_core::sample(1, t).map(|channel| (channel * 255.0).round() as u8);
        let got = &cpu[((y * 160 + x) * 4) as usize..][..3];
        assert!(
            got.iter()
                .zip(expect)
                .all(|(got, want)| (*got as i32 - want as i32).abs() <= 2),
            "cpu bar {got:?} expect {expect:?}"
        );
        let frame =
            render_plot(&scene, 160, 160, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]).unwrap();
        if frame.is_empty() {
            return;
        }
        let gpu = &frame[((y * 160 + x) * 4) as usize..][..3];
        assert!(
            gpu.iter()
                .zip(expect)
                .all(|(got, want)| (*got as i32 - want as i32).abs() <= 2),
            "gpu bar {gpu:?} expect {expect:?}"
        );
    }

    #[test]
    fn the_integrate_peak_reaches_the_top_of_the_ramp() {
        let n = 16usize;
        let mut values = vec![0.0f32; n * n * n];
        for z in 0..n {
            let depth = z as f32 / n as f32;
            let dose = 0.35 + 0.65 * (-((depth - 0.8) / 0.08).powi(2)).exp();
            for y in 0..n {
                for x in 0..n {
                    let dx = x as f32 / n as f32 - 0.5;
                    let dy = y as f32 / n as f32 - 0.5;
                    values[x + n * (y + n * z)] = dose * (-(dx * dx + dy * dy) / 0.02).exp();
                }
            }
        }
        let peak = values.iter().copied().fold(0.0f32, f32::max);
        let mut scene = line_scene();
        scene.panels[0].title = "3D".into();
        scene.panels[0].equal = true;
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = n as f32;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = n as f32;
        scene.panels[0].series = vec![Series::Heatmap {
            values: vec![0.0; n * n],
            cols: n as u32,
            rows: n as u32,
            ramp: 1,
            color: [1.0; 4],
            lo: 0.0,
            hi: peak,
        }];
        scene.volume = scan_kit_core::VolumeMark {
            values,
            shape: [n as u32, n as u32, n as u32],
            voxel: 1.0,
            ramp: 1,
            hi: peak,
            mode: 0,
            filter: 1,
            ..scan_kit_core::VolumeMark::default()
        };
        let top = scan_kit_core::sample(1, 1.0).map(|channel| (channel * 255.0).round() as u8);
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(96, 96);
        let rect = layout[0].plot;
        let cpu = plot.paint_cpu(96, 96, &layout);
        assert!(
            ramp_top_is_in_the_cloud(&cpu, 96, rect, top),
            "cpu missed the top of the ramp"
        );
        let frame =
            render_plot(&scene, 96, 96, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]).unwrap();
        if frame.is_empty() {
            return;
        }
        assert!(
            ramp_top_is_in_the_cloud(&frame, 96, rect, top),
            "gpu missed the top of the ramp"
        );
    }

    #[test]
    fn a_solid_cube_fills_its_projection() {
        let n = 16usize;
        let mut scene = line_scene();
        scene.panels[0].title = "3D".into();
        scene.panels[0].equal = true;
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = n as f32;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = n as f32;
        scene.panels[0].series = vec![Series::Heatmap {
            values: vec![0.0; n * n],
            cols: n as u32,
            rows: n as u32,
            ramp: 1,
            color: [1.0; 4],
            lo: 0.0,
            hi: 1.0,
        }];
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0; n * n * n],
            shape: [n as u32, n as u32, n as u32],
            voxel: 1.0,
            ramp: 1,
            hi: 1.0,
            mode: 0,
            filter: 1,
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(96, 96);
        let rect = layout[0].plot;
        let cpu = plot.paint_cpu(96, 96, &layout);
        let cpu_fill = projection_fill(&cpu, 96, rect);
        assert!(cpu_fill > 0.5, "cpu projection fill {cpu_fill}");
        let frame =
            render_plot(&scene, 96, 96, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]).unwrap();
        if frame.is_empty() {
            return;
        }
        let gpu_fill = projection_fill(&frame, 96, rect);
        assert!(gpu_fill > 0.5, "gpu projection fill {gpu_fill}");
    }

    #[test]
    fn half_float_keeps_the_dose_values_we_paint() {
        assert_eq!(f32_to_f16(0.0), 0);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-1.0), 0xbc00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(2.0), 0x4000);
        assert_eq!(f32_to_f16(4.0), 0x4400);
        assert_ne!(f32_to_f16(6.0e-5), 0);
        assert_eq!(f32_to_f16(5.9604645e-8), 1);
    }

    #[test]
    fn a_side_panel_spans_the_column_beside_it() {
        let mut scene = line_scene();
        let panel = scene.panels[0].clone();
        scene.panels.push(panel.clone());
        scene.panels.push(panel);
        scene.columns = 2;
        scene.column_weights = vec![3.0, 1.4];
        scene.side = 1;
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(400, 420);
        let top = &layout[0].cell;
        let lower = &layout[1].cell;
        let side = &layout[2].cell;
        assert!((top.y - side.y).abs() < 1.0, "{} {}", top.y, side.y);
        let left_bottom = lower.y + lower.h;
        let side_bottom = side.y + side.h;
        assert!(
            (left_bottom - side_bottom).abs() < 1.0,
            "{left_bottom} {side_bottom}"
        );
        assert!(side.h > top.h, "{} {}", side.h, top.h);
        assert!(side.x > top.x);
    }

    #[test]
    fn an_oversized_side_grid_clamps_columns_but_keeps_the_side_weight() {
        let mut scene = line_scene();
        let panel = scene.panels[0].clone();
        scene.panels.push(panel.clone());
        scene.panels.push(panel);
        scene.columns = 20;
        let mut weights = vec![100.0; 21];
        weights[0] = 3.0;
        weights[1] = 1.0;
        weights[20] = 2.0;
        scene.column_weights = weights;
        scene.side = 1;
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(100, 300);
        for cell in &layout {
            assert!(
                cell.cell.w.is_finite() && cell.cell.w > 0.0,
                "{:?}",
                cell.cell
            );
        }
        let first = layout[0].cell.w;
        let second = layout[1].cell.w;
        let side = layout[2].cell.w;
        assert!((first / second - 3.0).abs() < 0.05, "{first} {second}");
        assert!((side / second - 2.0).abs() < 0.05, "{side} {second}");
    }

    #[test]
    fn a_paired_grid_keeps_a_side_column() {
        let mut scene = line_scene();
        let panel = scene.panels[0].clone();
        scene.panels.push(panel.clone());
        scene.panels.push(panel.clone());
        scene.panels.push(panel.clone());
        scene.panels.push(panel);
        scene.columns = 2;
        scene.column_weights = vec![3.0, 1.4, 1.4];
        scene.side = 1;
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let layout = plot.layout(800, 420);
        let time = &layout[0].cell;
        let spectrum = &layout[1].cell;
        let time_below = &layout[2].cell;
        let side = &layout[4].cell;
        assert!((time.y - spectrum.y).abs() < 1.0);
        assert!(spectrum.x > time.x);
        assert!(time_below.y > time.y);
        assert!((time.y - side.y).abs() < 1.0);
        let left_bottom = time_below.y + time_below.h;
        assert!((left_bottom - (side.y + side.h)).abs() < 1.0);
        assert!(side.x > spectrum.x);
    }

    #[test]
    fn equal_axes_stay_square_in_a_wide_frame() {
        let mut scene = line_scene();
        scene.panels[0].equal = true;
        scene.panels[0].xmin = -2.0;
        scene.panels[0].xmax = 2.0;
        scene.panels[0].ymin = -2.0;
        scene.panels[0].ymax = 2.0;
        let plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let frame = plot.layout(480, 200)[0].plot;
        assert!(
            (frame.w - frame.h).abs() <= 1.0,
            "{} x {}",
            frame.w,
            frame.h
        );
    }

    #[test]
    fn a_baked_heatmap_matches_the_catalog_and_keeps_low_y_last() {
        let turbo = scan_kit_core::index("turbo");
        let bytes = heatmap_bytes(&[1.0], 1, 1, turbo, [1.0; 4], 0.0, 1.0);
        let rgb = scan_kit_core::sample(turbo, 1.0);
        assert_eq!(bytes[0], byte(rgb[0]));
        assert_eq!(bytes[1], byte(rgb[1]));
        assert_eq!(bytes[2], byte(rgb[2]));
        assert_eq!(bytes[3], 255);
        let gray = scan_kit_core::index("gray");
        let white = [1.0, 1.0, 1.0, 1.0];
        let bytes = heatmap_bytes(&[0.0, 5.0], 2, 1, gray, white, 0.0, 5.0);
        assert_eq!(bytes, vec![0, 0, 0, 255, 255, 255, 255, 255]);
        // Value row 0 is the low y, so it is the last texture row.
        let bytes = heatmap_bytes(&[0.0, 5.0], 1, 2, gray, white, 0.0, 5.0);
        assert_eq!(bytes, vec![255, 255, 255, 255, 0, 0, 0, 255]);
    }

    #[test]
    fn the_cpu_fill_reads_the_baked_ramp() {
        let mut scene = line_scene();
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = 1.0;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = 1.0;
        scene.panels[0].series = vec![Series::Heatmap {
            values: vec![1.0],
            cols: 1,
            rows: 1,
            ramp: scan_kit_core::index("gray"),
            color: [1.0; 4],
            lo: 0.0,
            hi: 1.0,
        }];
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [0.9, 0.9, 0.9, 1.0]);
        let layout = plot.layout(256, 256);
        let frame = plot.paint_cpu(256, 256, &layout);
        let rect = layout[0].plot;
        let x = (rect.x + rect.w * 0.5) as u32;
        let y = (rect.y + rect.h * 0.5) as u32;
        let pixel = (y * 256 + x) as usize * 4;
        assert_eq!(&frame[pixel..pixel + 3], &[255, 255, 255]);
    }

    #[test]
    fn a_reload_keeps_the_zoomed_window_when_the_axes_match() {
        let scene = line_scene();
        let mut first = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        first.zoom(0, 5.0, 5.0, 2.0);
        let zoomed = first.cameras[0];
        let mut second = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        second.adopt_view(&first);
        assert_eq!(second.cameras[0], zoomed);

        let mut nudged = line_scene();
        nudged.panels[0].xmax = 12.0;
        let mut kept = Plot::new(&nudged, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        kept.adopt_view(&first);
        assert_eq!(kept.cameras[0], zoomed);

        let mut shifted = line_scene();
        shifted.panels[0].xmax = 40.0;
        let mut third = Plot::new(&shifted, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        third.adopt_view(&first);
        assert_eq!(third.cameras[0], third.home[0]);

        let mut relabeled = line_scene();
        relabeled.panels[0].y_label = "IC1 (nA)".into();
        let mut renamed = Plot::new(&relabeled, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        renamed.adopt_view(&first);
        assert_eq!(renamed.cameras[0], renamed.home[0]);

        let mut extra = line_scene();
        extra.panels.push(extra.panels[0].clone());
        let mut added = Plot::new(&extra, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        added.adopt_view(&first);
        assert_eq!(added.cameras[0], zoomed);
        assert_eq!(added.cameras[1], added.home[1]);

        let plain = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let mut grown = line_scene();
        grown.panels[0].xmax = 18.0;
        grown.panels[0].ymax = 18.0;
        let mut refit = Plot::new(&grown, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        refit.adopt_view(&plain);
        assert_eq!(refit.cameras[0], refit.home[0]);
        assert!(refit.cameras[0].xmax > plain.cameras[0].xmax);
    }

    // [req:SK-SFTW-043]
    #[test]
    fn sk_req_009_plot_shader_compiles_and_draws_a_line() {
        compile_plot_shader().unwrap();
        let frame = render_plot(
            &line_scene(),
            80,
            60,
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        )
        .unwrap();
        assert_eq!(frame.len(), 80 * 60 * 4);
        let red = frame.chunks(4).any(|pixel| pixel[0] > 200 && pixel[1] < 40);
        assert!(red, "the polyline should paint a red pixel");
    }

    #[test]
    fn camera_change_keeps_mark_buffers_and_aligns_grid() {
        compile_plot_shader().unwrap();
        let scene = PlotScene {
            title: "grid".into(),
            panels: vec![Panel {
                title: String::new(),
                y_label: String::new(),
                x_label: String::new(),
                xmin: 0.0,
                xmax: 10.0,
                ymin: 0.0,
                ymax: 10.0,
                series: vec![Series::Polyline {
                    xs: vec![4.0, 4.0],
                    ys: vec![4.0, 6.0],
                    color: [1.0, 0.0, 0.0, 1.0],
                    thickness: 3.0,
                }],
                x_labels: Vec::new(),
                equal: false,
                orbit: false,
                zmin: 0.0,
                zmax: 1.0,
                z_label: String::new(),
            }],
            controls: Vec::new(),
            table: None,
            columns: 0,
            column_weights: Vec::new(),
            row_weights: Vec::new(),
            side: 0,
            row_splits: Vec::new(),
            volume: scan_kit_core::VolumeMark::default(),
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        let first = plot.draw(180, 140, &PlotInput::default()).unwrap();
        if crate::native_gpu().is_err() {
            return;
        }
        let uploads = plot.mark_uploads();
        plot.zoom(0, 5.0, 5.0, 2.0);
        let frame = plot.draw(180, 140, &PlotInput::default()).unwrap();
        assert_eq!(plot.mark_uploads(), uploads);
        assert_eq!(first.rgba.len(), frame.rgba.len());
        let grid = plot.project_data(0, 4.0, 3.0, 180, 140);
        let sample = plot.project_data(0, 4.0, 5.0, 180, 140);
        assert!(
            near(&frame.rgba, 180, 140, grid, |pixel| pixel[1] > 40
                && pixel[0] < 40),
            "grid pixel {grid:?}"
        );
        assert!(
            near(&frame.rgba, 180, 140, sample, |pixel| pixel[0] > 150),
            "sample pixel {sample:?}"
        );
    }

    fn time_panel(x_label: &str, xmin: f32, xmax: f32, xs: Vec<f32>, ys: Vec<f32>) -> Panel {
        Panel {
            title: String::new(),
            y_label: String::new(),
            x_label: x_label.into(),
            xmin,
            xmax,
            ymin: 0.0,
            ymax: 10.0,
            series: vec![Series::Polyline {
                xs,
                ys,
                color: [1.0, 0.0, 0.0, 1.0],
                thickness: 2.0,
            }],
            x_labels: Vec::new(),
            equal: false,
            orbit: false,
            zmin: 0.0,
            zmax: 1.0,
            z_label: String::new(),
        }
    }

    #[test]
    fn follow_time_slides_time_panels_and_leaves_the_rest() {
        let scene = PlotScene {
            title: "replay".into(),
            panels: vec![
                time_panel(
                    "",
                    0.0,
                    10.0,
                    vec![0.0, 1.0, 2.0, 3.0],
                    vec![1.0, 1.0, 100.0, 1.0],
                ),
                time_panel("Hz", 1.0, 500.0, vec![10.0, 20.0], vec![0.0, 1.0]),
                time_panel("mm", 2.0, 8.0, vec![2.0, 4.0], vec![3.0, 4.0]),
            ],
            controls: Vec::new(),
            table: None,
            columns: 2,
            column_weights: vec![3.0, 1.4],
            row_weights: Vec::new(),
            side: 1,
            row_splits: Vec::new(),
            volume: scan_kit_core::VolumeMark::default(),
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let lines = plot.marks.lines.len();
        let spectrum = plot.cameras[1];
        let side = plot.cameras[2];
        plot.follow_time(true, 0.0, 1.5, true);
        let time = plot.cameras[0];
        assert!(time.xmin >= 0.0 && time.xmin < 0.01, "{}", time.xmin);
        assert!((time.xmax - 1.02).abs() < 1.0e-4, "{}", time.xmax);
        assert!(
            time.ymax < 2.0,
            "the spike outside the window stays offscreen {}",
            time.ymax
        );
        assert_eq!(plot.cameras[1], spectrum);
        assert_eq!(plot.cameras[2], side);
        assert_eq!(plot.marks.lines.len(), lines);
        plot.zoom(0, 0.5, 1.0, 2.0);
        let zoomed = plot.cameras[0];
        plot.follow_time(true, 2.0, 3.0, false);
        assert_eq!(plot.cameras[0], zoomed);
        plot.follow_time(false, 0.0, 0.0, true);
        assert!(plot.cameras[0].xmax > 3.0, "{}", plot.cameras[0].xmax);
        assert!(plot.cameras[0].ymax > 50.0, "{}", plot.cameras[0].ymax);
        assert_eq!(plot.cameras[1], spectrum);
        assert_eq!(plot.marks.lines.len(), lines);
    }

    #[test]
    fn follow_time_hides_scatter_points_outside_the_playhead() {
        let scene = PlotScene {
            title: "replay".into(),
            panels: vec![
                time_panel(
                    "",
                    0.0,
                    4.0,
                    vec![0.0, 1.0, 2.0, 3.0],
                    vec![1.0, 1.0, 1.0, 1.0],
                ),
                Panel {
                    title: String::new(),
                    y_label: String::new(),
                    x_label: "mm".into(),
                    xmin: -1.0,
                    xmax: 4.0,
                    ymin: -1.0,
                    ymax: 4.0,
                    series: vec![
                        Series::Points {
                            xs: vec![0.0, 2.0],
                            ys: vec![0.0, 0.0],
                            color: [0.1, 0.4, 0.9, 1.0],
                            radius: 4.0,
                            times: vec![0.0, 2.0],
                            zs: Vec::new(),
                        },
                        Series::Points {
                            xs: vec![1.0],
                            ys: vec![1.0],
                            color: [0.9, 0.2, 0.1, 1.0],
                            radius: 4.0,
                            times: Vec::new(),
                            zs: Vec::new(),
                        },
                    ],
                    x_labels: Vec::new(),
                    equal: false,
                    orbit: false,
                    zmin: 0.0,
                    zmax: 1.0,
                    z_label: String::new(),
                },
            ],
            controls: Vec::new(),
            table: None,
            columns: 2,
            column_weights: vec![3.0, 1.4],
            row_weights: Vec::new(),
            side: 1,
            row_splits: Vec::new(),
            volume: scan_kit_core::VolumeMark::default(),
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        plot.apply(320, 180, &PlotInput::default());
        let at = |plot: &Plot, x: f32, y: f32| {
            let px = plot.project_data(1, x, y, 320, 180);
            plot.hover(px[0], px[1]).3
        };
        plot.follow_time(true, 0.0, 0.5, true);
        assert_eq!(at(&plot, 0.0, 0.0), Some(1));
        assert_eq!(at(&plot, 2.0, 0.0), None);
        assert_eq!(at(&plot, 1.0, 1.0), Some(2), "a point without a time stays");
        plot.follow_time(true, 1.5, 2.5, true);
        assert_eq!(at(&plot, 0.0, 0.0), None);
        assert_eq!(at(&plot, 2.0, 0.0), Some(1));
        plot.follow_time(false, 0.0, 0.0, true);
        assert_eq!(at(&plot, 0.0, 0.0), Some(1));
        assert_eq!(at(&plot, 2.0, 0.0), Some(1));
        let draws = visible_draws(
            &plot.marks.points,
            0,
            plot.marks.points.len() as u32,
            &plot.marks.panels[1].point_runs,
            Some((1.5, 2.5)),
        );
        assert_eq!(draws, vec![(1, 1), (2, 1)]);
    }

    #[test]
    fn a_stale_draw_range_is_clamped_to_the_point_buffer() {
        let points: Vec<PointRec> = (0..4)
            .map(|i| PointRec {
                p: [i as f32, 0.0, 0.0],
                radius: 1.0,
                color: [0.0; 4],
                id: i as u32,
                time: 0.0,
            })
            .collect();
        // An unadopted reuse payload can carry ranges past the buffer —
        // clamp like the line draws instead of tripping vertex validation.
        assert_eq!(visible_draws(&points, 2, 10, &[], None), vec![(2, 2)]);
        assert!(visible_draws(&points, 9, 4, &[], None).is_empty());
        let runs = vec![PointRun {
            start: 3,
            count: 6,
            timed: false,
            source: false,
        }];
        assert_eq!(visible_draws(&points, 0, 0, &runs, None), vec![(3, 1)]);
    }

    #[test]
    fn follow_time_counts_the_visible_density_without_replacing_points() {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut times = Vec::new();
        for _ in 0..4 {
            xs.push(0.25);
            ys.push(0.25);
            times.push(0.0);
            xs.push(1.25);
            ys.push(1.25);
            times.push(2.0);
        }
        let scene = PlotScene {
            title: "density".into(),
            panels: vec![Panel {
                title: String::new(),
                y_label: String::new(),
                x_label: "x".into(),
                xmin: 0.0,
                xmax: 2.0,
                ymin: 0.0,
                ymax: 2.0,
                series: vec![
                    Series::Heatmap {
                        values: vec![0.0; 4],
                        cols: 2,
                        rows: 2,
                        ramp: 0,
                        color: [1.0, 1.0, 1.0, 1.0],
                        lo: 0.0,
                        hi: 0.0,
                    },
                    Series::Points {
                        xs: vec![0.5],
                        ys: vec![0.5],
                        color: [0.1, 0.4, 0.9, 1.0],
                        radius: 4.0,
                        times: Vec::new(),
                        zs: Vec::new(),
                    },
                    Series::Cloud {
                        xs,
                        ys,
                        times,
                        x0: 0.0,
                        x1: 2.0,
                        y0: 0.0,
                        y1: 2.0,
                        style: CloudStyle::Density,
                        cutoff: 0.0,
                    },
                ],
                x_labels: Vec::new(),
                equal: false,
                orbit: false,
                zmin: 0.0,
                zmax: 1.0,
                z_label: String::new(),
            }],
            controls: Vec::new(),
            table: None,
            columns: 1,
            column_weights: Vec::new(),
            row_weights: Vec::new(),
            side: 0,
            row_splits: Vec::new(),
            volume: scan_kit_core::VolumeMark::default(),
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let points = plot.marks.points.clone();
        let runs = plot.marks.panels[0].point_runs.clone();
        let full = plot.marks.heatmaps.clone();
        let source = runs.iter().find(|run| run.source).expect("timed cloud");
        plot.follow_time(true, 0.0, 0.5, true);
        assert_ne!(plot.marks.heatmaps, full);
        assert_eq!(plot.marks.points, points);
        assert_eq!(plot.marks.panels[0].point_runs, runs);
        let draws = visible_draws(
            &plot.marks.points,
            plot.marks.panels[0].point_start,
            plot.marks.panels[0].point_count,
            &plot.marks.panels[0].point_runs,
            Some((0.0, 0.5)),
        );
        assert!(draws.iter().all(|(start, count)| {
            *start >= source.start + source.count || *start + *count <= source.start
        }));
        plot.follow_time(false, 0.0, 0.0, true);
        assert_eq!(plot.marks.heatmaps, full);
        assert_eq!(plot.marks.points, points);
    }

    #[test]
    fn an_untimed_cloud_survives_a_playhead_move() {
        // A cloud with no times used to claim timed:true — the first
        // playhead move partitioned its NaN times to zero and rebinned the
        // density texture to ramp-minimum.
        let xs = vec![0.25, 1.25, 1.75, 0.5];
        let ys = vec![0.25, 1.25, 0.75, 1.5];
        let scene = PlotScene {
            title: "density".into(),
            panels: vec![Panel {
                title: String::new(),
                y_label: String::new(),
                x_label: "x".into(),
                xmin: 0.0,
                xmax: 2.0,
                ymin: 0.0,
                ymax: 2.0,
                series: vec![
                    Series::Heatmap {
                        values: vec![0.0; 4],
                        cols: 2,
                        rows: 2,
                        ramp: 0,
                        color: [1.0, 1.0, 1.0, 1.0],
                        lo: 0.0,
                        hi: 0.0,
                    },
                    Series::Cloud {
                        xs,
                        ys,
                        times: Vec::new(),
                        x0: 0.0,
                        x1: 2.0,
                        y0: 0.0,
                        y1: 2.0,
                        style: CloudStyle::Density,
                        cutoff: 0.0,
                    },
                ],
                x_labels: Vec::new(),
                equal: false,
                orbit: false,
                zmin: 0.0,
                zmax: 1.0,
                z_label: String::new(),
            }],
            controls: Vec::new(),
            table: None,
            columns: 1,
            column_weights: Vec::new(),
            row_weights: Vec::new(),
            side: 0,
            row_splits: Vec::new(),
            volume: scan_kit_core::VolumeMark::default(),
        };
        let mut plot = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        let source = plot.marks.panels[0]
            .point_runs
            .iter()
            .find(|run| run.source)
            .expect("cloud source run");
        assert!(!source.timed);
        let initial = plot.marks.heatmaps.clone();
        plot.follow_time(true, 0.0, 0.5, true);
        assert_eq!(plot.marks.heatmaps, initial);
    }

    #[test]
    fn follow_time_draws_the_time_trace_inside_the_playhead() {
        let scene = PlotScene {
            title: "replay".into(),
            panels: vec![
                Panel {
                    title: String::new(),
                    y_label: String::new(),
                    x_label: String::new(),
                    xmin: 0.0,
                    xmax: 4.0,
                    ymin: 0.0,
                    ymax: 10.0,
                    series: vec![
                        Series::Polyline {
                            xs: vec![0.0, 1.0, 2.0, 3.0],
                            ys: vec![1.0, 1.0, 1.0, 1.0],
                            color: [1.0, 0.0, 0.0, 1.0],
                            thickness: 2.0,
                        },
                        Series::Guide {
                            xs: vec![10.0, 12.0],
                            ys: vec![5.0, 5.0],
                            color: [0.4, 0.4, 0.4, 1.0],
                            thickness: 1.0,
                        },
                    ],
                    x_labels: Vec::new(),
                    equal: false,
                    orbit: false,
                    zmin: 0.0,
                    zmax: 1.0,
                    z_label: String::new(),
                },
                time_panel("Hz", 1.0, 500.0, vec![10.0, 20.0], vec![0.0, 1.0]),
            ],
            controls: Vec::new(),
            table: None,
            columns: 2,
            column_weights: Vec::new(),
            row_weights: Vec::new(),
            side: 0,
            row_splits: Vec::new(),
            volume: scan_kit_core::VolumeMark::default(),
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(plot.marks.lines.len(), 5);
        let runs = &plot.marks.panels[0].line_runs;
        assert!(runs[0].monotonic);
        assert!(!runs[1].monotonic);
        plot.follow_time(true, 0.5, 1.5, true);
        assert_eq!(
            plot.line_draw_ranges(),
            vec![vec![(0, 2), (3, 1)], vec![(4, 1)]]
        );
        plot.follow_time(true, 0.0, 4.0, true);
        assert_eq!(
            plot.line_draw_ranges(),
            vec![vec![(0, 3), (3, 1)], vec![(4, 1)]]
        );
        plot.follow_time(false, 0.0, 0.0, true);
        assert_eq!(plot.line_draw_ranges(), vec![vec![(0, 4)], vec![(4, 1)]]);
    }

    // [req:SK-SFTW-043]
    #[test]
    fn gpu_and_cpu_pictures_agree() {
        let Ok(gpu) = crate::native_gpu() else {
            eprintln!("skipping: no usable GPU adapter");
            return;
        };
        let mut scene = line_scene();
        scene.panels[0].series.extend([
            Series::Points {
                xs: vec![2.0, 7.0],
                ys: vec![3.0, 8.0],
                color: [0.0, 0.0, 1.0, 1.0],
                radius: 5.0,
                times: Vec::new(),
                zs: Vec::new(),
            },
            Series::Bars {
                edges: vec![1.0, 3.0, 5.0],
                counts: vec![2.0, 4.0],
                color: [0.0, 0.8, 0.0, 0.8],
            },
        ]);
        scene.panels.push(Panel {
            title: "heat".into(),
            y_label: String::new(),
            x_label: String::new(),
            xmin: 0.0,
            xmax: 1.0,
            ymin: 0.0,
            ymax: 1.0,
            series: vec![Series::heatmap((0..64).map(|v| v as f32).collect(), 8, 8)],
            x_labels: Vec::new(),
            equal: false,
            orbit: false,
            zmin: 0.0,
            zmax: 1.0,
            z_label: String::new(),
        });
        let (width, height) = (320, 160);
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        plot.apply(width, height, &PlotInput::default());
        let on_gpu = plot.paint_offscreen(gpu, width, height).unwrap();
        let layout = plot.layout(width, height);
        let on_cpu = plot.paint_cpu(width, height, &layout);
        // Edges rasterize up to a pixel apart, so a pixel may match any 3x3 neighbor.
        let pixel = |frame: &[u8], x: i64, y: i64| {
            let x = x.clamp(0, i64::from(width) - 1) as usize;
            let y = y.clamp(0, i64::from(height) - 1) as usize;
            let index = (y * width as usize + x) * 4;
            [frame[index], frame[index + 1], frame[index + 2]]
        };
        let mut differ = 0;
        for y in 0..i64::from(height) {
            for x in 0..i64::from(width) {
                let want = pixel(&on_gpu, x, y);
                let matched = (-1..=1).any(|dy| {
                    (-1..=1).any(|dx| {
                        let got = pixel(&on_cpu, x + dx, y + dy);
                        want.iter().zip(got).all(|(a, b)| a.abs_diff(b) <= 96)
                    })
                });
                differ += usize::from(!matched);
            }
        }
        let share = differ as f32 / (width * height) as f32;
        assert!(share < 0.001, "{:.2}% of pixels differ", share * 100.0);
    }

    #[test]
    fn cpu_glyph_blit_samples_the_atlas_bilinearly() {
        // fs_text filters mark_tex Linear at the uv interpolated across the
        // quad; the CPU blit must blend the same four texels per pixel or
        // glyph edges snap to texel centers and land a pixel off.
        let font = atlas();
        let (stamps, _) = text::layout("A");
        let stamp = stamps[0];
        let glyph = GlyphRec {
            anchor: [40.0, 30.0, 0.0, 0.0],
            offset: [0.3, -0.2],
            size: [stamp.w, stamp.h],
            uv: stamp.uv,
            color: [1.0, 1.0, 1.0, 1.0],
        };
        let (width, height) = (96u32, 64u32);
        let mut frame = vec![0u8; (width * height * 4) as usize];
        blit_glyph(&mut frame, width, height, &[0.0f32; 16], &glyph);
        // Independent reference: the same bilinear fetch at each pixel
        // center, onto the black background.
        let texel = |x: u32, y: u32| font.pixels[(y * font.size + x) as usize] as f32 / 255.0;
        let sample = |u: f32, v: f32| {
            let fx = (u * font.size as f32 - 0.5).clamp(0.0, font.size as f32 - 1.0);
            let fy = (v * font.size as f32 - 0.5).clamp(0.0, font.size as f32 - 1.0);
            let x0 = fx as u32;
            let y0 = fy as u32;
            let x1 = (x0 + 1).min(font.size - 1);
            let y1 = (y0 + 1).min(font.size - 1);
            let tx = fx - x0 as f32;
            let ty = fy - y0 as f32;
            let top = texel(x0, y0) + (texel(x1, y0) - texel(x0, y0)) * tx;
            let bottom = texel(x0, y1) + (texel(x1, y1) - texel(x0, y1)) * tx;
            top + (bottom - top) * ty
        };
        // Screen anchor with no turn: base = anchor + offset.
        let base = [40.3, 29.8];
        let mut covered = 0usize;
        for y in 0..height {
            for x in 0..width {
                let fx = (x as f32 + 0.5 - base[0]) / stamp.w;
                let fy = (y as f32 + 0.5 - base[1]) / stamp.h;
                let expected = if (0.0..=1.0).contains(&fx) && (0.0..=1.0).contains(&fy) {
                    covered += 1;
                    let u = stamp.uv[0] + fx * (stamp.uv[2] - stamp.uv[0]);
                    let v = stamp.uv[1] + fy * (stamp.uv[3] - stamp.uv[1]);
                    sample(u, v) * 255.0
                } else {
                    0.0
                };
                let got = frame[((y * width + x) * 4) as usize] as f32;
                assert!(
                    (got - expected).abs() <= 2.0,
                    "pixel ({x}, {y}): got {got}, want {expected}"
                );
            }
        }
        assert!(covered > 30, "glyph covered {covered} pixels");
    }

    #[test]
    fn the_ground_quad_does_not_swallow_the_hover() {
        let mut scene = line_scene();
        scene.panels.truncate(1);
        scene.panels[0].title = "Axial".into();
        scene.panels[0].equal = false;
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = 2.0;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = 2.0;
        scene.panels[0].series = vec![Series::Heatmap {
            values: vec![0.0; 4],
            cols: 2,
            rows: 2,
            ramp: 0,
            color: [1.0; 4],
            lo: 0.0,
            hi: 1.0,
        }];
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0, 0.0, 0.0, 0.0],
            shape: [2, 2, 1],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        plot.apply(200, 160, &PlotInput::default());
        let center = plot.project_data(0, 1.0, 1.0, 200, 160);
        assert_eq!(
            plot.hover(center[0], center[1]).3,
            Some(0),
            "the slice heatmap under the crosshair ground quad"
        );
    }

    // [req:SK-SFTW-043]
    #[test]
    fn hover_picks_the_topmost_series_without_a_gpu_readback() {
        let mut scene = line_scene();
        scene.panels[0].series.push(Series::Points {
            xs: vec![2.0],
            ys: vec![5.0],
            color: [0.0, 0.0, 1.0, 1.0],
            radius: 6.0,
            times: Vec::new(),
            zs: Vec::new(),
        });
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        plot.apply(200, 160, &PlotInput::default());
        let on_point = plot.project_data(0, 2.0, 5.0, 200, 160);
        assert_eq!(
            plot.hover(on_point[0], on_point[1]).3,
            Some(1),
            "the point draws over the line"
        );
        let on_line = plot.project_data(0, 8.0, 5.0, 200, 160);
        let hover = plot.hover(on_line[0], on_line[1]);
        assert!(hover.0);
        assert!(
            (hover.1 - 8.0).abs() < 0.2,
            "data x under the cursor {}",
            hover.1
        );
        assert_eq!(hover.3, Some(0));
        let empty = plot.project_data(0, 8.0, 9.0, 200, 160);
        assert_eq!(plot.hover(empty[0], empty[1]).3, None);
    }

    #[test]
    fn scatter_samples_in_one_cell_upload_once() {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for index in 0..400 {
            xs.push(1.0 + index as f32 * 1.0e-6);
            ys.push(1.0);
        }
        xs.push(8.0);
        ys.push(8.0);
        let marks = build_marks(&[Panel {
            title: String::new(),
            y_label: String::new(),
            x_label: String::new(),
            xmin: 0.0,
            xmax: 10.0,
            ymin: 0.0,
            ymax: 10.0,
            series: vec![Series::Points {
                xs,
                ys,
                color: [0.1, 0.2, 0.8, 1.0],
                radius: 2.0,
                times: Vec::new(),
                zs: Vec::new(),
            }],
            x_labels: Vec::new(),
            equal: true,
            orbit: false,
            zmin: 0.0,
            zmax: 1.0,
            z_label: String::new(),
        }]);
        assert_eq!(marks.points.len(), 2);
        assert!((marks.points[0].p[0] - 1.0).abs() < 1.0e-4);
        assert!((marks.points[1].p[0] - 8.0).abs() < 1.0e-4);
    }

    #[test]
    fn every_panel_frame_is_one_crisp_pixel() {
        let mut horizontal = [10.2, 4.0];
        let mut horizontal_end = [80.0, 4.0];
        snap_hairline(&mut horizontal, &mut horizontal_end);
        assert_eq!(horizontal[1], 4.5);
        assert_eq!(horizontal_end[1], 4.5);
        let mut vertical = [3.2, 1.0];
        let mut vertical_end = [3.2, 40.0];
        snap_hairline(&mut vertical, &mut vertical_end);
        assert_eq!(vertical[0], 3.5);
        let mut diagonal = [0.0, 0.0];
        let mut diagonal_end = [10.0, 8.0];
        snap_hairline(&mut diagonal, &mut diagonal_end);
        assert_eq!(
            [diagonal[0], diagonal[1], diagonal_end[0], diagonal_end[1]],
            [0.0, 0.0, 10.0, 8.0]
        );

        let mut scene = line_scene();
        scene.panels.push(Panel {
            title: String::new(),
            y_label: "Probability (%)".into(),
            x_label: String::new(),
            xmin: 0.0,
            xmax: 10.0,
            ymin: 0.0,
            ymax: 10.0,
            series: Vec::new(),
            x_labels: Vec::new(),
            equal: false,
            orbit: false,
            zmin: 0.0,
            zmax: 1.0,
            z_label: String::new(),
        });
        scene.columns = 2;
        scene.column_weights = vec![8.0, 1.65];
        let mut plot = Plot::new(&scene, [0.05, 0.05, 0.05, 1.0], [0.9, 0.9, 0.9, 1.0]);
        let (width, height) = (640, 360);
        let layout = plot.layout(width, height);
        let frame = plot.paint_cpu(width, height, &layout);
        let luma = |x: u32, y: u32| {
            let index = ((y * width + x) * 4) as usize;
            frame[index].max(frame[index + 1]).max(frame[index + 2])
        };
        for cell in &layout {
            let plot = cell.plot;
            assert_eq!(plot.x.fract(), 0.0);
            assert_eq!(plot.y.fract(), 0.0);
            assert_eq!(plot.w.fract(), 0.0);
            assert_eq!(plot.h.fract(), 0.0);
            let x0 = plot.x as u32;
            let y0 = plot.y as u32;
            let x1 = x0 + plot.w as u32 - 1;
            let y1 = y0 + plot.h as u32 - 1;
            let column = (x0 + 2..x1)
                .find(|x| luma(*x, y0 + 3) < 30)
                .expect("a column clear of the grid");
            let row = (y0 + 2..y1)
                .find(|y| luma(x0 + 3, *y) < 30)
                .expect("a row clear of the grid");
            for (edge, inward) in [
                ((column, y0), (column, y0 + 1)),
                ((column, y1), (column, y1 - 1)),
                ((x0, row), (x0 + 1, row)),
                ((x1, row), (x1 - 1, row)),
            ] {
                let on = luma(edge.0, edge.1);
                let inside = luma(inward.0, inward.1);
                assert!(on > 60, "missing frame pixel {edge:?} luma {on}");
                assert!(
                    on > inside + 30,
                    "frame at {edge:?} bled inward ({on} vs {inside})"
                );
            }
        }
    }

    #[test]
    fn y_tick_ink_sits_on_its_gridline_and_the_name_runs_up_the_axis() {
        let panel = Panel {
            title: "IC1 X".into(),
            y_label: "IC1 X (mm)".into(),
            x_label: String::new(),
            xmin: 0.0,
            xmax: 10.0,
            ymin: -10.0,
            ymax: 10.0,
            series: Vec::new(),
            x_labels: Vec::new(),
            equal: false,
            orbit: false,
            zmin: 0.0,
            zmax: 1.0,
            z_label: String::new(),
        };
        let camera = Camera::new(0.0, 10.0, -10.0, 10.0);
        let cell = Cell {
            cell: PlotRect {
                x: 8.0,
                y: 4.0,
                w: 180.0,
                h: 140.0,
            },
            plot: PlotRect {
                x: 70.0,
                y: 16.0,
                w: 100.0,
                h: 100.0,
            },
            panel: 0,
        };
        let glyphs = labels_for(&panel, &camera, &cell, [1.0, 1.0, 1.0, 1.0], true, None);
        let row: Vec<_> = glyphs
            .iter()
            .filter(|glyph| (glyph.anchor[1]).abs() < 1e-3 && glyph.anchor[3] > 0.5)
            .collect();
        assert!(!row.is_empty(), "a zero tick should be labeled");
        let top = row
            .iter()
            .map(|glyph| glyph.offset[1])
            .fold(f32::MAX, f32::min);
        let bottom = row
            .iter()
            .map(|glyph| glyph.offset[1] + glyph.size[1])
            .fold(f32::MIN, f32::max);
        let mid = 0.5 * (top + bottom);
        assert!(mid.abs() < 0.51, "tick label center {mid}");
        let turned: Vec<_> = glyphs
            .iter()
            .filter(|glyph| glyph.anchor[2] > 0.5 && glyph.anchor[3] < 0.5)
            .collect();
        assert!(!turned.is_empty(), "the y label should be rotated");
        let name_y = cell.plot.y + cell.plot.h * 0.5;
        assert!((turned[0].anchor[1] - name_y).abs() < 0.01);
        let name_x = cell.cell.x + axis_name_width(&panel.y_label) * 0.5;
        assert!(turned
            .iter()
            .all(|glyph| (glyph.anchor[0] - name_x).abs() < 0.01));
    }

    #[test]
    fn x_axis_name_sits_under_the_ticks() {
        let mut panel = Panel {
            title: String::new(),
            y_label: "Y (mm)".into(),
            x_label: "X (mm)".into(),
            xmin: 0.0,
            xmax: 10.0,
            ymin: 0.0,
            ymax: 10.0,
            series: Vec::new(),
            x_labels: Vec::new(),
            equal: false,
            orbit: false,
            zmin: 0.0,
            zmax: 1.0,
            z_label: String::new(),
        };
        let camera = Camera::new(0.0, 10.0, 0.0, 10.0);
        let cell = Cell {
            cell: PlotRect {
                x: 8.0,
                y: 4.0,
                w: 180.0,
                h: 140.0,
            },
            plot: PlotRect {
                x: 70.0,
                y: 16.0,
                w: 100.0,
                h: 100.0,
            },
            panel: 0,
        };
        let glyphs = labels_for(&panel, &camera, &cell, [1.0, 1.0, 1.0, 1.0], true, None);
        let center = cell.plot.x + cell.plot.w * 0.5;
        let named: Vec<_> = glyphs
            .iter()
            .filter(|glyph| {
                glyph.anchor[2] < 0.5
                    && glyph.anchor[3] < 0.5
                    && (glyph.anchor[0] - center).abs() < 0.01
            })
            .collect();
        assert!(!named.is_empty(), "the x label should be centered");
        assert!((named[0].anchor[1] - x_axis_name_y(&cell.plot)).abs() < 0.01);
        assert!(named[0].anchor[1] > cell.plot.y + cell.plot.h + atlas().line_height);

        let mut scene = line_scene();
        let bare = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]).layout(200, 160);
        panel.series = scene.panels[0].series.clone();
        scene.panels[0] = panel;
        let named_layout =
            Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]).layout(200, 160);
        assert!(
            named_layout[0].plot.h + 8.0 < bare[0].plot.h,
            "x label should take a line under the ticks"
        );
    }

    #[test]
    fn grid_stays_behind_filled_data_and_a_triangle_hits_its_interior() {
        let mut scene = line_scene();
        scene.panels[0].series = vec![
            Series::Rects {
                x: vec![0.0],
                y: vec![0.0],
                w: vec![10.0],
                h: vec![10.0],
                color: [1.0, 0.0, 0.0, 1.0],
            },
            Series::Triangles {
                xs: vec![1.0, 9.0, 5.0],
                ys: vec![1.0, 1.0, 9.0],
                color: [0.0, 0.0, 1.0, 1.0],
            },
        ];
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        let frame = plot.draw(180, 140, &PlotInput::default()).unwrap();
        let covered = plot.project_data(0, 2.0, 8.0, 180, 140);
        assert!(
            near(&frame.rgba, 180, 140, covered, |pixel| pixel[0] > 150
                && pixel[1] < 40),
            "filled data should cover the grid {covered:?}"
        );
        let inside = plot.project_data(0, 5.0, 3.0, 180, 140);
        assert_eq!(plot.hover(inside[0], inside[1]).3, Some(1));
        let outside = plot.project_data(0, 1.0, 8.0, 180, 140);
        assert_ne!(plot.hover(outside[0], outside[1]).3, Some(1));
    }

    #[test]
    fn shared_edge_belongs_to_one_triangle() {
        let left = [[0.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let right = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]];
        let owns = |p, tri: [[f32; 2]; 3]| owns_pixel_px(p, tri[0], tri[1], tri[2]);
        assert!(owns([1.5, 7.5], left));
        assert!(!owns([1.5, 7.5], right));
        assert!(owns([7.5, 1.5], right));
        assert!(!owns([7.5, 1.5], left));
        let seam = [5.0, 5.0];
        assert_eq!(
            usize::from(owns(seam, left)) + usize::from(owns(seam, right)),
            1,
            "the diagonal is drawn by one triangle"
        );
    }

    #[test]
    fn a_seam_pixel_reports_the_triangle_that_painted_it() {
        let mut scene = line_scene();
        scene.panels[0].series = vec![
            Series::Triangles {
                xs: vec![0.0, 10.0, 0.0],
                ys: vec![0.0, 10.0, 10.0],
                color: [1.0, 0.0, 0.0, 1.0],
            },
            Series::Triangles {
                xs: vec![0.0, 10.0, 10.0],
                ys: vec![0.0, 0.0, 10.0],
                color: [0.0, 0.0, 1.0, 1.0],
            },
        ];
        let (width, height) = (180, 140);
        let mut plot = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        plot.apply(width, height, &PlotInput::default());
        let left_id = {
            let p = plot.project_data(0, 2.0, 7.0, width, height);
            plot.hover(p[0], p[1]).3.expect("left interior")
        };
        let right_id = {
            let p = plot.project_data(0, 7.0, 2.0, width, height);
            plot.hover(p[0], p[1]).3.expect("right interior")
        };
        assert_ne!(left_id, right_id);
        // The shared diagonal projects exactly onto its rasterized edge — the
        // series that owns it under the top-left rule is the only valid hit.
        let v = |x: f32, y: f32| plot.project_data(0, x, y, width, height);
        // f32 rounding can push an independently-projected midpoint a hair off
        // the edge — average the projected endpoints so the pixel sits on it.
        let (e0, e1) = (v(0.0, 0.0), v(10.0, 10.0));
        let seam = [(e0[0] + e1[0]) * 0.5, (e0[1] + e1[1]) * 0.5];
        let left = owns_pixel_px(seam, v(0.0, 0.0), v(10.0, 10.0), v(0.0, 10.0));
        let right = owns_pixel_px(seam, v(0.0, 0.0), v(10.0, 0.0), v(10.0, 10.0));
        assert_ne!(left, right, "the rasterizer assigns the seam once");
        assert_eq!(
            plot.hover(seam[0], seam[1]).3,
            Some(if left { left_id } else { right_id })
        );
    }

    #[test]
    fn a_draw_range_past_the_line_buffer_still_hovers_the_painted_tail() {
        let mut scene = line_scene();
        scene.panels[0].series = vec![Series::Polyline {
            xs: vec![1.0, 9.0, 9.0],
            ys: vec![5.0, 5.0, 1.0],
            color: [1.0; 4],
            thickness: 1.5,
        }];
        let (width, height) = (180, 140);
        let mut plot = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        plot.apply(width, height, &PlotInput::default());
        // The unadopted reuse_lines state the GPU draw clamps for: the batch
        // still claims two segments while the buffer holds one.
        assert_eq!(plot.marks.lines.len(), 2);
        plot.marks.lines.truncate(1);
        let on_tail = plot.project_data(0, 5.0, 5.0, width, height);
        assert_eq!(plot.hover(on_tail[0], on_tail[1]).3, Some(0));
    }

    #[test]
    fn a_translucent_solid_stroke_paints_once_without_gaps() {
        let mut scene = line_scene();
        scene.panels[0].series = vec![Series::Polyline {
            xs: vec![1.0, 9.0],
            ys: vec![2.0, 8.0],
            color: [1.0, 0.0, 0.0, 0.4],
            thickness: 3.0,
        }];
        let (width, height) = (180, 140);
        let mut plot = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        plot.apply(width, height, &PlotInput::default());
        let layout = plot.layout(width, height);
        let cpu = plot.paint_cpu(width, height, &layout);
        let a = plot.project_data(0, 1.0, 2.0, width, height);
        let b = plot.project_data(0, 9.0, 8.0, width, height);
        for i in 0..=200 {
            let t = i as f32 / 200.0;
            let x = (a[0] + (b[0] - a[0]) * t).round() as u32;
            let y = (a[1] + (b[1] - a[1]) * t).round() as u32;
            let at = ((y * width + x) * 4) as usize;
            assert!(cpu[at] > 30, "stamp gap on the spine at t={t}");
            // One blend of alpha 0.4 is ~102 — overlapping stamps used to
            // reach ~200, and the alpha channel used to be forced to 255.
            assert!(cpu[at] < 150, "compounded stamp at t={t}: {}", cpu[at]);
            assert!(cpu[at + 3] < 200, "alpha must accumulate: {}", cpu[at + 3]);
        }
    }

    #[test]
    fn a_clipped_dash_keeps_the_full_segment_phase() {
        let mut scene = line_scene();
        scene.panels[0].series.clear();
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = 80.0;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = 24.0;
        let (width, height) = (160u32, 80u32);
        let mut plot = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        plot.apply(width, height, &PlotInput::default());
        // A dash entering from far offscreen — the pattern phases from the
        // true segment start, not from the clip boundary, like fs_line.
        let a_px = plot.project_data(0, -60.0, 12.0, width, height)[0];
        plot.live.push(LiveCloud {
            panel: 0,
            quads: Vec::new(),
            lines: vec![LineRec {
                a: [-60.0, 12.0, 0.0],
                b: [76.0, 12.0, 0.0],
                color: [0.0, 1.0, 0.0, 1.0],
                thickness: 2.0,
                id: 0,
                pattern: LINE_DASH,
                phase: 0.0,
            }],
            dose: false,
            crosshair: false,
        });
        let layout = plot.layout(width, height);
        let frame = plot.paint_cpu(width, height, &layout);
        let b_px = plot.project_data(0, 76.0, 12.0, width, height);
        let y = b_px[1].round() as u32;
        let plot_rect = layout[0].plot;
        let last_x = (b_px[0] - 1.0).min(plot_rect.x + plot_rect.w - 1.0) as u32;
        for x in (plot_rect.x as u32 + 1)..last_x {
            let along = (x as f32 + 0.5) - a_px;
            let coverage = pattern_coverage(0.0, 1.0, along, LINE_DASH);
            let alpha = frame[((y * width + x) * 4 + 3) as usize];
            if coverage > 0.9 {
                assert!(alpha > 64, "dash dropped at x={x} along={along}");
            } else if coverage <= 0.0 {
                assert!(alpha <= 4, "dash painted in a gap at x={x} along={along}");
            }
        }
    }

    #[test]
    fn a_window_does_not_hide_the_untimed_fallback_span() {
        let mut scene = line_scene();
        scene.panels[0].series = vec![Series::Points {
            xs: vec![5.0],
            ys: vec![5.0],
            color: [1.0, 0.0, 0.0, 1.0],
            radius: 4.0,
            times: vec![7.0],
            zs: Vec::new(),
        }];
        let (width, height) = (180, 140);
        let mut plot = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        plot.apply(width, height, &PlotInput::default());
        // A decoded batch with no run records falls back to one untimed span —
        // the GPU draw ignores the window for it and so must the CPU path.
        plot.marks.panels[0].point_runs.clear();
        plot.time_window = Some((100.0, 200.0));
        let layout = plot.layout(width, height);
        let cpu = plot.paint_cpu(width, height, &layout);
        let p = plot.project_data(0, 5.0, 5.0, width, height);
        let (x, y) = (p[0].round() as u32, p[1].round() as u32);
        assert!(cpu[((y * width + x) * 4) as usize] > 200);
        assert_eq!(plot.hover(p[0], p[1]).3, Some(0));
    }

    #[test]
    fn triangle_seam_stays_the_same_color_as_the_fill() {
        let mut scene = line_scene();
        scene.panels[0].series = vec![Series::Triangles {
            xs: vec![0.0, 10.0, 10.0, 0.0, 10.0, 0.0],
            ys: vec![0.0, 0.0, 10.0, 0.0, 10.0, 10.0],
            color: [1.0, 0.0, 0.0, 0.5],
        }];
        let (width, height) = (180, 140);
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        plot.apply(width, height, &PlotInput::default());
        let layout = plot.layout(width, height);
        let cpu = plot.paint_cpu(width, height, &layout);
        assert_fill_is_even(&cpu, width, &layout[0].plot);
        if let Ok(gpu) = crate::native_gpu() {
            let on_gpu = plot.paint_offscreen(gpu, width, height).unwrap();
            assert_fill_is_even(&on_gpu, width, &layout[0].plot);
        }
    }

    fn assert_fill_is_even(frame: &[u8], width: u32, plot: &PlotRect) {
        let mut quiet = 255u8;
        let mut peak = 0u8;
        let x0 = plot.x as u32 + 8;
        let x1 = (plot.x + plot.w) as u32 - 8;
        let y0 = plot.y as u32 + 8;
        let y1 = (plot.y + plot.h) as u32 - 8;
        for y in y0..y1 {
            for x in x0..x1 {
                let red = frame[((y * width + x) * 4) as usize];
                if red > 40 {
                    quiet = quiet.min(red);
                    peak = peak.max(red);
                }
            }
        }
        assert!(quiet > 80 && quiet < 255, "fill red {quiet}");
        assert!(
            peak - quiet < 24,
            "overlapping triangles darkened the fill ({quiet}..={peak})"
        );
    }

    fn near(
        frame: &[u8],
        width: u32,
        height: u32,
        point: [f32; 2],
        pred: impl Fn([u8; 4]) -> bool,
    ) -> bool {
        let x = point[0].round() as i32;
        let y = point[1].round() as i32;
        for dy in -2..=2 {
            for dx in -2..=2 {
                let px = x + dx;
                let py = y + dy;
                if px < 0 || py < 0 || px >= width as i32 || py >= height as i32 {
                    continue;
                }
                let index = ((py as u32 * width + px as u32) * 4) as usize;
                let pixel = [
                    frame[index],
                    frame[index + 1],
                    frame[index + 2],
                    frame[index + 3],
                ];
                if pred(pixel) {
                    return true;
                }
            }
        }
        false
    }

    fn projection_fill(frame: &[u8], width: u32, rect: PlotRect) -> f32 {
        // Skip the 1px plot frame. It would make the measured box the whole cell.
        let x0 = rect.x.floor() as i32 + 2;
        let x1 = (rect.x + rect.w * 0.90).ceil() as i32;
        let y0 = rect.y.floor() as i32 + 2;
        let y1 = (rect.y + rect.h - 2.0).ceil() as i32;
        let mut min_x = i32::MAX;
        let mut max_x = i32::MIN;
        let mut min_y = i32::MAX;
        let mut max_y = i32::MIN;
        let mut lit = 0i32;
        for y in y0..y1 {
            for x in x0..x1 {
                if x < 0 || y < 0 {
                    continue;
                }
                let index = ((y as u32 * width + x as u32) * 4) as usize;
                let Some(px) = frame.get(index..index + 3) else {
                    continue;
                };
                if px[0] as u32 + px[1] as u32 + px[2] as u32 <= 24 {
                    continue;
                }
                lit += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
        if lit == 0 || max_x < min_x || max_y < min_y {
            return 0.0;
        }
        let area = (max_x - min_x + 1) * (max_y - min_y + 1);
        lit as f32 / area as f32
    }

    fn ramp_top_is_in_the_cloud(frame: &[u8], width: u32, rect: PlotRect, top: [u8; 3]) -> bool {
        let (hot, lit, best) = cloud_top(frame, width, rect, top);
        // Turbo's red tip is steep, and a pixel center plus the GPU reconstruction
        // sit a little under the analytic peak ray. A flat field still fails
        // because the lit cloud would not be several times the hot core.
        best <= 80 && lit > hot.max(1) * 4
    }

    fn cloud_top(frame: &[u8], width: u32, rect: PlotRect, top: [u8; 3]) -> (u32, u32, u32) {
        let x0 = rect.x.floor() as i32;
        let x1 = (rect.x + rect.w * 0.90).ceil() as i32;
        let y0 = rect.y.floor() as i32;
        let y1 = (rect.y + rect.h).ceil() as i32;
        let mut hot = 0u32;
        let mut lit = 0u32;
        let mut best = u32::MAX;
        for y in y0..y1 {
            for x in x0..x1 {
                if x < 0 || y < 0 {
                    continue;
                }
                let index = ((y as u32 * width + x as u32) * 4) as usize;
                let Some(px) = frame.get(index..index + 3) else {
                    continue;
                };
                let sum = px[0] as u32 + px[1] as u32 + px[2] as u32;
                if sum < 24 {
                    continue;
                }
                lit += 1;
                let delta = px
                    .iter()
                    .zip(top)
                    .map(|(got, want)| (*got as i32 - want as i32).unsigned_abs())
                    .max()
                    .unwrap_or(255);
                best = best.min(delta);
                if delta <= 12 {
                    hot += 1;
                }
            }
        }
        (hot, lit, best)
    }

    fn dose_values(n: usize, dense: bool) -> Vec<f32> {
        let mut values = vec![0.0; n * n * n];
        if dense {
            for z in 0..n {
                let dz = z as f32 / n as f32;
                let bragg = (-((dz - 0.72) / 0.08).powi(2)).exp();
                for y in 0..n {
                    for x in 0..n {
                        let dx = x as f32 / n as f32 - 0.5;
                        let dy = y as f32 / n as f32 - 0.5;
                        let lateral = (-(dx * dx + dy * dy) / 0.02).exp();
                        values[x + n * (y + n * z)] = bragg * lateral;
                    }
                }
            }
            return values;
        }
        for (sx, sy, sz) in [(0.3f32, 0.4, 0.7), (0.55, 0.5, 0.6), (0.7, 0.35, 0.8)] {
            let cx = (sx * n as f32) as i32;
            let cy = (sy * n as f32) as i32;
            let cz = (sz * n as f32) as i32;
            for dz in -2..=2 {
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let x = cx + dx;
                        let y = cy + dy;
                        let z = cz + dz;
                        if (0..n as i32).contains(&x)
                            && (0..n as i32).contains(&y)
                            && (0..n as i32).contains(&z)
                        {
                            values[x as usize + n * (y as usize + n * z as usize)] = 1.0;
                        }
                    }
                }
            }
        }
        values
    }

    fn dose_scene(n: usize, values: Vec<f32>, mode: u8, filter: u8) -> PlotScene {
        let mut scene = line_scene();
        let panel = scene.panels.remove(0);
        for title in [
            "Axial",
            "3D",
            "Coronal",
            "Sagittal",
            "Depth dose",
            "Lateral profile",
        ] {
            let mut next = panel.clone();
            next.title = title.into();
            next.equal = dose_plane(title).is_some();
            next.xmin = 0.0;
            next.xmax = n as f32;
            next.ymin = 0.0;
            next.ymax = n as f32;
            next.series = if dose_plane(title).is_some() {
                vec![Series::Heatmap {
                    values: vec![0.0; n * n],
                    cols: n as u32,
                    rows: n as u32,
                    ramp: 1,
                    color: [1.0; 4],
                    lo: 0.0,
                    hi: 1.0,
                }]
            } else {
                Vec::new()
            };
            scene.panels.push(next);
        }
        scene.columns = 2;
        scene.row_weights = vec![1.0, 1.0, 1.0];
        scene.row_splits = vec![1.0; 6];
        scene.volume = scan_kit_core::VolumeMark {
            values,
            shape: [n as u32, n as u32, n as u32],
            voxel: 1.0,
            ramp: 1,
            hi: 1.0,
            mode,
            filter,
            ..scan_kit_core::VolumeMark::default()
        };
        scene
    }

    fn gpu_frame_ms(plot: &mut Plot, width: u32, height: u32, frames: u32) -> f32 {
        let gpu = crate::native_gpu().expect("gpu");
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bench"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        for _ in 0..2 {
            let encoder = plot.record(gpu, &view, width, height).unwrap();
            gpu.queue.submit(Some(encoder.finish()));
        }
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let start = std::time::Instant::now();
        for _ in 0..frames {
            let encoder = plot.record(gpu, &view, width, height).unwrap();
            gpu.queue.submit(Some(encoder.finish()));
        }
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        start.elapsed().as_secs_f32() * 1000.0 / frames as f32
    }

    #[test]
    fn nearest_slice_keeps_deposited_voxels_when_the_atlas_is_coarser() {
        let nx = 300usize;
        let ny = 8usize;
        let nz = 64usize;
        let fitted = crate::dose::fit_shape([nx, ny, nz]);
        assert!(
            fitted[0] < nx,
            "this lattice has to overflow the 2048 atlas, got {fitted:?}"
        );
        let mut values = vec![0.0; nx * ny * nz];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if x % 2 == 0 {
                        values[x + nx * (y + ny * z)] = 1.0;
                    }
                }
            }
        }
        let mut scene = line_scene();
        scene.panels[0].title = "Axial".into();
        scene.panels[0].equal = true;
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = nx as f32;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = ny as f32;
        scene.panels[0].series = vec![Series::Heatmap {
            values: vec![0.0],
            cols: 1,
            rows: 1,
            ramp: 1,
            color: [1.0; 4],
            lo: 0.0,
            hi: 1.0,
        }];
        scene.columns = 1;
        scene.volume = scan_kit_core::VolumeMark {
            values,
            shape: [nx as u32, ny as u32, nz as u32],
            voxel: 1.0,
            ramp: 1,
            hi: 1.0,
            filter: 0,
            ..scan_kit_core::VolumeMark::default()
        };
        let Ok(gpu) = crate::native_gpu() else {
            eprintln!("skipping: no usable GPU adapter");
            return;
        };
        let mut plot = Plot::new(&scene, [0.1, 0.1, 0.1, 1.0], [1.0, 1.0, 1.0, 1.0]);
        let width = 960u32;
        let height = 240u32;
        let frame = plot.paint_offscreen(gpu, width, height).unwrap();
        let at = plot.project_data(0, 10.5, 3.5, width, height);
        let y = (at[1].round() as i64).clamp(0, i64::from(height) - 1) as usize;
        let pixel = |x: usize| {
            let index = (y * width as usize + x) * 4;
            [frame[index], frame[index + 1], frame[index + 2]]
        };
        let apart = |a: [u8; 3], b: [u8; 3]| {
            a.iter()
                .zip(b)
                .map(|(left, right)| left.abs_diff(right))
                .max()
                .unwrap_or(0)
        };
        // Turbo ends. A halved atlas keeps only the even samples, so the row is one color.
        let hot = [122u8, 4, 3];
        let cold = [48u8, 18, 59];
        let mut runs = 0u32;
        let mut previous = 2u8;
        for x in 0..width as usize {
            let color = pixel(x);
            let kind = if apart(color, hot) <= 24 {
                1
            } else if apart(color, cold) <= 24 {
                0
            } else {
                2
            };
            if kind < 2 && kind != previous {
                runs += 1;
            }
            if kind < 2 {
                previous = kind;
            }
        }
        let stripes = nx as u32;
        assert!(
            runs > stripes * 3 / 4 && runs < stripes + stripes / 4,
            "nearest should show one stripe per deposited voxel, got {runs} for {stripes}"
        );
    }

    #[test]
    fn a_dose_plane_without_a_heat_quad_still_draws_the_color_ramp() {
        // The ramp bar reads the dose atlas's last row. A dose panel with no
        // tagged slice quad (no Heatmap series) used to skip the ramp quad on
        // the GPU path while the CPU fallback painted it — parity break.
        let mut scene = line_scene();
        scene.panels.truncate(1);
        scene.panels[0].title = "Axial".into();
        scene.panels[0].equal = true;
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = 8.0;
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = 8.0;
        scene.panels[0].series = Vec::new();
        scene.columns = 1;
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0; 64],
            shape: [4, 4, 4],
            voxel: 1.0,
            ramp: 1,
            hi: 1.0,
            ..scan_kit_core::VolumeMark::default()
        };
        let Ok(gpu) = crate::native_gpu() else {
            eprintln!("skipping: no usable GPU adapter");
            return;
        };
        let (width, height) = (320u32, 240u32);
        let mut plot = Plot::new(&scene, [0.1, 0.1, 0.1, 1.0], [1.0, 1.0, 1.0, 1.0]);
        plot.apply(width, height, &PlotInput::default());
        let frame = plot.paint_offscreen(gpu, width, height).unwrap();
        let layout = plot.layout(width, height);
        let scale = color_scale(&plot, &layout[0], 0.0).expect("a dose color axis");
        assert!(
            dose_heat_index(&plot, 0).is_none(),
            "the panel must have no tagged slice quad"
        );
        assert!(plot.dose_atlas.is_some());
        let bar = scale.bar;
        let mut filled = 0usize;
        let mut total = 0usize;
        // Inset past the 1px frame; the ramp fills the whole interior.
        for y in (bar.y + 2.0) as i32..(bar.y + bar.h - 2.0) as i32 {
            for x in (bar.x + 2.0) as i32..(bar.x + bar.w - 2.0) as i32 {
                if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
                    continue;
                }
                total += 1;
                let index = (y as usize * width as usize + x as usize) * 4;
                let pixel = [frame[index], frame[index + 1], frame[index + 2]];
                // The 0.1 background is ~26 per channel; ramp ink is far off it.
                if pixel.iter().any(|channel| channel.abs_diff(26) > 24) {
                    filled += 1;
                }
            }
        }
        assert!(total > 0, "the color bar must land inside the frame");
        assert!(
            filled * 2 > total,
            "the ramp bar should be painted, got {filled}/{total} pixels"
        );
    }

    #[test]
    #[ignore = "timing; cargo test -p scan-kit-plot -- --ignored --nocapture dose_view_frame_times"]
    fn dose_view_frame_times() {
        for (n, dense) in [(96usize, false), (96, true), (160, true)] {
            let values = dose_values(n, dense);
            let kind = if dense { "dense" } else { "sparse" };
            let volume = scan_kit_core::Volume {
                origin: [0.0, 0.0, 0.0],
                shape: [n, n, n],
                spacing: [1.0; 3],
                values: values.clone(),
            };
            let start = std::time::Instant::now();
            let scan = scan_kit_core::scan_volume(&volume);
            eprintln!(
                "prep {n} {kind} scan {:.1} ms",
                start.elapsed().as_secs_f32() * 1000.0
            );
            let _ = scan.line_scale;
            let start = std::time::Instant::now();
            let grid = crate::dose::grid_from(
                values.clone(),
                Vec::new(),
                Vec::new(),
                [n as u32, n as u32, n as u32],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                1,
                0.0,
                1.0,
                1.0,
                1.0,
                0,
                1,
                None,
            )
            .unwrap();
            eprintln!(
                "prep {n} {kind} grid {:.1} ms",
                start.elapsed().as_secs_f32() * 1000.0
            );
            let start = std::time::Instant::now();
            let _ = crate::dose::atlas_bytes(&grid);
            eprintln!(
                "prep {n} {kind} atlas {:.1} ms",
                start.elapsed().as_secs_f32() * 1000.0
            );
            let start = std::time::Instant::now();
            let _ = grid.volume.integrated_slice(0);
            eprintln!(
                "prep {n} {kind} uncached axial {:.1} ms",
                start.elapsed().as_secs_f32() * 1000.0
            );
            let start = std::time::Instant::now();
            for _ in 0..1000 {
                let _ = crate::dose::integral_peak(&grid, 0);
            }
            eprintln!(
                "prep {n} {kind} cached integral x1000 {:.3} ms",
                start.elapsed().as_secs_f32() * 1000.0
            );
        }
        if crate::native_gpu().is_err() {
            eprintln!("no gpu");
            return;
        }
        let width = 1280u32;
        let height = 720u32;
        for (n, dense, mode, filter, label) in [
            (96usize, false, 0u8, 1u8, "sparse integrate linear"),
            (96, true, 0, 1, "dense integrate linear"),
            (96, true, 1, 1, "dense maximum linear"),
            (96, true, 0, 0, "dense integrate nearest"),
            (96, true, 2, 1, "dense transparent linear"),
            (160, true, 0, 1, "160 dense integrate linear"),
            (160, true, 1, 0, "160 dense maximum nearest"),
        ] {
            let scene = dose_scene(n, dose_values(n, dense), mode, filter);
            let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
            let ms = gpu_frame_ms(&mut plot, width, height, 8);
            eprintln!("gpu {width}x{height} {label}: {ms:.2} ms");
        }
        let mut alone = dose_scene(160, dose_values(160, true), 0, 1);
        alone.panels.swap(0, 1);
        alone.panels.truncate(1);
        alone.columns = 1;
        alone.row_weights.clear();
        alone.row_splits.clear();
        let mut plot = Plot::new(&alone, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        for (side_w, side_h) in [(640u32, 480u32), (1280, 960), (1920, 1080)] {
            let ms = gpu_frame_ms(&mut plot, side_w, side_h, 6);
            eprintln!("gpu 3d-only {side_w}x{side_h}: {ms:.2} ms");
        }
    }
    #[test]
    fn axis_ticks_caps_an_astronomical_range() {
        // Payload extents can exceed i32 — the cast saturated and the count
        // wrapped into an unbounded loop.
        let ticks = axis_ticks(-2.5e10, 2.5e10);
        assert!(ticks.len() <= 98, "{} ticks", ticks.len());
        assert!(
            ticks
                .iter()
                .all(|(value, _)| *value >= -2.5e10 - 1e-3 && *value <= 2.5e10 + 1e-3),
            "{ticks:?}"
        );
        // Positions merge at f32 precision this far out — non-decreasing
        // inside the range is what the order can pin.
        assert!(ticks.windows(2).all(|pair| pair[0].0 <= pair[1].0));
        // Past the i64-cast range only the box ends survive.
        assert_eq!(
            axis_ticks(1e30, 2e30),
            vec![(1e30f32, true), (2e30f32, true)]
        );
    }

    #[test]
    fn an_all_nan_heatmap_produces_no_pixels() {
        // lo=f32::MAX and hi=f32::MIN are both finite — the old guard could
        // never fire and baked an opaque quad.
        assert!(heatmap_bytes(&[f32::NAN; 4], 2, 2, 0, [1.0; 4], 0.0, 0.0).is_empty());
    }

    #[test]
    fn a_false_auto_window_stays_manual() {
        // {"auto": false} is a JSON bool, not a string — it used to fall into
        // the default arm and invert to auto.
        let mut scene = line_scene();
        let n = 4usize;
        scene.volume = scan_kit_core::VolumeMark {
            values: vec![1.0; n * n * n],
            shape: [n as u32, n as u32, n as u32],
            origin: [0.0, 0.0, 0.0],
            voxel: 1.0,
            ramp: 1,
            hi: 4.0,
            mode: 1,
            unit: "Gy".into(),
            ..scan_kit_core::VolumeMark::default()
        };
        let mut plot = Plot::new(&scene, [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
        plot.paint(r#"{"auto": false, "level": "2"}"#);
        let grid = plot.dose.as_ref().unwrap();
        assert!(
            (grid.hi - 2.0).abs() < 1e-4,
            "manual window applies: {}",
            grid.hi
        );
    }

    #[test]
    fn a_degenerate_triangle_covers_nothing() {
        let v = [10.0f32, 10.0];
        assert!(!owns_pixel_px(v, v, v, v));
        assert!(!owns_pixel_px(v, v, v, [20.0, 20.0]));
        assert!(!owns_pixel_px(v, [f32::NAN, 0.0], [0.0, 0.0], [1.0, 1.0]));
        assert!(owns_pixel_px(v, [0.0, 0.0], [20.0, 0.0], [0.0, 20.0]));
    }

    #[test]
    fn a_heatmap_beyond_the_decoder_bound_is_dropped() {
        // cols*rows*4 used to allocate before the 4096 check the decoder
        // enforces — the build path must reject oversized planes first.
        assert!(heatmap_bytes(&[1.0], 5000, 1, 0, [1.0; 4], 0.0, 2.0).is_empty());
        assert!(heatmap_bytes(&[1.0], 1, 5000, 0, [1.0; 4], 0.0, 2.0).is_empty());
        assert!(!heatmap_bytes(&[1.0], 1, 1, 0, [1.0; 4], 0.0, 2.0).is_empty());
    }

    #[test]
    fn an_infinite_line_endpoint_cannot_walk_the_frame_forever() {
        // A vertex at ±f32::MAX projects to ±inf — the stroke step count must
        // be bounded by the clip box, not the projected span.
        let mut scene = line_scene();
        scene.panels[0].series = vec![Series::Polyline {
            xs: vec![-3.0e38, 3.0e38],
            ys: vec![5.0, 5.0],
            color: [1.0; 4],
            thickness: 1.5,
        }];
        let mut plot = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        let layout = plot.layout(320, 240);
        let frame = plot.paint_cpu(320, 240, &layout);
        assert_eq!(frame.len(), 320 * 240 * 4);
    }

    #[test]
    fn a_rotated_slice_labels_the_source_millimetres() {
        // Axial bounds [0,10]x[0,20], turns=1: the x edge shows source-Y
        // (range 0..20), each value v mapped to display x = v * w / h = v/2.
        let panel = Panel {
            title: "Axial".into(),
            y_label: "X (mm)".into(),
            x_label: "Y (mm)".into(),
            xmin: 0.0,
            xmax: 10.0,
            ymin: 0.0,
            ymax: 20.0,
            series: Vec::new(),
            x_labels: Vec::new(),
            equal: false,
            orbit: false,
            zmin: 0.0,
            zmax: 1.0,
            z_label: String::new(),
        };
        let camera = Camera::new(0.0, 10.0, 0.0, 20.0);
        let cell = Cell {
            cell: PlotRect {
                x: 8.0,
                y: 4.0,
                w: 180.0,
                h: 220.0,
            },
            plot: PlotRect {
                x: 70.0,
                y: 16.0,
                w: 100.0,
                h: 200.0,
            },
            panel: 0,
        };
        let bounds = [0.0, 10.0, 0.0, 20.0];
        let glyphs = labels_for(
            &panel,
            &camera,
            &cell,
            [1.0, 1.0, 1.0, 1.0],
            true,
            Some((bounds, 1)),
        );
        // X-edge labels: data-x positions (anchor z==0 path uses anchor[0])
        let xs: Vec<f32> = glyphs
            .iter()
            .filter(|g| (g.anchor[1] - 0.0).abs() < 1e-3 && g.anchor[3] > 0.5)
            .map(|g| g.anchor[0])
            .collect();
        // Source-y ticks over 0..20 (step 5), displayed at v/2.
        for (v, at) in [(0.0f32, 0.0f32), (10.0, 5.0), (20.0, 10.0)] {
            assert!(
                xs.iter().any(|x| (*x - at).abs() < 1e-3),
                "source-y {v} should label at display x {at}: {xs:?}"
            );
        }
    }

    #[test]
    fn a_crafted_pattern_word_quantizes_to_the_shader_thresholds() {
        // Word 3 is a free f32 on the wire — decode must land it on the same
        // solid/dash/dot thresholds the WGSL uses or CPU paint, GPU paint,
        // and pick disagree on a crafted payload.
        let rec = LineRec {
            a: [0.0; 3],
            b: [1.0, 0.0, 0.0],
            color: [0.0; 4],
            thickness: 1.0,
            id: 0,
            pattern: LINE_SOLID,
            phase: 0.0,
        };
        let mut bytes = encode_lines(&[rec]);
        for (crafted, want) in [
            (0.0f32, LINE_SOLID),
            (0.49, LINE_SOLID),
            (0.5, LINE_DASH),
            (1.5, LINE_DASH),
            (1.51, LINE_DOT),
            (3.0, LINE_DOT),
            (f32::NAN, LINE_DASH),
            (f32::INFINITY, LINE_DOT),
        ] {
            bytes[12..16].copy_from_slice(&crafted.to_le_bytes());
            assert_eq!(decode_lines(&bytes)[0].pattern, want, "{crafted}");
        }
    }

    #[test]
    fn orbit_points_separate_cells_by_z() {
        let panel = Panel {
            title: String::new(),
            y_label: "Y".into(),
            x_label: "X".into(),
            xmin: 0.0,
            xmax: 10.0,
            ymin: 0.0,
            ymax: 10.0,
            series: vec![Series::Points {
                xs: vec![5.0, 5.0],
                ys: vec![5.0, 5.0],
                color: [1.0; 4],
                radius: 2.0,
                times: Vec::new(),
                zs: vec![1.0, 9.0],
            }],
            x_labels: Vec::new(),
            equal: false,
            orbit: true,
            zmin: 0.0,
            zmax: 10.0,
            z_label: "Energy".into(),
        };
        let marks = build_marks(&[panel]);
        assert_eq!(marks.points.len(), 2);
        assert!(marks.points.iter().any(|point| point.p[2] == 1.0));
        assert!(marks.points.iter().any(|point| point.p[2] == 9.0));
    }

    #[test]
    fn orbit_wheel_and_right_drag_zoom_out_like_the_charts() {
        let panel = Panel {
            title: String::new(),
            y_label: String::new(),
            x_label: String::new(),
            xmin: -1.0,
            xmax: 1.0,
            ymin: -1.0,
            ymax: 1.0,
            series: Vec::new(),
            x_labels: Vec::new(),
            equal: false,
            orbit: true,
            zmin: -1.0,
            zmax: 1.0,
            z_label: String::new(),
        };
        let rect = PlotRect {
            x: 0.0,
            y: 0.0,
            w: 100.0,
            h: 100.0,
        };
        let reach = |pose: TurntablePose| {
            let matrix = orbit_matrix(&panel, &rect, 100.0, 100.0, pose, [0.0; 2]);
            let point = project(matrix, [1.0, 0.0, 0.0], 100.0, 100.0);
            (point[0] - 50.0).hypot(point[1] - 50.0)
        };
        let home = reach(TurntablePose::home());
        let mut wheeled = TurntablePose::home();
        wheeled.zoom_wheel(120.0);
        assert!(
            reach(wheeled) < home,
            "positive wheel must zoom out: home {home}, wheeled {}",
            reach(wheeled)
        );
        let mut dragged = TurntablePose::home();
        dragged.zoom_drag(40.0);
        assert!(
            reach(dragged) < home,
            "right-drag down must zoom out: home {home}, dragged {}",
            reach(dragged)
        );
    }

    #[test]
    fn a_rotated_slice_sizes_its_left_gutter_for_source_x() {
        let mut scene = dose_scene(2, vec![0.0; 8], 1, 0);
        scene.panels[0].xmin = 0.0;
        scene.panels[0].xmax = 100000.0;
        scene.panels[0].x_label = "X (mm)".into();
        scene.panels[0].ymin = 0.0;
        scene.panels[0].ymax = 10.0;
        scene.panels[0].y_label = String::new();
        let bytes = crate::encode_plot(&scene, [0.0; 4], [1.0; 4]).unwrap();
        let mut plot = Plot::from_payload(&bytes).unwrap();
        let gutter = |plot: &Plot| {
            let layout = plot.layout(600, 480);
            layout[0].plot.x - layout[0].cell.x
        };
        let unrotated = gutter(&plot);
        plot.turns[0] = 1;
        let rotated = gutter(&plot);
        let want = axis_name_width(&plot.panels[0].x_label) + tick_span_width(0.0, 100000.0) + 8.0;
        // snap_plot rounds the edge to whole pixels, so compare within one.
        assert!(
            (rotated - want).abs() <= 1.0,
            "rotated gutter {rotated} must fit the source-X ticks {want}"
        );
        assert!(
            rotated > unrotated,
            "rotated {rotated} should exceed unrotated {unrotated} — source-Y is narrow"
        );
    }

    #[test]
    fn a_rotated_slice_labels_the_edges_it_draws() {
        // Odd turns swap the drawn x/y names; anchors and ink shifts must
        // follow the drawn label, not panel.x_label / panel.y_label.
        let camera = Camera::new(0.0, 10.0, 0.0, 10.0);
        let cell = Cell {
            cell: PlotRect {
                x: 8.0,
                y: 4.0,
                w: 180.0,
                h: 140.0,
            },
            plot: PlotRect {
                x: 70.0,
                y: 16.0,
                w: 100.0,
                h: 100.0,
            },
            panel: 0,
        };
        let bounds = [0.0, 10.0, 0.0, 10.0];
        let ink = [1.0, 1.0, 1.0, 1.0];
        let panel = Panel {
            title: "Axial".into(),
            y_label: String::new(),
            x_label: String::new(),
            xmin: 0.0,
            xmax: 10.0,
            ymin: 0.0,
            ymax: 10.0,
            series: Vec::new(),
            x_labels: Vec::new(),
            equal: false,
            orbit: false,
            zmin: 0.0,
            zmax: 1.0,
            z_label: String::new(),
        };

        // The rotated title is panel.x_label; center it in the strip layout
        // reserves for that label even when panel.y_label is empty.
        let mut side = panel.clone();
        side.x_label = "X (mm)".into();
        let glyphs = labels_for(&side, &camera, &cell, ink, false, Some((bounds, 1)));
        let turned: Vec<_> = glyphs
            .iter()
            .filter(|glyph| glyph.anchor[2] > 0.5 && glyph.anchor[3] < 0.5)
            .collect();
        assert!(
            !turned.is_empty(),
            "the source-X name should run up the left edge"
        );
        let strip = cell.cell.x + axis_name_width(&side.x_label) * 0.5;
        assert!(
            turned
                .iter()
                .all(|glyph| (glyph.anchor[0] - strip).abs() < 0.01),
            "rotated name must center on the drawn label's strip"
        );

        // The bottom name is panel.y_label; its ink centers on that string,
        // not on panel.x_label's (empty here, which zeroed the shift).
        let mut bottom = panel;
        bottom.y_label = "Depth (cm)".into();
        let glyphs = labels_for(&bottom, &camera, &cell, ink, false, Some((bounds, 1)));
        let (stamps, _) = text::layout("Depth (cm)");
        let names: Vec<_> = glyphs
            .iter()
            .filter(|glyph| {
                glyph.anchor[2] < 0.5
                    && glyph.anchor[3] < 0.5
                    && (glyph.anchor[1] - x_axis_name_y(&cell.plot)).abs() < 0.5
            })
            .collect();
        assert_eq!(names.len(), stamps.len(), "every bottom-name glyph");
        let shift = ink_center_shift("Depth (cm)");
        for (glyph, stamp) in names.iter().zip(stamps.iter()) {
            assert!(
                (glyph.offset[1] - stamp.y - shift).abs() < 0.01,
                "bottom name ink must center on the drawn label"
            );
        }
    }

    #[test]
    fn a_rotated_slice_reserves_the_bottom_band_for_the_drawn_name() {
        // Odd turns draw panel.y_label under the slice; the bottom gutter
        // must reserve that name's band exactly as an unrotated x_label.
        let mut scene = dose_scene(2, vec![0.0; 8], 1, 0);
        scene.panels[0].x_label = "Depth (cm)".into();
        let band = |plot: &Plot| {
            let cell = &plot.layout(600, 480)[0];
            cell.cell.y + cell.cell.h - cell.plot.y - cell.plot.h
        };
        let unrotated = band(&Plot::new(&scene, [0.0; 4], [1.0; 4]));
        scene.panels[0].x_label.clear();
        scene.panels[0].y_label = "Depth (cm)".into();
        let mut plot = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        plot.turns[0] = 1;
        let rotated = band(&plot);
        assert!(
            (rotated - unrotated).abs() <= 1.0,
            "rotated bottom band {rotated} must fit the drawn name like unrotated {unrotated}"
        );
    }

    #[test]
    fn orbit_matrix_turns_the_depth_axis() {
        let panel = Panel {
            title: String::new(),
            y_label: String::new(),
            x_label: String::new(),
            xmin: -1.0,
            xmax: 1.0,
            ymin: -1.0,
            ymax: 1.0,
            series: Vec::new(),
            x_labels: Vec::new(),
            equal: false,
            orbit: true,
            zmin: -1.0,
            zmax: 1.0,
            z_label: String::new(),
        };
        let rect = PlotRect {
            x: 0.0,
            y: 0.0,
            w: 100.0,
            h: 100.0,
        };
        let matrix = orbit_matrix(&panel, &rect, 100.0, 100.0, TurntablePose::home(), [0.0; 2]);
        let center = project(matrix, [0.0, 0.0, 0.0], 100.0, 100.0);
        assert!((center[0] - 50.0).abs() < 1e-3, "{center:?}");
        assert!((center[1] - 50.0).abs() < 1e-3, "{center:?}");
        let low = project(matrix, [0.0, 0.0, -1.0], 100.0, 100.0);
        let high = project(matrix, [0.0, 0.0, 1.0], 100.0, 100.0);
        let separation = (low[0] - high[0]).hypot(low[1] - high[1]);
        assert!(separation > 5.0, "{low:?} {high:?}");
    }

    #[test]
    fn a_reversed_z_axis_draws_high_values_lower() {
        let mut panel = line_scene().panels.remove(0);
        panel.orbit = true;
        panel.xmin = -1.0;
        panel.xmax = 1.0;
        panel.ymin = -1.0;
        panel.ymax = 1.0;
        panel.zmin = 150.0;
        panel.zmax = 70.0;
        let rect = PlotRect {
            x: 0.0,
            y: 0.0,
            w: 100.0,
            h: 100.0,
        };
        let matrix = orbit_matrix(&panel, &rect, 100.0, 100.0, TurntablePose::home(), [0.0; 2]);
        let shallow = project(matrix, [0.0, 0.0, 70.0], 100.0, 100.0);
        let deep = project(matrix, [0.0, 0.0, 150.0], 100.0, 100.0);
        assert!(deep[1] > shallow[1], "{shallow:?} {deep:?}");
    }

    #[test]
    fn orbit_matrix_keeps_extreme_finite_extents_finite() {
        let mut scene = line_scene();
        for panel in &mut scene.panels {
            panel.orbit = true;
            panel.xmin = -f32::MAX;
            panel.xmax = f32::MAX;
            panel.ymin = -f32::MAX;
            panel.ymax = f32::MAX;
            panel.zmin = -f32::MAX;
            panel.zmax = f32::MAX;
        }
        let plot = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        let layout = plot.layout(200, 160);
        let matrix = plot.view_matrix(0, &layout[0].plot, 200.0, 160.0);
        let center = project(matrix, [0.0, 0.0, 0.0], 200.0, 160.0);
        assert!(center.iter().all(|value| value.is_finite()), "{center:?}");
    }

    #[test]
    fn blender_keys_turn_a_scatter_without_a_dose_volume() {
        let mut scene = line_scene();
        for panel in &mut scene.panels {
            panel.orbit = true;
            panel.zmin = 0.0;
            panel.zmax = 1.0;
        }
        let mut plot = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        let before = plot.scatter_orbit;
        assert!(plot.dose_key("ArrowLeft", false));
        assert!((plot.scatter_orbit.azimuth - before.azimuth - ORBIT_STEP).abs() < 1.0e-5);
        assert_eq!(plot.scatter_orbit.zoom, before.zoom);
    }

    #[test]
    fn a_reload_keeps_the_scatter_orbit() {
        let mut scene = line_scene();
        for panel in &mut scene.panels {
            panel.orbit = true;
            panel.zmin = 0.0;
            panel.zmax = 1.0;
        }
        let mut first = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        first.scatter_orbit.azimuth = 0.7;
        first.scatter_orbit.elevation = -0.2;
        first.scatter_orbit.zoom = 1.8;
        first.scatter_pan = [4.0, -3.0];
        let mut second = Plot::new(&scene, [0.0; 4], [1.0; 4]);
        second.adopt_view(&first);
        assert_eq!(second.scatter_orbit.azimuth, 0.7);
        assert_eq!(second.scatter_orbit.elevation, -0.2);
        assert_eq!(second.scatter_orbit.zoom, 1.8);
        assert_eq!(second.scatter_pan, [4.0, -3.0]);
    }
}
