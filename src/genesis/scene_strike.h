// SPDX-License-Identifier: GPL-3.0-or-later
/* scene_strike.h - the world of the three Strike games, which are made with the same engine; included by scene_GAME.c
 * after its addresses.
 *
 * The game keeps 512x512 pixels of map in the two planes, for a region that follows the camera, and a list of objects.
 * Every tick its main loop moves the objects, then the camera, then builds the sprite list.
 * A plane is described by 0x58 bytes, PLANE_A (buildings and what stands above the ground) and PLANE_B (the ground):
 *   +16 region in tiles, +24 in pixels (top, left, bottom, right), +40 the region's limits, +64 the box in which
 *   objects count as visible, +72 camera (y, x), +80 the tile sets it needs. */
#include "par.h"
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

const bool scene_exists = true;

const bool scene_slows = false;
bool scene_working(void) { return false; }
const int scene_mechs = 0;
void scene_mech(int n) { (void)n; }
bool scene_twin(bool on) { (void)on; return false; }
bool scene_busy(void) { return RL(VBLANK) == FLYING && (vdp_reg[1] & 0x40); }

/* where plane A stands against plane B: not 0 only in Desert Strike, where a ship sails */
static int apart_x(void) { return APART && RW(APART) ? (int16_t)RW(APART_BY) : 0; }
static int apart_y(void) { return APART && RW(APART) ? (int16_t)RW(APART_BY + 2) : 0; }

bool scene_now(SceneWhere *w)
{
    uint32_t pc = M.pc & 0xffffffu, o;
    if (pc < LOOP || pc > LOOP_END || vdp_pic_w != 320 || !(vdp_reg[1] & 0x40)) return false;
    w->cam_x = (int16_t)RW(PLANE_B + 74);
    w->cam_y = (int16_t)RW(PLANE_B + 72);
    w->world_w = (int)RW(PLANE_B + 46) + 512;
    w->world_h = (int)RW(PLANE_B + 44) + 512;
    w->less = apart_x() || apart_y() ? 8 : 0;
    w->focus_x = w->cam_x + 160;
    w->focus_y = w->cam_y + 112;
    if ((o = RL(PLAYER))) {
        uint32_t pos = RL(o + OBJECT_POS);
        w->focus_x = (int16_t)RW(pos);
        w->focus_y = (int16_t)RW(pos + 4) - (int16_t)RW(pos + 8);
    }
    return true;
}

/* rows of tiles of both planes, the usual way; shared by the processor's cores */
typedef struct { const SceneView *v; uint8_t *map; const uint8_t *plane_a, *plane_b; uint8_t *ground; bool have; } Planes;
static void planes_part(void *what, int part, int parts)
{
    const Planes *p_ = what;
    const SceneView *v = p_->v;
    const uint8_t bg = vdp_reg[7] & 63;
    int cx, cy, r;
    for (cy = 64 * part / parts; cy < 64 * (part + 1) / parts; cy++)
        for (cx = 0; cx < 64; cx++) {
            uint32_t at = (uint32_t)(((cy + v->y / 8) & 63) * 64 + ((cx + v->x / 8) & 63)) * 2;
            uint32_t a = be16(p_->plane_a + at), b = be16(p_->plane_b + at);
            for (r = 0; r < 8; r++) {
                uint8_t ta[8], tb[8], *o = p_->map + (cy * 8 + r) * SCENE_VIEW + cx * 8;
                vdp_tile(ta, a, (uint32_t)r);
                vdp_tile(tb, b, (uint32_t)r);
#ifdef __ARM_NEON
                {
                    const uint8x8_t p = vld1_u8(ta), q = vld1_u8(tb), low = vdup_n_u8(15), col = vdup_n_u8(63), pri = vdup_n_u8(0x80);
                    const uint8x8_t ip = vtst_u8(p, low), iq = vtst_u8(q, low), hq = vand_u8(iq, vand_u8(q, pri));
                    const uint8x8_t front = vand_u8(ip, vorr_u8(vtst_u8(p, pri), vceq_u8(hq, vdup_n_u8(0))));
                    const uint8x8_t c = vbsl_u8(front, vand_u8(p, col), vbsl_u8(iq, vand_u8(q, col), vdup_n_u8(bg)));
                    vst1_u8(o, vorr_u8(c, vorr_u8(hq, vand_u8(ip, vand_u8(p, pri)))));
                }
#else
                {
                    int i;
                    for (i = 0; i < 8; i++) {
                        uint8_t p = ta[i], q = tb[i], c = bg, hi = 0;
                        if (q & 15) { c = q & 63; hi = q & 0x80; }
                        if (p & 15) { if ((p & 0x80) || !hi) c = p & 63; hi |= p & 0x80; }
                        o[i] = c | hi;
                    }
                }
#endif
            }
        }
}

/* one line of both planes, of n pixels (a multiple of 8) */
static void mix(const uint8_t *a, const uint8_t *b, uint8_t bg, uint8_t *o, int n)
{
    int i = 0;
#ifdef __ARM_NEON
    const uint8x16_t low = vdupq_n_u8(15), col = vdupq_n_u8(63), pri = vdupq_n_u8(0x80), back = vdupq_n_u8(bg);
    for (; i + 16 <= n; i += 16) {
        const uint8x16_t p = vld1q_u8(a + i), q = vld1q_u8(b + i);
        const uint8x16_t ip = vtstq_u8(p, low), iq = vtstq_u8(q, low), hq = vandq_u8(iq, vandq_u8(q, pri));
        const uint8x16_t front = vandq_u8(ip, vorrq_u8(vtstq_u8(p, pri), vceqq_u8(hq, vdupq_n_u8(0))));
        const uint8x16_t c = vbslq_u8(front, vandq_u8(p, col), vbslq_u8(iq, vandq_u8(q, col), back));
        vst1q_u8(o + i, vorrq_u8(c, vorrq_u8(hq, vandq_u8(ip, vandq_u8(p, pri)))));
    }
#endif
    for (; i < n; i++) {
        uint8_t p = a[i], q = b[i], c = bg, hi = 0;
        if (q & 15) { c = q & 63; hi = q & 0x80; }
        if (p & 15) { if ((p & 0x80) || !hi) c = p & 63; hi |= p & 0x80; }
        o[i] = c | hi;
    }
}

/* The same with plane A apart from plane B by any number of pixels. That is another picture at every tick, but the ground
 * in it stays, so its pixels are kept. */
static void apart_part(void *what, int part, int parts)
{
    const Planes *p_ = what;
    const SceneView *v = p_->v;
    const int dx = apart_x(), dy = apart_y(), ax = v->x + dx;
    int cx, r;
    for (r = SCENE_VIEW * part / parts; r < SCENE_VIEW * (part + 1) / parts; r++) {
        const int ay = v->y + dy + r, by = v->y + r;
        uint8_t a[SCENE_VIEW + 8], *b = p_->ground + r * SCENE_VIEW;
        for (cx = 0; cx <= SCENE_VIEW / 8; cx++)
            vdp_tile(a + cx * 8, be16(p_->plane_a + ((ay >> 3 & 63) * 64 + (((ax >> 3) + cx) & 63)) * 2), (uint32_t)ay & 7);
        for (cx = p_->have ? SCENE_VIEW : 0; cx < SCENE_VIEW / 8; cx++)
            vdp_tile(b + cx * 8, be16(p_->plane_b + ((by >> 3 & 63) * 64 + ((v->x / 8 + cx) & 63)) * 2), (uint32_t)by & 7);
        mix(a + (ax & 7), b, vdp_reg[7] & 63, p_->map + r * SCENE_VIEW, SCENE_VIEW);
    }
}

#if APART
typedef struct { int x, y; uint32_t key, used; uint8_t pix[SCENE_VIEW * SCENE_VIEW]; } Ground;
static Ground *ground(const SceneView *v, bool *have)
{
    static Ground kept[6];
    static uint32_t clock;
    const uint32_t key = (RL(LEVEL) ^ RL(SETS_LOADED) * 31) + scene_age * 2654435761u;
    Ground *old = &kept[0];
    int i;
    clock++;
    for (i = 0; i < 6; i++) {
        Ground *g = &kept[i];
        if (g->used && g->x == v->x && g->y == v->y && g->key == key) { g->used = clock; *have = true; return g; }
        if (g->used < old->used) old = g;
    }
    old->x = v->x; old->y = v->y; old->key = key; old->used = clock;
    *have = false;
    return old;
}
#endif

/* sy, size, at, sx: the four words of a sprite as the hardware takes them */
static void sprite(SceneView *v, uint32_t sy, uint32_t size, uint32_t at, uint32_t sx, uint32_t obj, int ax, int ay)
{
    SceneSprite *s = &v->spr[v->sprites];
    uint32_t row, c;
    uint32_t w = (size >> 10 & 3) + 1, h = (size >> 8 & 3) + 1;
    s->x = (int16_t)(sx - 0x80) + v->x;
    s->y = (int16_t)(sy - 0x80) + v->y;
    s->w = (uint8_t)(w * 8);
    s->h = (uint8_t)(h * 8);
    if (v->sprites == SCENE_SPRITES || s->x >= v->x1 + 64 || s->y >= v->y1 + 64 || s->x + s->w <= v->x0 - 64 ||
        s->y + s->h <= v->y0 - 64) return;
    s->obj = obj;
    s->ax = ax;
    s->ay = ay;
    for (row = 0; row < h * 8; row++)
        for (c = 0; c < w; c++) {
            uint32_t tc = (at & 0x800) ? w - 1 - c : c, tr = (at & 0x1000) ? h * 8 - 1 - row : row;
            vdp_tile(v->pix[v->sprites] + row * 32 + c * 8, (at & 0xe800) | ((at + tc * h + (tr >> 3)) & 0x7ff), tr & 7);
        }
    v->sprites++;
}

static bool region(uint32_t plane, const SceneView *v)
{
    int x = v->x + (plane == PLANE_A ? apart_x() : 0), y = v->y + (plane == PLANE_A ? apart_y() : 0);
    M.a[1] = plane;
    M.d[2] = (uint32_t)x;
    M.d[3] = (uint32_t)y;
    if (!gen_call(SET_REGION)) return false;
    WW(plane + 72, (uint32_t)y);
    WW(plane + 74, (uint32_t)x);
    M.a[1] = plane;
    return gen_call(plane == PLANE_B ? MAP_B : MAP_A);
}

/* stands for what plane A shows in this region: the buildings there and their states */
static uint32_t buildings(void)
{
    uint32_t o, h = RL(LEVEL) ^ RL(SETS_LOADED) * 31 ^ (uint32_t)(apart_x() * 8191 + apart_y()) * 65537, n = 0;
    for (o = RL(BUILDINGS); o && n < 1000; o = RL(o), n++)
        h = ((((h ^ o) * 16777619u) ^ RL(o + 8)) * 16777619u ^ BUILDING_STATE(o)) * 16777619u;
    return h;
}

/* what DRAW_A leaves for OBJECT_SPRITES: the heights of the ground's cells, and which sprites go behind them */
static void heights(uint8_t *keep, bool back)
{
    uint8_t *a = g_ram + (RW(HEIGHTS + 2) & 0xffff), *b = g_ram + (RW(HEIGHTS + 6) & 0xffff);
    if (back) { memcpy(a, keep, 0x1000); memcpy(b, keep + 0x1000, 0x2000); }
    else { memcpy(keep, a, 0x1000); memcpy(keep + 0x1000, b, 0x2000); }
}

static bool draw_map(const SceneView *v, SceneMap *m)
{
    if (!gen_call(LOAD_SETS)) return false;
    WW(DRAW_A_ALL, 1);
    M.a[1] = PLANE_A + 16;                               /* the tiles to draw: the whole region */
    if (!gen_call(DRAW_A)) return false;
    {
        Planes p = {v, m->pix, vdp_vram + ((vdp_reg[2] & 0x38) << 10), vdp_vram + ((vdp_reg[4] & 7) << 13), NULL, false};
#if APART
        Ground *g = apart_x() || apart_y() ? ground(v, &p.have) : NULL;
        if (g) p.ground = g->pix;
#endif
        M.a[1] = PLANE_B + 16;
        if (!p.have && !gen_call(DRAW_B)) {
#if APART
            if (g) g->used = 0;
#endif
            return false;
        }
        par_run(p.ground ? apart_part : planes_part, &p);
    }
    heights(m->extra, false);
    return true;
}

bool scene_view(SceneView *v)
{
    uint32_t o, guard = 0;
    SceneMap *m;
    bool found;
    if (MESSAGE) WL(MESSAGE, 0xfe17b800);                /* objects must not hide below a message */
    if (!region(PLANE_B, v) || !region(PLANE_A, v)) return false;
    m = scene_map(v->x, v->y, buildings(), &found);
    v->map = m->pix;
    if (found) heights(m->extra, true);
    else if (!draw_map(v, m)) { m->used = 0; return false; }
    v->sprites = 0;
    for (o = RL(OBJECTS); o && guard < 500; o = RL(o), guard++) {
        uint32_t pos = RL(o + OBJECT_POS), k, parts = RW(o + OBJECT_POS + 42) + 1, n, e;
        int x = (int16_t)RW(pos), y = (int16_t)RW(pos + 4) - (int16_t)RW(pos + 8);
        bool shown = RW(o + OBJECT_POS - 2) & 0x400;
        if (x < v->x0 - 128 || x > v->x1 + 128 || y < v->y0 - 128 || y > v->y1 + 128) continue;
        for (k = 0; k < parts && k < 16; k++) {
            uint32_t p = RL(o + OBJECT_POS + 44 + k * 4);
            if (!shown) WW(p + 4, 0xffff);               /* its image was not loaded */
            WB(p + 34, RB(p + 34) & ~8u);                /* its animation moved on this tick already */
        }
        M.a[0] = o;
        M.a[2] = pos;
        if (!shown && !gen_call(OBJECT_IMAGE)) return false;
        WW(SPRITE_COUNT, 1);
        M.a[0] = o;
        M.a[2] = pos;
        M.a[3] = SPRITES;
        if (!gen_call(OBJECT_SPRITES)) return false;
        n = RW(SPRITE_COUNT) - 1;
        for (k = 0, e = 0; k < parts; k++) {             /* +28 of a part: its place on the screen */
            uint32_t p = RL(o + OBJECT_POS + 44 + k * 4), image = RL(p), m = RW(image + 18) + 1, i;
            int px = v->x + (int16_t)RW(p + 28), py = v->y + (int16_t)RW(p + 30);
            if (PARTS_ONLY) {                            /* the vertical blank makes the sprites from the part */
                uint32_t at = RL(p + 46) + RW(image + 22), before = RB(p + 34) & 0x40 ? RW(p + 26) : 0;
                for (i = 0; i < m && i < 80; i++, at += 8)
                    sprite(v, RW(at) + RW(p + 30), RW(at + 2), RW(at + 4) | before, RW(at + 6) + RW(p + 28), p, px, py);
            } else for (; m && e < n; m--, e++) {
                i = SPRITES + e * 8;
                sprite(v, RW(i), RW(i + 2), RW(i + 4), RW(i + 6), p, px, py);
            }
        }
    }
    return true;
}
