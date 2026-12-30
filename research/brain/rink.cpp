// The laws of the rink, for one rink at a time. fast.py builds this file on the spot: with the compiler of the machine for a processor, with
// PyTorch's own CUDA compiler for a graphics card. It puts all numbers of rink.py (C_ for the contact, K_ for skating, P_ for places) in front.
// The laws are those of slow.py. Two go further: nets are closed for pucks and blades, and boards and nets hold a stick back.
#ifdef __CUDACC__
#define FN static __device__ __forceinline__
#else
#include <math.h>
#include <string.h>
#define FN static inline
#endif
#ifdef DOUBLE
typedef double real;
#define SIN sin
#define COS cos
#define SQRT sqrt
#define ATAN2 atan2
#define RINT rint
#define ABS fabs
#define LOG log
#else
typedef float real;
#define SIN sinf
#define COS cosf
#define SQRT sqrtf
#define ATAN2 atan2f
#define RINT rintf
#define ABS fabsf
#define LOG logf
#endif
#define MEN 10

// ------------------------------------------------------------ numbers and vectors

struct V { real x, y, z; };
struct Frame { V r, u, f; };                                            // right, up and front of a leaning body

FN real lo(real a, real b) { return a < b ? a : b; }
FN real hi(real a, real b) { return a > b ? a : b; }
FN real clamp(real a, real b, real c) { return lo(hi(a, b), c); }
FN real sign(real a) { return a < 0 ? R(-1) : R(1); }
FN real hyp(real a, real b) { return SQRT(a * a + b * b); }
FN V vec(real x, real y, real z) { V a; a.x = x; a.y = y; a.z = z; return a; }
FN V vec(const real *a) { return vec(a[0], a[1], a[2]); }
FN void put(real *a, V b) { a[0] = b.x; a[1] = b.y; a[2] = b.z; }
FN V operator+(V a, V b) { return vec(a.x + b.x, a.y + b.y, a.z + b.z); }
FN V operator-(V a, V b) { return vec(a.x - b.x, a.y - b.y, a.z - b.z); }
FN V operator*(V a, real k) { return vec(a.x * k, a.y * k, a.z * k); }
FN real dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FN V cross(V a, V b) { return vec(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
FN real size(V a) { return SQRT(dot(a, a)); }
FN V unit(V a) { return a * (1 / hi(size(a), R(1e-9))); }
FN V in(const Frame &m, V a) { return vec(dot(m.r, a), dot(m.u, a), dot(m.f, a)); }
FN V out(const Frame &m, V a) { return m.r * a.x + m.u * a.y + m.f * a.z; }

FN Frame axes(real yaw, real a, real b) {
    real fx = SIN(yaw), fz = COS(yaw), ux = fx * a + fz * b, uz = fz * a - fx * b;
    real uy = SQRT(hi(0, 1 - ux * ux - uz * uz)), m = 1 / SQRT(hi(1 - a * a, R(1e-9))), k = m * uy;
    Frame M;
    M.r = vec(k * fz, -m * b, -k * fx);
    M.u = vec(ux, uy, uz);
    M.f = vec(m * (fx - ux * a), -k * a, m * (fz - uz * a));
    return M;
}

// out of the face and up, for a blade on this shaft with the roll c, s
FN void lie(V z, real c, real s, V &face, V &lift) {
    real h = hi(hyp(z.x, z.z), R(1e-9));
    V side = vec(z.z / h, 0, -z.x / h), up = vec(-z.x * z.y / h, h, -z.y * z.z / h);
    face = side * c + up * s;
    lift = up * c - side * s;
}

// distance to the boards and the direction towards them
FN real boards(real x, real z, real &nx, real &nz) {
    real a = ABS(x) - (P_WIDE - P_CORNER), b = ABS(z) - (P_LONG - P_CORNER);
    if (a > 0 && b > 0) {
        real d = hyp(a, b);
        nx = a / d * sign(x); nz = b / d * sign(z);
        return P_CORNER - d;
    }
    nx = a > b ? sign(x) : R(0); nz = a > b ? R(0) : sign(z);
    return P_CORNER - hi(a, b);
}

// ------------------------------------------------------------ chance: numbers that depend on the rink, the decision and the place in it

FN unsigned roll(unsigned &h) {
    h += 0x9e3779b9u;
    unsigned z = h;
    z = (z ^ (z >> 16)) * 0x21f0aaadu;
    z = (z ^ (z >> 15)) * 0x735a2d97u;
    return z ^ (z >> 15);
}

FN void normal(unsigned &h, real &a, real &b) {
    real u = (R(roll(h) >> 8) + 1) * R(1. / 16777217.), t = R(roll(h) >> 8) * R(6.283185307179586 / 16777216.), r = SQRT(-2 * LOG(u));
    a = r * COS(t); b = r * SIN(t);
}

// ------------------------------------------------------------ what a rink remembers: STATE in rink.py, in the same order

struct Rink {
    real place[8][MEN], bar[MEN], height[MEN], since[MEN], lateral[MEN], dashed[MEN], frame[MEN][3][3], spin[MEN][3], fall[MEN], boost[MEN], fresh[MEN], cap[MEN];
    real keys[6][MEN], aim[MEN][2], slow[MEN][2], goals[2][MEN][3][2], past[MEN][12][2];
    real tip[MEN][3], wood[MEN][3][3], rate[MEN][3], speed[MEN][3], hand[MEN], who[MEN], here[MEN], x[3], v[3], w, face[MEN], score, time, remaining, touch[MEN];
    real now[MEN][14], film[3][MEN][14];
};

struct Man {                                                            // one player during a decision
    int p;
    bool keep, down, turned;                                            // turned: the slide has just begun or ended
    real strafe, drive, sprint, slide, stop, step;                      // his keys, and a goalie's step to the side
    real x, z, vx, vz, yaw, turn, a, b, x0, z0, vx0, vz0;               // place and speed, now and before these 10 ms
    Frame m, m0, wood;                                                  // his axes, and those of his stick
    V spin, spin0, rate, tip, shaft, tip1, shaft1, spot, last[2][3], took[2], aim1[2], aim2[2];     // last: his last three places of blade and shaft in the body frame. took: what the last blow took
    real roll, side, c, s;
};

FN void heading(const Frame &m, real &fx, real &fz) {                   // where he faces, seen from above
    real h = hyp(m.r.x, m.r.z);
    fx = -m.r.z / h; fz = m.r.x / h;
}

// ------------------------------------------------------------ skating, 10 ms

// what speed a player gains along his line, where he already has the speed ahead
FN real power(const Man &m, real ahead, real turning) {
    const bool keep = m.keep, fast = m.sprint > 0 && m.drive > 0;
    if (m.drive * ahead < 0) return m.drive > 0 && m.strafe != 0 && ahead < R(-.5) ? turning : K_brake(keep);
    if (ABS(ahead) >= K_top(keep)) return fast ? K_sprint_over(keep) : R(0);
    if (fast) return hi(K_sprint(keep), K_start0(keep) - K_start1(keep) * ahead);
    return m.drive > 0 ? K_ahead(keep) : m.sprint > 0 ? K_back1(keep) : K_back0(keep);
}

FN void guard(Rink &s, Man &m) {                                        // a goalie: he turns first and leans a little later
    const int p = m.p;
    real &since = s.since[p], &lateral = s.lateral[p], &dashed = s.dashed[p];
    since = m.turned ? R(0) : lo(since + 1, 99);
    real top = m.down ? K_top1(1) : K_top1(1) + (K_top0(1) - K_top1(1)) * lo(1, since / K_settle(1)), pull, fade = K_fade(1);
    if (m.strafe * m.turn < 0) pull = (m.down ? K_brake1(1) : K_brake0(1)) * m.strafe;
    else if (m.strafe == 0) { pull = 0; fade = K_rest(1); }
    else if (ABS(m.turn) > top) { pull = 0; fade = K_over(1); }
    else pull = (m.down ? since < 15 ? K_gain2(1) : K_gain1(1) : K_gain0(1)) * m.strafe;
    m.turn += (pull - fade * m.turn - K_recoil(1) * (dot(m.m.u, m.rate) - m.turn)) * DT;      // a stick that swings one way turns its player the other way
    m.yaw += m.turn * DT; dashed += DT;
    lateral += K_lean(1) * (m.down ? -lateral : m.step - lateral);
    const real fx = SIN(m.yaw), fz = COS(m.yaw), line = m.yaw + lateral * R(1.5707963267948966), dx = SIN(line), dz = COS(line), ux = m.m.u.x, uz = m.m.u.z;
    real ahead = m.vx * dx + m.vz * dz, side = m.vx * dz - m.vz * dx;
    if (m.down) {
        real glide = 1 - DT * (m.stop > 0 ? K_slide_stop(1) : hi(K_slide(1), K_fade0(1) - K_fade1(1) * dashed));
        ahead *= glide; side *= glide;
    } else {
        real more = power(m, ahead, K_brake_turning(1));
        side = m.stop > 0 ? side * (1 - K_stop(1) * DT) : side - clamp(side, -K_grip(1) * DT, K_grip(1) * DT);
        ahead += (more * m.drive - (K_drag(1) + K_stop(1) * m.stop) * ahead - (ahead > R(8.36) ? R(.22) : R(0))) * DT;
    }
    m.vx = ahead * dx + side * dz; m.vz = ahead * dz - side * dx;
    real go = m.vx * fx + m.vz * fz;
    m.a += P_LEAN0 * (P_LEAN1 * go - m.a); m.b += P_LEAN2 * (P_LEAN3 * go * m.turn - m.b);
    m.m = axes(m.yaw, m.a, m.b); m.spin = vec(0, m.turn, 0);
    m.x += m.vx * DT - P_HEART * (m.m.u.x - ux); m.z += m.vz * DT - P_HEART * (m.m.u.z - uz);
    s.height[p] += P_KNEEL * ((m.down ? R(-.27) : R(.035)) - s.height[p]);
}

FN void stride(Rink &s, Man &m) {                                       // a skater: one body that turns and leans as a whole (law F of CLAUDE-RINK)
    const int p = m.p;
    const V r = m.m.r, u = m.m.u, f = m.m.f, w = m.spin;
    real &boost = s.boost[p], &cap = s.cap[p], fx, fz;
    if (m.turned) {
        s.since[p] = 0;
        if (m.down) {                                                   // a new slide turns faster for a quarter of a second, but not twice in a row
            s.fresh[p] = boost > 50 ? R(1) : R(0);
            if (boost > 50) { boost = 0; cap = P_AFTER; }
        }
    } else s.since[p] = lo(s.since[p] + 1, 99);
    // speed: along his front as it was before these 10 ms
    heading(m.m, fx, fz);
    real ahead = m.vx0 * fx + m.vz0 * fz, side = m.vx0 * fz - m.vz0 * fx;
    if (m.down) {
        real glide = 1 - (m.stop > 0 ? P_GLIDE1 : P_GLIDE0) * DT;
        ahead *= glide; side *= glide;
    } else {
        real more = power(m, ahead, ahead < R(-2.6) ? P_CURL1 : P_CURL0);
        side = m.stop > 0 ? side * (1 - K_stop(0) * DT) : side - clamp(side, -K_grip(0) * DT, K_grip(0) * DT);
        ahead += (more * m.drive - (K_drag(0) + K_stop(0) * m.stop) * ahead - (ahead > R(8.335) ? R(.22) : R(0))) * DT;
    }
    m.vx = ahead * fx + side * fz; m.vz = ahead * fz - side * fx;
    // turning: a spring keeps him upright, speed leans him ahead and to the side, his stick pushes back, his keys turn him. All of it with the speed that he had
    const real own = dot(w, u), along = m.vx0 * f.x + m.vz0 * f.z, pace = hyp(m.vx0, m.vz0);
    const real lean = P_STAND2 * (m.down ? pace : ABS(along)), tilt = -(m.down ? P_STAND3 / 2 : P_STAND3) * own * (m.strafe != 0 ? R(1) : R(.97)) * (m.down && m.strafe == 0 ? pace : along / hyp(f.x, f.z));
    V d = vec(-u.z, 0, u.x) * P_STAND0 + vec(u.x * w.y - w.x * u.y, 0, u.z * w.y - w.z * u.y) * P_STAND1 + r * lean + f * tilt - vec(P_STAND4 * m.rate.x, P_STAND5 * m.rate.y, 0);
    if (m.strafe == 0) d = d - w * P_CALM;
    else if (m.strafe * own < 0) d = d + u * ((m.down ? P_AGAINST1 : P_AGAINST0) * m.strafe);
    else if (ABS(own) > (m.down ? P_TOPS1 : cap)) d = d - u * (P_OVER * own);
    else d = d + u * ((m.down ? P_GAIN1 : P_GAIN0) * m.strafe * (m.down && s.fresh[p] > 0 && boost < 26 ? P_FIRST : R(1)));
    boost = lo(boost + 1, 99);
    if (!m.down) cap = hi(P_TOPS0, cap - R(.01));                       // after such a slide he may turn faster for half a second
    m.spin = w + d * DT;
    real angle = size(m.spin) * DT;
    if (angle > R(1e-9)) {
        V e = m.spin * (DT / angle);
        real c = COS(angle), k = SIN(angle), h = SIN(angle / 2), l = 2 * h * h;
        m.m.r = r * c + cross(e, r) * k + e * (l * dot(e, r));
        m.m.u = u * c + cross(e, u) * k + e * (l * dot(e, u));
        m.m.f = f * c + cross(e, f) * k + e * (l * dot(e, f));
    }
    m.x += m.vx * DT - P_HEART * (m.m.u.x - u.x); m.z += m.vz * DT - P_HEART * (m.m.u.z - u.z);
    s.fall[p] += (P_SINK0 * ((m.down ? P_SINK2 : P_SINK3) - s.height[p]) - P_SINK1 * s.fall[p]) * DT;
    s.height[p] += s.fall[p] * DT;
}

// boards and nets stop the chests of players
FN void solid(Man &m) {
    const real ux = P_CHEST * m.m.u.x, uz = P_CHEST * m.m.u.z;
    real nx, nz, deep = boards(m.x + ux, m.z + uz, nx, nz) - P_NEARER;
    if (deep < 0) {
        real out = hi(0, nx * m.vx + nz * m.vz);
        m.x += nx * deep; m.z += nz * deep; m.vx -= out * nx; m.vz -= out * nz;
    }
    real cx = m.x + ux, cz = m.z + uz, end = cz > 0 ? R(1) : R(-1), s = sign(cx);
    real g0 = P_CAGE0 - ABS(cx), g1 = cz * end - P_CAGE1, g2 = P_CAGE2 - cz * end;
    if (g0 > 0 && g1 > 0 && g2 > 0) {
        if (g0 <= g1 && g0 <= g2) { m.x += s * g0; m.vx = hi(0, s * m.vx) * s; }
        else if (g1 <= g2) { m.z -= end * g1; m.vz = lo(0, m.vz * end) * end; }
        else { m.z += end * g2; m.vz = hi(0, m.vz * end) * end; }
    }
}

// two players bump with their chests
FN void apart(Man &a, Man &b) {
    real dx = b.x - a.x + P_CHEST * (b.m.u.x - a.m.u.x), dz = b.z - a.z + P_CHEST * (b.m.u.z - a.m.u.z), g = hyp(dx, dz);
    if (g >= 2 * P_NEARER || g < R(1e-6)) return;
    dx /= g; dz /= g;
    real out = P_NEARER - g / 2, blow = P_SHARE * hi(0, (a.vx - b.vx) * dx + (a.vz - b.vz) * dz);
    a.x -= out * dx; a.z -= out * dz; a.vx -= blow * dx; a.vz -= blow * dz;
    b.x += out * dx; b.z += out * dz; b.vx += blow * dx; b.vz += blow * dz;
}

// ------------------------------------------------------------ sticks

// how far down the shaft points when the aim points down by this many degrees: BEND as a sum of hinges
FN real bend(real low) {
    const real at[P_KNOTS] = P_AT, by[P_KNOTS] = P_BY;
    real a = low;
    for (int k = 0; k < P_KNOTS; k++) a += hi(0, low - at[k]) * by[k];
    return a;
}

// a stick that is aimed steeper than 50 degrees points out to the side of its hand, by so many degrees
FN real steep(real pitch) {
    const real at[P_STEPS] = P_FROM, by[P_STEPS] = P_MORE;
    real a = 0;
    for (int k = 0; k < P_STEPS; k++) a += hi(0, pitch - at[k]) * by[k];
    return a;
}

// what an aim asks of the blade and of the shaft, in the body frame
FN void target(const real *aim, const Frame &M, real height, real hand, bool low, V &g, V &z) {
    real p = aim[0] * P_RAD, y = aim[1] * P_RAD, cp = COS(p), sp = SIN(p), cy = COS(y), sy = SIN(y), o = y + hand * steep(aim[0]) * P_RAD;
    g = vec(P_LENGTH * cp * sy - hand * P_OFF, P_TOP - (low ? R(.08) : R(0)) - P_LENGTH * sp, P_LENGTH * cp * cy + P_AHEAD);
    V up = vec(M.r.y, M.u.y, M.f.y);
    g = g + up * hi(0, P_FLOOR - dot(g, up) - height);
    V a = out(M, vec(cp * SIN(o), -sp, cp * COS(o)));
    real flat = hyp(a.x, a.z), d = bend(ATAN2(-a.y, flat) / P_RAD) * P_RAD, level = COS(d) / hi(flat, R(1e-6));
    z = in(M, vec(a.x * level, -SIN(d), a.z * level));
}

// ------------------------------------------------------------ blades on the puck

struct Touch {                                                          // one blade near the puck during a step
    V N, J, AN, off, own, rub, shaft;                                   // N: direction of the push. J: lever of the puck's turn. own: speed of the spot of the blade, with a minus
    real gap, stiff, load, soft, room;
    int p;
};

// how a blow at the spot moves the blade (back), and how it turns the stick (turn)
FN void yields(const Touch &c, V k, V &back, V &turn) {
    V lay = c.shaft * dot(k, c.shaft), t = cross(c.off + c.shaft * C_HANDLE, k) * C_TWIST;
    back = lay * C_GIVEZ + (k - lay) * c.soft;
    turn = t - c.shaft * dot(t, c.shaft);
}

FN V loses(const Touch &c, V k) {                                       // how much of its speed the spot itself loses
    V back, turn;
    yields(c, k, back, turn);
    return back + cross(turn, c.off);
}

FN void meet(Man &m, V x, Touch &c) {
    const real EL[8] = C_EDGE_L, EU[8] = C_EDGE_U, WL[8] = C_WAY_L, WU[8] = C_WAY_U, LONG[8] = C_LONG;
    V face, lift, z = m.shaft;
    lie(z, m.c, m.s, face, lift);
    V middle = face * C_CF + lift * C_CU + z * C_CZ, along = z * P_COS + lift * P_SIN, up = lift * P_COS - z * P_SIN;
    V q = x - m.tip - middle;
    q.y += C_PY;
    const real rc = C_R - C_ROUND, pc = C_P - C_ROUND, lies = dot(q, face);
    if (m.side == 0) m.side = lies > 0 ? R(1) : R(-1);
    V near = q, on = q;
    real l = 0, u = 0;
    for (int k = 0; k < 8; k++) {                                       // nearest points of the two shapes, in turns
        l = dot(along, near); u = dot(up, near);
        real t[8], d2[8];
        int outside = 0, best = 0;
        for (int e = 0; e < 8; e++) {
            real a = l - EL[e], b = u - EU[e], side = WL[e] * b - WU[e] * a, raw = (a * WL[e] + b * WU[e]) / LONG[e];
            t[e] = clamp(raw, 0, 1);
            d2[e] = side * side / LONG[e] + (raw - t[e]) * (raw - t[e]) * LONG[e];
            outside |= side < 0;
        }
        for (int e = 1; e < 8; e++) if (d2[e] < d2[best]) best = e;
        if (outside) { l = EL[best] + t[best] * WL[best]; u = EU[best] + t[best] * WU[best]; }
        on = along * l + up * u;
        V e = on - q, old = near;
        real s = lo(1, rc / hi(hyp(e.x, e.z), R(1e-9)));
        near = q + vec(e.x * s, clamp(e.y, -pc, pc), e.z * s);
        V moved = near - old;
        if (k && dot(moved, moved) < P_STILL) break;
    }
    V d = near - on;
    real gap = size(d);
    if (gap < R(2e-4)) {                                                // the board cuts the puck, so push out through the face
        c.N = face * m.side;
        gap = m.side * lies - rc * hyp(face.x, face.z) - pc * ABS(face.y);
    } else {
        c.N = d * (1 / gap);
        m.side = lies > 0 ? R(1) : R(-1);
    }
    c.gap = gap - C_T - C_ROUND;
    c.shaft = z; c.soft = C_GIVE * (1 + C_GIVEL * l);
    c.off = middle + on;
    c.J = vec(on.z - q.z, 0, q.x - on.x);
    V face1, lift1, z1 = m.shaft1;
    lie(z1, m.c, m.s, face1, lift1);
    V spot1 = m.tip1 + face1 * C_CF + lift1 * C_CU + z1 * C_CZ + (z1 * P_COS + lift1 * P_SIN) * l + (lift1 * P_COS - z1 * P_SIN) * u;
    c.own = (m.tip + c.off - spot1) * (1 / DT);
    c.room = hi(0, c.gap) / DT;
    c.load = c.stiff = 0; c.rub = vec(0, 0, 0);
}

// the near blades and the ice share a few rounds of blows
FN void blows(Touch *t, int n, V x, V &v, real &w) {
    const real I = R(.5) * C_R * C_R * C_INERT, floor = (x.y - C_REST) / DT;
    real press = 0;
    for (int round = 0; round < P_ROUNDS; round++) {
        bool any = false;
        for (int k = 0; k < n; k++) {
            Touch &c = t[k];
            V r = v + c.J * w + c.own;                                  // speed of the puck's side against the spot of the blade
            real close = dot(r, c.N) + c.room;
            if (close >= 0 && c.load == 0) continue;
            any = true;
            if (c.stiff == 0) {
                c.AN = c.N + c.J * (dot(c.J, c.N) / I) + loses(c, c.N);
                c.stiff = 1 / dot(c.N, c.AN);
            }
            real now = hi(0, c.load - close * c.stiff), add = now - c.load;
            const real turned = w + dot(c.J, c.N) * add / I;
            r = r + c.AN * add - c.J * ((1 - C_ARM) * turned);          // the rub works with a shorter lever
            r = r - c.N * dot(r, c.N);                                  // then the part along the face, up to MU times the push
            V a = r * (1 / hi(size(r), R(1e-9)));
            real spin = C_ARM * dot(c.J, a);
            V want = c.rub - r * (1 / hi(1, dot(a, a) + spin * spin / I + dot(a, loses(c, a))));
            want = want * lo(1, C_MU * now / hi(size(want), R(1e-9)));
            V rub = want - c.rub, blow = c.N * add + rub;
            v = v + blow; w = turned + C_ARM * dot(c.J, rub) / I; c.own = c.own + loses(c, blow);
            c.load = now; c.rub = want;
        }
        real more = hi(0, press - v.y - floor) - press;
        press += more; v.y += more;
        if (!any && more == 0) break;
    }
}

// ------------------------------------------------------------ goalies, boards and nets

// a blow against a goalie who moves at u. N points at the puck
FN void push(V &v, real &w, V N, V u) {
    const real turn = R(.5) * C_RIM * C_RIM * C_INERT, rx = -N.x * C_RIM, rz = -N.z * C_RIM;
    V rel = v + vec(w * rz, 0, -w * rx) - u;
    real un = dot(rel, N);
    if (un >= 0) return;
    V slip = rel - N * un;
    real j = -(1 + C_E_GOALIE) * un, pace = size(slip);
    V t = slip * (1 / hi(pace, R(1e-9)));
    real arm = rz * t.x - rx * t.z;
    V blow = N * j - t * lo(C_MU_GOALIE * j, pace / (1 + arm * arm / turn));
    v = v + blow; w += (rz * blow.x - rx * blow.z) / turn;
}

FN void saves(const Man *man, int count, V &old, V &x, V &v, real &w) {      // a goalie is two to four boxes that move with him
    const real BOX[2][P_BOXES][2][3] = P_BOX;
    if (ABS(x.z) <= 33) return;
    for (int k = 1; k <= 4; k++) {
        const real part = k * R(.25), back = 1 - part;
        V spot = old + (x - old) * part;
        bool hit = false;
        for (int j = 0; j < count; j++) {
            const Man &m = man[j];
            if (!m.keep || ABS(spot.x - m.x) > 3 || ABS(spot.z - m.z) > 3) continue;
            const real px = back * m.x0 + part * m.x, pz = back * m.z0 + part * m.z;
            real fx, fz;
            heading(m.m, fx, fz);
            for (int b = 0; b < (m.down ? P_BOXES : 2); b++) {
                const real *mid = BOX[m.down][b][0], *half = BOX[m.down][b][1];
                real dx = spot.x - px, dz = spot.z - pz;
                V a = vec(dx * fz - dz * fx - mid[0], spot.y - mid[1], dx * fx + dz * fz - mid[2]);
                V e = vec(a.x - clamp(a.x, -half[0], half[0]), a.y - clamp(a.y, -half[1], half[1]), a.z - clamp(a.z, -half[2], half[2]));
                real far = size(e), deep = P_NEAR - far;
                if (far >= P_NEAR) continue;
                if (far > R(1e-6)) e = e * (1 / far); else { e = vec(0, 0, 1); deep = half[2] - a.z + P_NEAR; }
                V N = vec(e.x * fz + e.z * fx, e.y, e.z * fz - e.x * fx);
                push(v, w, N, vec((m.x - m.x0) * (1 / DT), 0, (m.z - m.z0) * (1 / DT)));
                spot = spot + N * lo(deep, R(.05));
                hit = true;
            }
        }
        if (hit) {
            old = spot;
            x = spot + v * (back * DT);
            x.y = hi(x.y, C_REST);
            return;
        }
    }
}

// the net seen from above: is this place behind the mesh, how far is the mesh, and the way out through it. px and d: beside the middle and behind the posts. The mesh leans in with the height
FN bool within(real px, real d, real y, real &gap, real &nx, real &nz) {
    const real MX[P_PIECES + 1] = P_MESH_X, MZ[P_PIECES + 1] = P_MESH_Z, high = clamp(y, 0, P_BAR), less = 1 - P_NARROW1 * high, slim = 1 - P_NARROW0 * high;
    bool in = d > 0;
    real best = R(1e9);
    for (int k = 0; k < P_PIECES; k++) {
        real x0 = MX[k] * slim, z0 = MZ[k] * less, ex = MX[k + 1] * slim - x0, ez = MZ[k + 1] * less - z0, qx = px - x0, qz = d - z0;
        in = in && ex * qz > ez * qx;
        real t = clamp((qx * ex + qz * ez) / (ex * ex + ez * ez), 0, 1);
        qx -= t * ex; qz -= t * ez;
        real g = qx * qx + qz * qz;
        if (g < best) { best = g; nx = qx; nz = qz; }
    }
    gap = SQRT(best);
    real k = (in ? -1 : 1) / hi(gap, R(1e-9));
    nx *= k; nz *= k;
    return in;
}
// has it come through the mouth of the net, or was it in there already? Then the mesh holds it inside, otherwise outside
FN bool caught(V was, V a) {
    real d0 = ABS(was.z) - P_DEEP, d1 = ABS(a.z) - P_DEEP, g, nx, nz;
    if (was.y >= P_BAR) return false;
    if (d0 > 0) return within(ABS(was.x), d0, was.y, g, nx, nz);
    return ABS(was.x + (a.x - was.x) * (d1 > d0 ? -d0 / (d1 - d0) : R(0))) < P_POST;
}
// where the puck is inside a pipe, then where it is inside the roof or the mesh of the net: the way out and how far. was: where it was just before
FN bool frame(bool pipes, V was, V a, V &N, real &deep) {
    real sx = sign(a.x), sz = sign(a.z), px = ABS(a.x), d = ABS(a.z) - P_DEEP, up = a.y - P_BAR;
    if (!(d > R(-.4) && ABS(a.z) < P_NET + R(1.8) && px < R(2.2) && up < R(.3))) return false;
    real off = px - P_POST, far = hi(hyp(off, d), R(1e-9));
    if (pipes && up < P_PIPE && far < P_ROUND + P_PIPE) {               // a post
        N = vec(off / far * sx, 0, d / far * sz); deep = P_ROUND + P_PIPE - far;
        return true;
    }
    if (pipes && px < P_POST) {                                         // the bar
        real b = hi(0, ABS(d) - R(.8) * P_ROUND), c = hi(0, ABS(up) - P_FLAT), g = hyp(b, c);
        if (g < P_PIPE) {
            N = b > 0 ? vec(0, c * sign(up) / g, b * sign(d) / g * sz) : c > 0 ? vec(0, P_SLOPE1 * sign(up), P_SLOPE0 * sign(d) * sz) : vec(0, 0, sign(d) * sz); deep = P_PIPE - g;
            return true;
        }
    }
    if (pipes || d <= 0 || up >= P_FLAT) return false;
    real gap, nx, nz;
    const bool in = within(px, d, a.y, gap, nx, nz), held = caught(was, a);
    if (in && (held ? up > -P_FLAT : up >= 0 || was.y >= P_BAR)) {      // the roof. It leans back a little, so that no puck lies there for ever
        N = held ? vec(0, -1, 0) : vec(0, P_SLOPE1, P_SLOPE0 * sz); deep = held ? P_FLAT + up : P_FLAT - up;
        return true;
    }
    if (up >= 0) return false;
    deep = P_ROUND - (in == held ? gap : -gap);                         // the mesh, from the side on which the puck has been
    if (deep <= 0) return false;
    real k = held ? R(-1) : R(1);
    N = vec(nx * k * sx, 0, nz * k * sz);
    return true;
}
// boards and nets hold a blade back: its middle gets a little behind the boards and not through the mesh. Says whether it was held
FN bool holds(V was, V &a) {
    real nx, nz, deep = boards(a.x, a.z, nx, nz) + P_PAST, d = ABS(a.z) - P_DEEP;
    bool hit = deep < 0;
    if (hit) { a.x += nx * deep; a.z += nz * deep; }
    if (d <= 0 || d > R(2.2) || ABS(a.x) > R(2) || a.y >= P_BAR) return hit;
    real gap;
    const bool in = within(ABS(a.x), d, a.y, gap, nx, nz);
    if (in == caught(was, a)) return hit;
    if (in && was.y >= P_BAR) { a.y = P_BAR; return true; }
    real k = (in ? 1 : -1) * (gap + R(.01));
    a.x += k * nx * sign(a.x); a.z += k * nz * sign(a.z);
    return true;
}
// boards, pipes, roof and mesh at three points of the way. Returns 1 or -1 for a goal
FN real fixed(V old, V &x, V &v) {
    V go = x - old;
    if (ABS(x.z) < P_LONG - P_CORNER && ABS(x.x) < P_WIDE - P_CORNER && ABS(old.z) < P_LONG - P_CORNER && ABS(old.x) < P_WIDE - P_CORNER) return 0;
    for (int k = 1; k <= 3; k++) {
        real part = k * R(1. / 3), nx, nz;
        V was = old + go * (part - R(1. / 3)), spot = old + go * part, N;
        real deep = P_TURN - boards(spot.x, spot.z, nx, nz);
        if (deep > 0) {
            N = vec(-nx, 0, -nz);
            v = v - N * ((1 + P_BACK) * lo(0, dot(v, N)));
            x = spot + N * deep + v * ((1 - part) * DT);
            x.y = hi(x.y, C_REST);
            return 0;
        }
        if (!(ABS(spot.z) > P_DEEP - R(.4) && ABS(spot.z) < P_NET + R(1.8) && ABS(spot.x) < R(2.2) && spot.y < P_BAR + R(.3))) continue;
        bool hit = false;
        for (int j = 0; j < 2; j++) if (frame(j == 0, was, spot, N, deep)) {
            v = v - N * lo(0, dot(v, N));
            spot = spot + N * deep;
            hit = true;
        }
        if (ABS(spot.z) >= P_NET && spot.y < P_BAR && caught(was, spot)) return sign(spot.z);
        if (hit) {                                                      // the rest of the way goes on from here
            go = v * DT; old = spot - go * part;
            x = old + go;
            x.y = hi(x.y, C_REST);
        }
    }
    return 0;
}

// ------------------------------------------------------------ one decision of one rink

// u: for every player strafe drive sprint slide stop roll pitch yaw, for goalies also two pads, lean and dash, then 1 where the wrist jumps to its aim
FN void decide(Rink &s, const real *u, int n, unsigned chance, bool noise, bool bump) {
    if (s.score != 0) return;                                           // after a goal a rink waits
    Man man[MEN];
    int count = 0;
    for (int p = 0; p < MEN; p++) if (s.here[p] > 0) {
        Man &m = man[count++];
        const real *c = u + 13 * p;
        for (int i = 0; i < 14; i++) { s.film[0][p][i] = s.film[1][p][i]; s.film[1][p][i] = s.film[2][p][i]; s.film[2][p][i] = s.now[p][i]; }
        m.p = p; m.keep = p % 5 == 4;
        m.strafe = RINT(c[0]); m.drive = RINT(c[1]); m.sprint = RINT(c[2]); m.slide = RINT(c[3]); m.stop = RINT(c[4]); m.step = c[10];
        m.down = m.slide > 0; m.turned = m.down != (s.keys[3][p] > 0);
        m.x = s.place[0][p]; m.z = s.place[1][p]; m.vx = s.place[2][p]; m.vz = s.place[3][p]; m.yaw = s.place[4][p]; m.turn = s.place[5][p]; m.a = s.place[6][p]; m.b = s.place[7][p];
        m.m.r = vec(s.frame[p][0]); m.m.u = vec(s.frame[p][1]); m.m.f = vec(s.frame[p][2]);
        m.wood.r = vec(s.wood[p][0]); m.wood.u = vec(s.wood[p][1]); m.wood.f = m.shaft = vec(s.wood[p][2]);
        m.spin = vec(s.spin[p]); m.rate = vec(s.rate[p]); m.tip = vec(s.tip[p]); m.side = s.face[p]; m.roll = s.keys[5][p];
        for (int k = 0; k < 2; k++) {
            m.aim1[k] = vec(s.goals[1][p][0][k], s.goals[1][p][1][k], s.goals[1][p][2][k]); m.aim2[k] = vec(s.goals[0][p][0][k], s.goals[0][p][1][k], s.goals[0][p][2][k]);
            for (int i = 0; i < 3; i++) m.last[k][i] = vec(s.past[p][3 * i][k], s.past[p][3 * i + 1][k], s.past[p][3 * i + 2][k]);
            m.took[k] = vec(s.past[p][9][k], s.past[p][10][k], s.past[p][11][k]);
        }
        if (!m.keep) {
            if (m.down || !(s.bar[p] > (s.keys[2][p] > 0 ? R(0) : R(.25)))) m.sprint = 0;
        } else if (m.down && RINT(c[11]) != 0 && s.dashed[p] > R(.3) && s.bar[p] > R(.1)) {       // a goalie on his knees pushes himself to the side
            real fx, fz, dash = K_dash(1) * RINT(c[11]);
            heading(m.m, fx, fz);
            m.vx += dash * fz; m.vz -= dash * fx; s.dashed[p] = 0;
        }
        s.touch[p] = 0;
    }
    s.time += R(1. / 30); s.remaining -= R(1. / 30);
    V x = vec(s.x), v = vec(s.v);
    real w = s.w, from[MEN][2];
    const real gain = P_W6 * DT;
    for (int j = 0; j < count; j++) for (int k = 0; k < 2; k++) from[j][k] = s.aim[man[j].p][k];
    for (int i = 1; i <= n && s.score == 0; i++) {
        // skating, then other players, boards and nets
        for (int j = 0; j < count; j++) {
            Man &m = man[j];
            m.x0 = m.x; m.z0 = m.z; m.vx0 = m.vx; m.vz0 = m.vz; m.m0 = m.m; m.spin0 = m.spin;
            s.bar[m.p] = clamp(s.bar[m.p] + (m.sprint > 0 ? R(-.714) : R(.10)) * DT, 0, 1);
            if (m.keep) guard(s, m); else stride(s, m);
            m.turned = false;
        }
        if (bump) for (int j = 0; j < count; j++) for (int k = j + 1; k < count; k++) if (ABS(man[j].x - man[k].x) < 2 && ABS(man[j].z - man[k].z) < 2) apart(man[j], man[k]);
        for (int j = 0; j < count; j++) solid(man[j]);
        // the puck falls and slows down
        V old = x;
        v.y -= C_G * DT;
        real fast = hi(0, size(v) - P_FAST0);
        v = v * (1 - DT * (C_DRAG + P_FAST1 * fast * fast * fast)); w *= 1 - C_DRAG * DT;
        const real moves = R(.9) + DT * size(v);
        Touch near[MEN];
        int some = 0;
        for (int j = 0; j < count; j++) {
            Man &m = man[j];
            const int p = m.p;
            const real *c = u + 13 * p, share = c[12] > 0 ? R(1) : R(i) / n, low[2] = {P_LOW0, P_LOW1}, high[2] = {P_HIGH0, P_HIGH1};
            real seen[2];
            for (int k = 0; k < 2; k++) {                               // where the aim points now. The mouse moves in tenths of a degree, a roll goes one step at a time
                real &aim = s.aim[p][k], &slow = s.slow[p][k];
                aim = clamp(aim + RINT((from[j][k] + (c[6 + k] - from[j][k]) * share - aim) * 10) * R(.1), low[k], high[k]);
                real go = clamp(P_FOLLOW * (aim - slow), -P_MOST, P_MOST);                         // a jump of the wrist is not a jump of the stick
                seen[k] = slow + go / P_FOLLOW;
                slow += go;
            }
            m.roll += clamp(RINT(c[5]) - m.roll, -1, 1);
            m.c = COS(m.roll * R(12.5) * P_RAD); m.s = SIN(m.roll * R(12.5) * P_RAD);
            V g[2], y[2];
            target(seen, m.m, s.height[p], s.hand[p], m.keep && m.down, g[0], g[1]);
            // the spring in the turning and leaning frame of his body
            const V e = in(m.m0, m.spin0), de = in(m.m0, m.spin - m.spin0), rush = in(m.m0, vec(m.vx - m.vx0, 0, m.vz - m.vz0));
            for (int k = 0; k < 2; k++) {
                V y1 = m.last[k][0], y2 = m.last[k][1];
                y[k] = y1 * P_W0 + y2 * P_W1 + m.last[k][2] * P_W2 + g[k] * P_W3 + m.aim1[k] * P_W4 + m.aim2[k] * P_W5 + m.took[k] * DT
                     - (cross(e, cross(e, y1)) * DT + cross(de, y1) + cross(e, y1 - y2) * 2) * gain;
                m.aim2[k] = m.aim1[k]; m.aim1[k] = g[k];
            }
            m.spot = vec(m.x, s.height[p], m.z);
            m.tip1 = out(m.m, y[0] - rush * gain) + m.spot; m.shaft1 = unit(out(m.m, y[1]));
            if (holds(m.tip, m.tip1)) {                                 // a stick that is held back pushes its man
                V want = out(m.m, g[0]) + m.spot - m.tip1;
                m.vx -= P_HELD * want.x * DT; m.vz -= P_HELD * want.z * DT;
            }
            V away = m.tip - x, step = m.tip1 - m.tip;
            real reach = moves + size(step);
            if (dot(away, away) > reach * reach) { m.side = 0; continue; }
            Touch &t = near[some++];
            t.p = j;
            meet(m, x, t);
        }
        V squeezed = vec(0, 0, 0), took[MEN][2];
        if (some) blows(near, some, x, v, w);
        else v.y = hi(v.y, (C_REST - x.y) / DT);                        // the ice holds the puck
        for (int k = 0; k < some; k++) {
            Touch &t = near[k];
            const int p = man[t.p].p;
            took[k][0] = took[k][1] = vec(0, 0, 0);
            if (t.load <= 0) continue;
            V blow = t.N * t.load + t.rub, back, turn;
            if (t.gap < 0) {                                            // an overlap is squeezed out bit by bit: both move, but the puck gets no speed
                V more = t.N * lo(-C_SQUEEZE * t.gap / DT, C_MAXB);
                blow = blow + more; squeezed = squeezed + vec(more.x, 0, more.z) * DT;
            }
            yields(t, blow, back, turn);
            took[k][0] = back; took[k][1] = cross(turn, man[t.p].shaft1);
            s.touch[p] = hi(s.touch[p], t.load * P_MASS);
            if (noise) {
                real a, b, c, d;
                unsigned h = chance + 8191u * (unsigned)(i * 16 + p);
                normal(h, a, b); normal(h, c, d);
                real j = C_NOISE0 * t.load, l = C_NOISE1 * lo(1, 5 * t.load);
                v.x += j * a + l * c; v.z += j * b + l * d;
            }
        }
        x = x + v * DT + squeezed;
        if (x.y < C_REST) { x.y = C_REST; v.y = hi(0, v.y); }
        for (int j = 0, k = 0; j < count; j++) {                        // blades after the blow, and how the stick has turned
            Man &m = man[j];
            V tip = m.tip1, shaft = m.shaft1, lost[2];
            lost[0] = lost[1] = vec(0, 0, 0);
            if (k < some && near[k].p == j) {
                lost[0] = took[k][0]; lost[1] = took[k][1]; k++;
                tip = tip - lost[0] * DT; shaft = unit(shaft - lost[1] * DT);
            }
            put(s.speed[m.p], (tip - m.tip) * (1 / DT));
            Frame wood;
            wood.f = shaft; lie(shaft, 1, 0, wood.r, wood.u);
            V rate = (cross(m.wood.r, wood.r) + cross(m.wood.u, wood.u) + cross(m.wood.f, wood.f)) * (R(.5) / DT);
            m.rate = vec(clamp(rate.x, -22, 22), clamp(rate.y, -22, 22), clamp(rate.z, -22, 22));
            m.wood = wood; m.tip = tip; m.shaft = shaft;
            for (int c = 0; c < 2; c++) {
                m.last[c][2] = m.last[c][1]; m.last[c][1] = m.last[c][0]; m.last[c][0] = in(m.m, c ? shaft : tip - m.spot); m.took[c] = in(m.m, lost[c]);
            }
        }
        saves(man, count, old, x, v, w);
        s.score = fixed(old, x, v);
    }
    // back into the row
    put(s.x, x); put(s.v, v); s.w = w;
    for (int j = 0; j < count; j++) {
        Man &m = man[j];
        const int p = m.p;
        if (!m.keep) {                                                  // rounding must not wear his axes out
            real fx, fz;
            m.m.u = unit(m.m.u); m.m.r = unit(m.m.r - m.m.u * dot(m.m.r, m.m.u)); m.m.f = cross(m.m.r, m.m.u);
            heading(m.m, fx, fz);
            m.yaw = ATAN2(fx, fz); m.turn = m.spin.y; m.a = m.m.u.x * fx + m.m.u.z * fz; m.b = m.m.u.x * fz - m.m.u.z * fx;
        }
        s.place[0][p] = m.x; s.place[1][p] = m.z; s.place[2][p] = m.vx; s.place[3][p] = m.vz; s.place[4][p] = m.yaw; s.place[5][p] = m.turn; s.place[6][p] = m.a; s.place[7][p] = m.b;
        s.keys[0][p] = m.strafe; s.keys[1][p] = m.drive; s.keys[2][p] = m.sprint; s.keys[3][p] = m.slide; s.keys[4][p] = m.stop; s.keys[5][p] = m.roll;
        put(s.frame[p][0], m.m.r); put(s.frame[p][1], m.m.u); put(s.frame[p][2], m.m.f); put(s.wood[p][0], m.wood.r); put(s.wood[p][1], m.wood.u); put(s.wood[p][2], m.wood.f);
        put(s.spin[p], m.spin); put(s.rate[p], m.rate); put(s.tip[p], m.tip); s.face[p] = m.side;
        for (int k = 0; k < 2; k++) {
            real g[2][3], y[4][3];
            put(g[0], m.aim2[k]); put(g[1], m.aim1[k]); put(y[3], m.took[k]);
            for (int i = 0; i < 3; i++) put(y[i], m.last[k][i]);
            for (int c = 0; c < 3; c++) { s.goals[0][p][c][k] = g[0][c]; s.goals[1][p][c][k] = g[1][c]; for (int i = 0; i < 4; i++) s.past[p][3 * i + c][k] = y[i][c]; }
        }
        real h = hi(hyp(m.m.f.x, m.m.f.z), R(1e-9)), *o = s.now[p];     // what the others see of him
        o[0] = m.x; o[1] = m.z; o[2] = m.vx; o[3] = m.vz; o[4] = m.m.f.x / h; o[5] = m.m.f.z / h; o[6] = s.bar[p];
        for (int k = 0; k < 3; k++) { o[7 + k] = s.tip[p][k]; o[10 + k] = s.speed[p][k]; }
        o[13] = 0;
    }
}

// ------------------------------------------------------------ what the skaters see: look() of see.py, number by number

// the boards as the sensors of the game believe them. The true ones stand closer
FN real wall(real x, real z, real &nx, real &nz) {
    real dx = x - clamp(x, -9, 9), dz = z - clamp(z, -33, 33), far = hyp(dx, dz), a = ABS(x) - 9, b = ABS(z) - 33;
    nx = far > 0 ? dx / hi(far, R(1e-4)) : a > b ? sign(x) : R(0);
    nz = far > 0 ? dz / hi(far, R(1e-4)) : a > b ? R(0) : sign(z);
    return R(13.5) - lo(hi(a, b), 0) - far;
}

struct Seen { real x, z, vx, vz, tx, tz, speed, reach, away, fallen, first; };       // another player three decisions ago

FN void other(const Seen *a, real x, real z, real fx, real fz, real *o) {
    if (!a) {
        for (int k = 0; k < 12; k++) o[k] = k == 2 || k == 8 || k == 9 ? R(120) : R(0);
        return;
    }
    real dx = a->x - x, dz = a->z - z, tx = a->tx - x, tz = a->tz - z;
    o[0] = dx * fz - dz * fx; o[1] = dx * fx + dz * fz; o[2] = hyp(dx, dz); o[3] = a->speed;
    o[4] = a->vx * fz - a->vz * fx; o[5] = a->vx * fx + a->vz * fz; o[6] = tx * fz - tz * fx; o[7] = tx * fx + tz * fz;
    o[8] = a->reach; o[9] = a->away; o[10] = a->fallen; o[11] = a->first;
}

FN void glance(const Rink &s, Seen *seen) {                             // all ten as they were three decisions ago, and how far their sticks are from the puck now
    const V x = vec(s.x);
    for (int p = 0; p < MEN; p++) if (s.here[p] > 0) {
        const real *b = s.film[0][p];
        Seen &a = seen[p];
        a.x = b[0]; a.z = b[1]; a.vx = b[2]; a.vz = b[3]; a.tx = b[7]; a.tz = b[9]; a.speed = hyp(b[2], b[3]);
        a.reach = size(vec(b[7], b[8], b[9]) - x); a.away = hyp(b[0] - x.x, b[1] - x.z); a.fallen = b[13]; a.first = s.who[p] == 1;
    }
}

// the 152 numbers of one skater. few: only the 44 about himself, the puck and the rink, and the distances of the nearest mate, the nearest rival and both goalies
FN void sight(const Rink &s, const Seen *seen, int p, bool few, real *o) {
    const V x = vec(s.x), v = vec(s.v);
    const int home = p < 5 ? 0 : 5;
    const real *b = s.now[p], side = p < 5 ? R(1) : R(-1), long_ = hi(hyp(b[4], b[5]), R(1e-4)), fx = b[4] / long_, fz = b[5] / long_;
    const real vx = b[2], vz = b[3], dx = x.x - b[0], dz = x.z - b[1], far = hyp(dx, dz), tx = b[7] - b[0], tz = b[9] - b[1];
    real nx, nz, near = 120, theirs = 120, ours = 120, clear = wall(b[0], b[1], nx, nz);
    const real gap = size(vec(x.x - b[7], x.y - b[8], x.z - b[9])), slip = hyp(vx - v.x, vz - v.z);
    // mates and rivals, the nearest first
    int order[2][4], many[2] = {0, 0};
    real at[2][4];
    for (int q = 0; q < MEN; q++) {
        if (q == p || q % 5 == 4 || !(s.here[q] > 0)) continue;
        int foe = (q < 5) != (p < 5), k = many[foe]++;
        real d = hyp(seen[q].x - b[0], seen[q].z - b[1]);
        for (; k > 0 && at[foe][k - 1] > d; k--) { at[foe][k] = at[foe][k - 1]; order[foe][k] = order[foe][k - 1]; }
        at[foe][k] = d; order[foe][k] = q;
        if (foe) { near = lo(near, d); theirs = lo(theirs, seen[q].reach); } else ours = lo(ours, seen[q].reach);
    }
    int k = 0;
    o[k++] = s.time; o[k++] = s.remaining; o[k++] = hyp(vx, vz); o[k++] = vx * fz - vz * fx; o[k++] = vx * fx + vz * fz; o[k++] = b[6];
    o[k++] = s.keys[2][p]; o[k++] = s.keys[3][p]; o[k++] = s.keys[4][p]; o[k++] = b[13]; o[k++] = s.hand[p];
    o[k++] = b[0] * side; o[k++] = b[1] * side; o[k++] = -fx * side; o[k++] = fz * side;
    o[k++] = dx * fz - dz * fx; o[k++] = dx * fx + dz * fz; o[k++] = far; o[k++] = x.y; o[k++] = v.x * fz - v.z * fx; o[k++] = v.x * fx + v.z * fz; o[k++] = v.y;
    o[k++] = hyp(v.x, v.z); o[k++] = (dx * (vx - v.x) + dz * (vz - v.z)) / hi(far, R(.05));
    o[k++] = tx * fz - tz * fx; o[k++] = tx * fx + tz * fz; o[k++] = b[8]; o[k++] = b[10] * fz - b[12] * fx; o[k++] = b[10] * fx + b[12] * fz; o[k++] = gap;
    for (int way = 1; way >= -1; way -= 2) {
        real gx = -b[0], gz = way * side * R(40.25924) - b[1];
        o[k++] = gx * fz - gz * fx; o[k++] = gx * fx + gz * fz; o[k++] = hyp(gx, gz);
    }
    o[k++] = clear; o[k++] = nx * fz - nz * fx; o[k++] = nx * fx + nz * fz; o[k++] = vx * nx + vz * nz;
    o[k++] = gap < R(.88) && slip < 8 && x.y < R(.5); o[k++] = near; o[k++] = theirs; o[k++] = ours;
    if (few) {
        const int keep = 9 - home, own = 4 + home;
        o[46] = many[0] ? at[0][0] : R(120); o[82] = near;
        o[130] = s.here[keep] > 0 ? hyp(seen[keep].x - b[0], seen[keep].z - b[1]) : R(120); o[142] = s.here[own] > 0 ? hyp(seen[own].x - b[0], seen[own].z - b[1]) : R(120);
        return;
    }
    for (int j = 0; j < 3; j++, k += 12) other(j < many[0] ? seen + order[0][j] : 0, b[0], b[1], fx, fz, o + k);
    for (int j = 0; j < 4; j++, k += 12) other(j < many[1] ? seen + order[1][j] : 0, b[0], b[1], fx, fz, o + k);
    for (int j = 0; j < 2; j++, k += 12) {
        int q = j == 0 ? 9 - home : 4 + home;
        other(s.here[q] > 0 ? seen + q : 0, b[0], b[1], fx, fz, o + k);
    }
}

FN void view(const Rink &s, real *o) {                                  // 8 skaters, 152 numbers each
    Seen seen[MEN];
    glance(s, seen);
    for (int seat = 0; seat < 8; seat++, o += 152) {
        const int p = seat < 4 ? seat : seat + 1;
        if (s.here[p] > 0) sight(s, seen, p, false, o); else for (int k = 0; k < 152; k++) o[k] = 0;
    }
}

// ------------------------------------------------------------ all rinks

FN unsigned first(int seed, int t, int r) {
    unsigned h = (unsigned)seed * 2654435761u + (unsigned)t;
    h = roll(h) ^ (unsigned)r * 0x85ebca6bu;
    return roll(h);
}

#ifdef __CUDACC__
extern "C" __global__ void play(real *rows, const real *u, int from, int to, int n, int t, int seed, int noise, int bump) {
    int r = from + blockIdx.x * blockDim.x + threadIdx.x;
    if (r < to) decide(((Rink *)rows)[r], u + r * 13 * MEN, n, first(seed, t, r), noise, bump);
}
extern "C" __global__ void look(const real *rows, real *out, int from, int to) {
    int r = from + blockIdx.x * blockDim.x + threadIdx.x;
    if (r < to) view(((const Rink *)rows)[r], out + r * 8 * 152);
}
#else
extern "C" int size_of_rink() { return sizeof(Rink) / sizeof(real); }
extern "C" void play(real *rows, const real *u, int from, int to, int n, int t, int seed, int noise, int bump) {
    for (int r = from; r < to; r++) decide(((Rink *)rows)[r], u + r * 13 * MEN, n, first(seed, t, r), noise, bump);
}
extern "C" void look(const real *rows, real *out, int from, int to) {
    for (int r = from; r < to; r++) view(((const Rink *)rows)[r], out + r * 8 * 152);
}
#endif
