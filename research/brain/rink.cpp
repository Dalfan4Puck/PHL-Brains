// The laws of rink.py once more, for one rink at a time. fast.py builds this file on the spot: with the compiler of the machine for a processor,
// with PyTorch's own CUDA compiler for a graphics card. It puts all numbers (C_ for the contact, K_ for skating, P_ for places) in front of it.
// tests/test_brain_rink.py compares it with rink.py. Whoever changes a law changes it in both.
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
    real place[8][MEN], bar[MEN], height[MEN], swing[MEN], since[MEN], lateral[MEN], dashed[MEN], keys[6][MEN], aim[MEN][2], slow[MEN][2], goals[2][MEN][3][2], past[MEN][12][2];
    real tip[MEN][3], wood[MEN][3][3], rate[MEN][3], speed[MEN][3], hand[MEN], who[MEN], here[MEN], x[3], v[3], w, face[MEN], score, time, remaining, touch[MEN];
    real now[MEN][14], film[3][MEN][14];
};

struct Man {                                                            // one player during a decision
    Frame m;
    V tip, shaft, tip1, shaft1, last[2][3], took[2], aim1[2], aim2[2], spot;      // last: his last three places of blade and shaft in the body frame. took: what the last blow took
    real aim[2], roll, side, c, s;
};

// ------------------------------------------------------------ skating

FN void skate(Rink &s, int p, const real *u, int n, real way[5][8]) {
    const int keep = p % 5 == 4;
    real strafe = RINT(u[0]), drive = RINT(u[1]), sprint = RINT(u[2]), slide = RINT(u[3]), stop = RINT(u[4]), dash = RINT(u[11]);
    real x = s.place[0][p], z = s.place[1][p], vx = s.place[2][p], vz = s.place[3][p], yaw = s.place[4][p], turn = s.place[5][p], a = s.place[6][p], b = s.place[7][p];
    real swing = s.swing[p], since = s.since[p], lateral = s.lateral[p], dashed = s.dashed[p], fx = SIN(yaw), fz = COS(yaw), ux0 = fx * a + fz * b, uz0 = fz * a - fx * b;
    const bool down = slide > 0, halt = stop > 0, same = down == (s.keys[3][p] > 0);
    if (!keep) {
        if (down || !(s.bar[p] > (s.keys[2][p] > 0 ? R(0) : R(.25)))) sprint = 0;
    } else if (down && dash != 0 && dashed > R(.3) && s.bar[p] > R(.1)) {                  // a goalie on his knees pushes himself to the side
        vx += K_dash(keep) * dash * fz; vz -= K_dash(keep) * dash * fx; dashed = 0;
    }
    const bool fast = sprint > 0 && drive > 0, curl = drive > 0 && strafe != 0;
    for (int k = 0; k < 8; k++) way[0][k] = s.place[k][p];
    for (int i = 0; i < n; i++) {
        since = i == 0 && !same ? R(0) : lo(since + 1, 99);
        real top = down ? K_top1(keep) : K_top1(keep) + (K_top0(keep) - K_top1(keep)) * lo(1, since / K_settle(keep)), pull, fade = K_fade(keep);
        if (strafe * turn < 0) pull = (down ? K_brake1(keep) : K_brake0(keep)) * strafe;
        else if (strafe == 0) { pull = 0; fade = K_rest(keep); }
        else if (ABS(turn) > top) { pull = 0; fade = K_over(keep); }
        else pull = (down ? since < 15 ? K_gain2(keep) : K_gain1(keep) : K_gain0(keep)) * strafe;
        turn += (pull - fade * turn - K_recoil(keep) * swing) * DT;                         // a stick that swings one way turns its player the other way
        yaw += turn * DT; dashed += DT;
        lateral += K_lean(keep) * (down ? -lateral : u[10] - lateral);
        fx = SIN(yaw); fz = COS(yaw);
        real dx = fx, dz = fz;
        if (keep) { real line = yaw + lateral * R(1.5707963267948966); dx = SIN(line); dz = COS(line); }
        real ahead = vx * dx + vz * dz, side = vx * dz - vz * dx;
        if (down) {
            real glide = 1 - DT * (halt ? K_slide_stop(keep) : hi(K_slide(keep), K_fade0(keep) - K_fade1(keep) * dashed));
            ahead *= glide; side *= glide;
        } else {
            real power;
            if (drive * ahead < 0) power = curl && ahead < R(-.5) ? K_brake_turning(keep) : K_brake(keep);
            else if (ABS(ahead) >= K_top(keep)) power = fast ? K_sprint_over(keep) : R(0);
            else if (fast) power = hi(K_sprint(keep), K_start0(keep) - K_start1(keep) * ahead);
            else power = drive > 0 ? K_ahead(keep) : sprint > 0 ? K_back1(keep) : K_back0(keep);
            side = halt ? side * (1 - K_stop(keep) * DT) : side - clamp(side, -K_grip(keep) * DT, K_grip(keep) * DT);
            ahead += (power * drive - (K_drag(keep) + K_stop(keep) * stop) * ahead - (ahead > R(8.36) ? R(.22) : R(0))) * DT;
        }
        vx = ahead * dx + side * dz; vz = ahead * dz - side * dx;
        real go = vx * fx + vz * fz;
        a += P_LEAN0 * (P_LEAN1 * go - a); b += P_LEAN2 * (P_LEAN3 * go * turn - b);
        real ux = fx * a + fz * b, uz = fz * a - fx * b;
        x += vx * DT - P_HEART * (ux - ux0); z += vz * DT - P_HEART * (uz - uz0);
        ux0 = ux; uz0 = uz;
        real *q = way[i + 1];
        q[0] = x; q[1] = z; q[2] = vx; q[3] = vz; q[4] = yaw; q[5] = turn; q[6] = a; q[7] = b;
    }
    s.bar[p] = clamp(s.bar[p] + (sprint > 0 ? R(-.714) : R(.10)) * (n * DT), 0, 1);
    s.since[p] = since; s.lateral[p] = lateral; s.dashed[p] = dashed;
    s.keys[0][p] = strafe; s.keys[1][p] = drive; s.keys[2][p] = sprint; s.keys[3][p] = slide; s.keys[4][p] = stop;
}

// boards and nets stop the chests of players. q: x z vx vz, ux uz: how far the chest hangs over the skates
FN void solid(real *q, real ux, real uz) {
    real nx, nz, deep = boards(q[0] + ux, q[1] + uz, nx, nz) - P_NEARER;
    if (deep < 0) {
        real out = hi(0, nx * q[2] + nz * q[3]);
        q[0] += nx * deep; q[1] += nz * deep; q[2] -= out * nx; q[3] -= out * nz;
    }
    real cx = q[0] + ux, cz = q[1] + uz, end = cz > 0 ? R(1) : R(-1), s = sign(cx);
    real g0 = P_CAGE0 - ABS(cx), g1 = cz * end - P_CAGE1, g2 = P_CAGE2 - cz * end;
    if (g0 > 0 && g1 > 0 && g2 > 0) {
        if (g0 <= g1 && g0 <= g2) { q[0] += s * g0; q[2] = hi(0, s * q[2]) * s; }
        else if (g1 <= g2) { q[1] -= end * g1; q[3] = lo(0, q[3] * end) * end; }
        else { q[1] += end * g2; q[3] = hi(0, q[3] * end) * end; }
    }
}

// ------------------------------------------------------------ sticks

// how far down the shaft points when the aim points down by this many degrees: BEND as a sum of hinges
FN real bend(real low) {
    const real at[P_KNOTS] = P_AT, by[P_KNOTS] = P_BY;
    real a = low;
    for (int k = 0; k < P_KNOTS; k++) a += hi(0, low - at[k]) * by[k];
    return a;
}

// what an aim asks of the blade and of the shaft, in the body frame
FN void target(const real *aim, const Frame &M, real height, real hand, bool low, V &g, V &z) {
    real p = aim[0] * P_RAD, y = aim[1] * P_RAD, cp = COS(p), sp = SIN(p), cy = COS(y), sy = SIN(y);
    g = vec(P_LENGTH * cp * sy - hand * P_OFF, P_TOP - (low ? R(.08) : R(0)) - P_LENGTH * sp, P_LENGTH * cp * cy + P_AHEAD);
    V up = vec(M.r.y, M.u.y, M.f.y);
    g = g + up * hi(0, P_FLOOR - dot(g, up) - height);
    V a = out(M, vec(cp * sy, -sp, cp * cy));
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
            r = r + c.AN * add;
            r = r - c.N * dot(r, c.N);                                  // then the part along the face, up to MU times the push
            V a = r * (1 / hi(size(r), R(1e-9)));
            real spin = dot(c.J, a);
            V want = c.rub - r * (1 / hi(1, dot(a, a) + spin * spin / I + dot(a, loses(c, a))));
            want = want * lo(1, C_MU * now / hi(size(want), R(1e-9)));
            V blow = c.N * add + want - c.rub;
            v = v + blow; w += dot(c.J, blow) / I; c.own = c.own + loses(c, blow);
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

FN void saves(const Rink &s, V &old, V &x, V &v, real &w, int i, int n) {
    const real BOX[2][P_BOXES][2][3] = P_BOX;
    if (ABS(x.z) <= 33) return;
    const int p = x.z > 0 ? 9 : 4, state = s.keys[3][p] > 0;
    if (!(s.here[p] > 0)) return;
    real px = s.place[0][p], pz = s.place[1][p], vx = s.place[2][p], vz = s.place[3][p], fx = SIN(s.place[4][p]), fz = COS(s.place[4][p]);
    for (int k = 1; k <= 4; k++) {
        real part = k * R(.25), back = (1 - (i + part) / n) * R(1. / 30), near = R(1e9), deep = 0;
        V spot = old + (x - old) * part, d = vec(0, 0, 0);
        real dx = spot.x - px + back * vx, dz = spot.z - pz + back * vz, r = dx * fz - dz * fx, f = dx * fx + dz * fz;
        for (int b = 0; b < P_BOXES; b++) {
            const real *mid = BOX[state][b][0], *half = BOX[state][b][1];
            V a = vec(r - mid[0], spot.y - mid[1], f - mid[2]);
            V e = vec(a.x - clamp(a.x, -half[0], half[0]), a.y - clamp(a.y, -half[1], half[1]), a.z - clamp(a.z, -half[2], half[2]));
            real g = size(e);
            if (g < near) { near = g; d = e; deep = half[2] - a.z + C_RIM; }
        }
        if (near >= C_RIM) continue;
        if (near > R(1e-6)) { d = d * (1 / near); deep = C_RIM - near; } else d = vec(0, 0, 1);
        V N = vec(d.x * fz + d.z * fx, d.y, d.z * fz - d.x * fx);
        push(v, w, N, vec(vx, 0, vz));
        old = spot + N * lo(deep, R(.05));
        x = old + v * ((1 - part) * DT);
        x.y = hi(x.y, C_REST);
        return;
    }
}

// where the puck is inside a pipe, the roof or the mesh of the net: the way out and how far
FN bool frame(V a, V &N, real &deep) {
    const real MX[P_PIECES + 1] = P_MESH_X, MZ[P_PIECES + 1] = P_MESH_Z;
    real sx = sign(a.x), sz = sign(a.z), px = ABS(a.x), d = ABS(a.z) - P_DEEP, up = a.y - P_BAR;
    if (!(d > R(-.4) && ABS(a.z) < P_NET + R(1.8) && px < R(2.2) && up < R(.3))) return false;
    real off = px - P_POST, far = hi(hyp(off, d), R(1e-9));
    if (up < P_PIPE && far < P_ROUND + P_PIPE) {                        // a post
        N = vec(off / far * sx, 0, d / far * sz); deep = P_ROUND + P_PIPE - far;
        return true;
    }
    if (px < P_POST) {                                                  // the bar
        real b = hi(0, ABS(d) - R(.8) * P_ROUND), c = hi(0, ABS(up) - P_FLAT), g = hyp(b, c);
        if (g < P_PIPE) {
            N = g > R(1e-6) ? vec(0, c * sign(up) / g, b * sign(d) / g * sz) : vec(0, 0, sign(d) * sz); deep = P_PIPE - g;
            return true;
        }
    }
    real less = 1 - P_NARROW1 * a.y, slim = 1 - P_NARROW0 * a.y;
    if (up > R(-.1)) {                                                  // the roof
        if (!(px < P_ROOF0 && d > 0 && d < P_ROOF1 * less && ABS(up) < P_FLAT)) return false;
        N = vec(0, sign(up), 0); deep = P_FLAT - ABS(up);
        return true;
    }
    real best = R(1e9), gx = 0, gz = 0;
    for (int k = 0; k < P_PIECES; k++) {                                // the mesh
        real x0 = MX[k] * slim, z0 = MZ[k] * less, ex = MX[k + 1] * slim - x0, ez = MZ[k + 1] * less - z0, qx = px - x0, qz = d - z0;
        real t = clamp((qx * ex + qz * ez) / (ex * ex + ez * ez), 0, 1);
        qx -= t * ex; qz -= t * ez;
        real g = qx * qx + qz * qz;
        if (g < best) { best = g; gx = qx; gz = qz; }
    }
    real g = hi(SQRT(best), R(1e-9));
    if (g >= P_ROUND) return false;
    N = vec(gx / g * sx, 0, gz / g * sz); deep = P_ROUND - g;
    return true;
}

// boards, posts, bar, roof and mesh at three points of the way. Returns 1 or -1 for a goal
FN real fixed(V old, V &x, V &v) {
    V go = x - old;
    if (ABS(x.z) < P_LONG - P_CORNER && ABS(x.x) < P_WIDE - P_CORNER && ABS(old.z) < P_LONG - P_CORNER && ABS(old.x) < P_WIDE - P_CORNER) return 0;
    for (int k = 1; k <= 3; k++) {
        real part = k * R(1. / 3), nx, nz, back = P_BACK;
        V spot = old + go * part;
        real deep = P_TURN - boards(spot.x, spot.z, nx, nz), end = sign(spot.z), before = ABS(old.z + (part - R(1. / 3)) * go.z);
        V N = vec(-nx, 0, -nz);
        bool net = ABS(spot.z) > P_DEEP - R(.4) && ABS(spot.z) < P_NET + R(1.8) && ABS(spot.x) < R(2.2) && spot.y < P_BAR + R(.3), hit = deep > 0;
        if (!hit) { hit = frame(spot, N, deep); back = 0; }
        if (hit) {
            v = v - N * ((1 + back) * lo(0, dot(v, N)));
            spot = spot + N * deep;
        }
        if (net && before < P_NET && ABS(spot.z) >= P_NET && ABS(spot.x) < P_POST && spot.y < P_BAR) return end;
        if (hit) {
            x = spot + v * ((1 - part) * DT);
            x.y = hi(x.y, C_REST);
            return 0;
        }
    }
    return 0;
}

// ------------------------------------------------------------ one decision of one rink

FN void show(Rink &s, int p) {
    Frame M = axes(s.place[4][p], s.place[6][p], s.place[7][p]);
    real h = hi(hyp(M.f.x, M.f.z), R(1e-9)), *o = s.now[p];
    for (int k = 0; k < 4; k++) o[k] = s.place[k][p];
    o[4] = M.f.x / h; o[5] = M.f.z / h; o[6] = s.bar[p];
    for (int k = 0; k < 3; k++) { o[7 + k] = s.tip[p][k]; o[10 + k] = s.speed[p][k]; }
    o[13] = 0;
}

// u: for every player strafe drive sprint slide stop roll pitch yaw, for goalies also two pads, lean and dash, then 1 where the wrist jumps to its aim
FN void decide(Rink &s, const real *u, int n, unsigned chance, bool noise, bool bump) {
    if (s.score != 0) return;                                           // after a goal a rink waits
    int men[MEN], count = 0;
    for (int p = 0; p < MEN; p++) if (s.here[p] > 0) men[count++] = p;
    for (int j = 0; j < count; j++) for (int i = 0; i < 14; i++) {
        int p = men[j];
        s.film[0][p][i] = s.film[1][p][i]; s.film[1][p][i] = s.film[2][p][i]; s.film[2][p][i] = s.now[p][i];
    }
    s.time += R(1. / 30); s.remaining -= R(1. / 30);

    // skating, then boards, nets and other players. Their push is spread evenly over the steps
    real way[MEN][5][8], q[MEN][4], more[MEN][4], hang[MEN][2];         // hang: how far his chest hangs over his skates
    for (int j = 0; j < count; j++) {
        int p = men[j];
        skate(s, p, u + 13 * p, n, way[p]);
        real *e = way[p][n], fx = SIN(e[4]), fz = COS(e[4]);
        hang[p][0] = P_CHEST * (fx * e[6] + fz * e[7]); hang[p][1] = P_CHEST * (fz * e[6] - fx * e[7]);
        for (int k = 0; k < 4; k++) { q[p][k] = e[k]; more[p][k] = 0; }
        solid(q[p], hang[p][0], hang[p][1]);
    }
    if (bump) for (int j = 0; j < count; j++) for (int i = 0; i < j; i++) {
        int a = men[i], b = men[j];
        real dx = q[b][0] + hang[b][0] - q[a][0] - hang[a][0], dz = q[b][1] + hang[b][1] - q[a][1] - hang[a][1], g = hyp(dx, dz);
        if (g >= 2 * P_NEARER || g <= R(1e-6)) continue;
        dx /= g; dz /= g;
        real out = P_NEARER - g / 2, blow = P_SHARE * hi(0, (q[a][2] - q[b][2]) * dx + (q[a][3] - q[b][3]) * dz);
        more[a][0] -= out * dx; more[a][1] -= out * dz; more[a][2] -= blow * dx; more[a][3] -= blow * dz;
        more[b][0] += out * dx; more[b][1] += out * dz; more[b][2] += blow * dx; more[b][3] += blow * dz;
    }
    Man man[MEN];
    real high[MEN][2];
    for (int j = 0; j < count; j++) {
        int p = men[j];
        Man &m = man[p];
        for (int k = 0; k < 4; k++) {
            real push = q[p][k] + more[p][k] - way[p][n][k];
            for (int i = 1; i <= n; i++) way[p][i][k] += push * i / n;
        }
        for (int k = 0; k < 8; k++) s.place[k][p] = way[p][n][k];
        high[p][0] = s.height[p];
        s.height[p] = high[p][1] = high[p][0] + R(.5) * ((s.keys[3][p] > 0 ? p % 5 == 4 ? R(-.27) : R(-.02) : R(.035)) - high[p][0]);
        m.m = axes(way[p][0][4], way[p][0][6], way[p][0][7]);
        m.tip = vec(s.tip[p]); m.shaft = vec(s.wood[p][2]); m.side = s.face[p]; m.roll = s.keys[5][p];
        for (int c = 0; c < 2; c++) {
            m.aim1[c] = vec(s.goals[1][p][0][c], s.goals[1][p][1][c], s.goals[1][p][2][c]); m.aim2[c] = vec(s.goals[0][p][0][c], s.goals[0][p][1][c], s.goals[0][p][2][c]);
            for (int k = 0; k < 3; k++) m.last[c][k] = vec(s.past[p][3 * k][c], s.past[p][3 * k + 1][c], s.past[p][3 * k + 2][c]);
            m.took[c] = vec(s.past[p][9][c], s.past[p][10][c], s.past[p][11][c]);
        }
        s.touch[p] = 0;
    }

    // the steps of 10 ms
    V x = vec(s.x), v = vec(s.v);
    real w = s.w;
    const real gain = P_W6 * DT;
    for (int i = 1; i <= n; i++) {
        V old = x;
        v.y -= C_G * DT;
        real fast = hi(0, size(v) - P_FAST0);
        v = v * (1 - DT * (C_DRAG + P_FAST1 * fast * fast * fast)); w *= 1 - C_DRAG * DT;
        const real moves = R(.9) + DT * size(v);
        Touch near[MEN];
        int some = 0;
        for (int j = 0; j < count; j++) {
            int p = men[j];
            Man &m = man[p];
            const real *c = u + 13 * p, *a = way[p][i - 1], *b = way[p][i];
            Frame M = axes(b[4], b[6], b[7]);
            // where the aim points now. The mouse moves in tenths of a degree, a roll goes one step at a time
            real share = c[12] > 0 ? R(1) : R(i) / n, height = high[p][0] + (high[p][1] - high[p][0]) * i / n;
            m.aim[0] = clamp(s.aim[p][0] + RINT((c[6] - s.aim[p][0]) * share * 10) * R(.1), P_LOW0, P_HIGH0);
            m.aim[1] = clamp(s.aim[p][1] + RINT((c[7] - s.aim[p][1]) * share * 10) * R(.1), P_LOW1, P_HIGH1);
            m.roll += clamp(RINT(c[5]) - m.roll, -1, 1);
            m.c = COS(m.roll * R(12.5) * P_RAD); m.s = SIN(m.roll * R(12.5) * P_RAD);
            V g[2];
            real seen[2];
            for (int k = 0; k < 2; k++) {                               // a jump of the wrist is not a jump of the stick
                real go = clamp(P_FOLLOW * (m.aim[k] - s.slow[p][k]), -P_MOST, P_MOST);
                seen[k] = s.slow[p][k] + go / P_FOLLOW;
                s.slow[p][k] += go;
            }
            target(seen, M, height, s.hand[p], p % 5 == 4 && s.keys[3][p] > 0, g[0], g[1]);
            // the spring in the turning frame of his body
            V e = vec(m.m.r.y, m.m.u.y, m.m.f.y), rush = in(m.m, vec(b[2] - a[2], 0, b[3] - a[3])), y[2];
            real t0 = a[5], t1 = b[5];
            for (int k = 0; k < 2; k++) {
                V y1 = m.last[k][0], y2 = m.last[k][1], s1 = cross(e, y1);
                y[k] = y1 * P_W0 + y2 * P_W1 + m.last[k][2] * P_W2 + g[k] * P_W3 + m.aim1[k] * P_W4 + m.aim2[k] * P_W5 + m.took[k] * DT
                     - (cross(e, s1) * (DT * t0 * t0) + s1 * (t1 - t0) + cross(e, y1 - y2) * (2 * t0)) * gain;
                m.aim2[k] = m.aim1[k]; m.aim1[k] = g[k];
            }
            m.spot = vec(b[0], height, b[1]);
            m.tip1 = out(M, y[0] - rush * gain) + m.spot; m.shaft1 = unit(out(M, y[1]));
            m.m = M;
            V away = m.tip - x, step = m.tip1 - m.tip;
            real reach = moves + size(step);
            if (s.score != 0 || dot(away, away) > reach * reach) { m.side = 0; continue; }
            Touch &t = near[some++];
            t.p = p;
            meet(m, x, t);
        }
        V squeezed = vec(0, 0, 0), took[MEN][2];
#ifdef TRACE
        printf("fast  x %.5f %.5f %.5f v %.5f %.5f %.5f w %.5f some %d", x.x, x.y, x.z, v.x, v.y, v.z, w, some);
        for (int k = 0; k < some; k++) printf(" | %d gap %.6f N %.4f %.4f %.4f side %.0f tip1 %.5f %.5f %.5f", near[k].p, near[k].gap, near[k].N.x, near[k].N.y, near[k].N.z, man[near[k].p].side, man[near[k].p].tip1.x, man[near[k].p].tip1.y, man[near[k].p].tip1.z);
        printf("\n");
#endif
        if (some) blows(near, some, x, v, w);
        else v.y = hi(v.y, (C_REST - x.y) / DT);                        // the ice holds the puck
        for (int k = 0; k < some; k++) {
            Touch &t = near[k];
            took[t.p][0] = took[t.p][1] = vec(0, 0, 0);
            if (t.load <= 0) continue;
            V blow = t.N * t.load + t.rub, back, turn;
            if (t.gap < 0) {                                            // an overlap is squeezed out bit by bit: both move, but the puck gets no speed
                V more = t.N * lo(-C_SQUEEZE * t.gap / DT, C_MAXB);
                blow = blow + more; squeezed = squeezed + vec(more.x, 0, more.z) * DT;
            }
            yields(t, blow, back, turn);
            took[t.p][0] = back; took[t.p][1] = cross(turn, man[t.p].shaft1);
            s.touch[t.p] = hi(s.touch[t.p], t.load * P_MASS);
            if (noise) {
                real a, b, c, d;
                unsigned h = chance + 8191u * (unsigned)(i * 16 + t.p);
                normal(h, a, b); normal(h, c, d);
                real j = C_NOISE0 * t.load, l = C_NOISE1 * lo(1, 5 * t.load);
                v.x += j * a + l * c; v.z += j * b + l * d;
            }
        }
        if (s.score == 0) x = x + v * DT + squeezed;
        if (x.y < C_REST) { x.y = C_REST; v.y = hi(0, v.y); }
        for (int j = 0, k = 0; j < count; j++) {
            Man &m = man[men[j]];
            V tip = m.tip1, shaft = m.shaft1, lost[2];
            lost[0] = lost[1] = vec(0, 0, 0);
            if (k < some && near[k].p == men[j]) {
                k++;
                lost[0] = took[men[j]][0]; lost[1] = took[men[j]][1];
                tip = tip - lost[0] * DT; shaft = unit(shaft - lost[1] * DT);
            }
            if (i == n) put(s.speed[men[j]], (tip - m.tip) * (1 / DT));
            m.tip = tip; m.shaft = shaft;
            for (int c = 0; c < 2; c++) {
                m.last[c][2] = m.last[c][1]; m.last[c][1] = m.last[c][0]; m.last[c][0] = in(m.m, c ? shaft : tip - m.spot); m.took[c] = in(m.m, lost[c]);
            }
        }
        if (s.score == 0) {
            saves(s, old, x, v, w, i - 1, n);
            s.score = fixed(old, x, v);
        }
    }

    // back into the row, and how the sticks turned, which turns their players the other way
    put(s.x, x); put(s.v, v); s.w = w;
    for (int j = 0; j < count; j++) {
        int p = men[j];
        Man &m = man[p];
        V a[3], rate = vec(0, 0, 0);
        a[2] = m.shaft;
        lie(m.shaft, 1, 0, a[0], a[1]);
        for (int k = 0; k < 3; k++) { rate = rate + cross(vec(s.wood[p][k]), a[k]); put(s.wood[p][k], a[k]); }
        rate = rate * (R(50) / n);
        V r = rate * R(1.5) - vec(s.rate[p]) * R(.5);
        r = vec(clamp(r.x, -22, 22), clamp(r.y, -22, 22), clamp(r.z, -22, 22));
        put(s.rate[p], rate); put(s.tip[p], m.tip);
        s.swing[p] = dot(m.m.u, r) - s.place[5][p];
        s.face[p] = m.side; s.keys[5][p] = m.roll; s.aim[p][0] = m.aim[0]; s.aim[p][1] = m.aim[1];
        for (int c = 0; c < 2; c++) {
            real g[4][3];
            put(g[0], m.last[c][0]); put(g[1], m.last[c][1]); put(g[2], m.last[c][2]); put(g[3], m.took[c]);
            for (int k = 0; k < 12; k++) s.past[p][k][c] = g[k / 3][k % 3];
            put(g[0], m.aim2[c]); put(g[1], m.aim1[c]);
            for (int k = 0; k < 6; k++) s.goals[k / 3][p][k % 3][c] = g[k / 3][k % 3];
        }
        show(s, p);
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

FN void view(const Rink &s, real *o) {                                  // 8 skaters, 152 numbers each
    Seen seen[MEN];
    V x = vec(s.x), v = vec(s.v);
    for (int p = 0; p < MEN; p++) if (s.here[p] > 0) {
        const real *b = s.film[0][p];
        Seen &a = seen[p];
        a.x = b[0]; a.z = b[1]; a.vx = b[2]; a.vz = b[3]; a.tx = b[7]; a.tz = b[9]; a.speed = hyp(b[2], b[3]);
        a.reach = size(vec(b[7], b[8], b[9]) - x); a.away = hyp(b[0] - x.x, b[1] - x.z); a.fallen = b[13]; a.first = s.who[p] == 1;
    }
    for (int seat = 0; seat < 8; seat++, o += 152) {
        const int p = seat < 4 ? seat : seat + 1, home = p < 5 ? 0 : 5;
        if (!(s.here[p] > 0)) {
            for (int k = 0; k < 152; k++) o[k] = 0;
            continue;
        }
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
        for (int j = 0; j < 3; j++, k += 12) other(j < many[0] ? seen + order[0][j] : 0, b[0], b[1], fx, fz, o + k);
        for (int j = 0; j < 4; j++, k += 12) other(j < many[1] ? seen + order[1][j] : 0, b[0], b[1], fx, fz, o + k);
        for (int j = 0; j < 2; j++, k += 12) {
            int q = j == 0 ? 9 - home : 4 + home;
            other(s.here[q] > 0 ? seen + q : 0, b[0], b[1], fx, fz, o + k);
        }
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
