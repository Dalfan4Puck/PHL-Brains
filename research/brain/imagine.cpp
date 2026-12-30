// One man tries out plans (imagine.py). fast.py builds this text behind rink.cpp and link.cpp. Every rink plays one try to its end, and nobody asks in between.
#ifdef DOUBLE
#define EXP exp
#else
#define EXP expf
#endif

struct Held {
    int run[8], miss[8], hit[8];                                        // of the eight skaters: decisions with control, since he lost it, since his last hit
    int own, last, held, gone, paid;                                    // whose blade the puck is on now, and the spell that is going on: who, how long, how long he misses it, how much of it is counted
};

FN Held fresh(const real *ask) {
    Held q;
    for (int i = 0; i < 8; i++) { q.run[i] = ask ? (int)ask[i] : 0; q.miss[i] = ask ? (int)ask[8 + i] : 0; q.hit[i] = ask ? (int)ask[16 + i] : 99; }
    q.own = q.last = -1; q.held = q.gone = q.paid = 0;
    return q;
}

// Who has got the loose puck in this moment? 1 red, -1 blue, 0 nobody. The rule of Loose in imagine.py
FN int whose(const Rink &s, Held &q) {
    real gap[MEN], one = 99, two = 99;
    int near = 0, blows = 0, own = -1, out = 0;
    const V x = vec(s.x);
    for (int p = 0; p < MEN; p++) {
        gap[p] = s.here[p] > 0 ? size(vec(s.now[p] + 7) - x) : R(99);
        if (gap[p] < one) { two = one; one = gap[p]; near = p; } else two = lo(two, gap[p]);
        blows += p % 5 < 4 && s.touch[p] > R(.001);
    }
    const real *b = s.now[near];
    const bool caged = ABS(x.x) < R(1.5) && ABS(ABS(x.z) - P_NET - R(.65)) < R(.75);
    const bool fine = one < R(.88) && two - one > R(.12) && hyp(b[2] - s.v[0], b[3] - s.v[2]) < 8 && b[13] < R(.5) && x.y < R(.5) && !caged;
    if (fine && near % 5 < 4) own = near;
    for (int k = 0; k < 8; k++) {
        const int p = k + k / 4;
        q.hit[k] = s.touch[p] > R(.001) ? 0 : blows ? 99 : q.hit[k] + 1;                    // somebody else has hit it, so an old blow of mine is worth nothing
        const bool wait = q.run[k] > 0 && own < 0 && gap[p] < R(1.45) && q.miss[k] < 4 && !caged;
        if (own == p && (q.run[k] > 0 || q.hit[k] <= 5)) q.run[k]++; else if (!wait) q.run[k] = 0;
        q.miss[k] = wait ? q.miss[k] + 1 : 0;
        if (q.run[k] >= 11) out += p < 5 ? 1 : -1;
    }
    // the spell, by the rule of the tracker: three decisions on the same blade, and up to four without it are bridged. No hit is asked for
    q.own = own;
    if (own >= 0 && own == q.last) { q.held += 1 + q.gone; q.gone = 0; }
    else if (own >= 0) { q.last = own; q.held = 1; q.gone = q.paid = 0; }
    else if (q.last >= 0 && (++q.gone > 4 || gap[q.last] >= R(1.45) || (near != q.last && one < R(.65)))) { q.last = -1; q.held = q.gone = q.paid = 0; }
    return out;
}

// The pitch and yaw that put his blade on the ice beside the place where the puck will be after `lead` seconds
FN void point(const Rink &s, int p, const real *off, real lead, real *aim) {
    Frame m;
    m.r = vec(s.frame[p][0]); m.u = vec(s.frame[p][1]); m.f = vec(s.frame[p][2]);
    const V a = in(m, vec(s.x[0] + lead * s.v[0] + off[0] - s.place[0][p], s.x[1] - s.height[p], s.x[2] + lead * s.v[2] + off[1] - s.place[1][p]));
    const real down = clamp((P_TOP - a.y) / P_LENGTH, -1, 1);
    aim[0] = clamp(ATAN2(down, SQRT(1 - down * down)) / P_RAD, P_LOW0, P_HIGH0);
    aim[1] = clamp(ATAN2(a.x + s.hand[p] * P_OFF, a.z - P_AHEAD) / P_RAD, P_LOW1, P_HIGH1);
}

// ------------------------------------------------------------ small networks that play a man in the tries (minds.py)

#define FEEL 86                                                         // numbers that a man feels
#define SAYS 12                                                         // what a network says: three for left, none, right, three for back, none, ahead, then sprint, slide, stop, roll, and how far pitch and yaw go on
#define MIND 96                                                         // cells in each of its two layers
#define WEIGHTS (FEEL * MIND + MIND + MIND * MIND + MIND + MIND * SAYS + SAYS + FEEL * SAYS)

FN real soft(real a, real most) { return clamp(a, -most, most); }

// The moment as man p feels it: ahead and to the side of him, and to the side always as if he held his stick like everybody. q: who has had the puck for how long
FN void feel(const Rink &s, const Held &q, int p, real *o) {
    const real *b = s.now[p], *was = s.film[2][p], m = s.hand[p] < 0 ? R(-1) : R(1), side = p < 5 ? R(1) : R(-1), fx = b[4], fz = b[5];
    const V x = vec(s.x), v = vec(s.v);
#define RIGHT(a, c) (((a) * fz - (c) * fx) * m)
#define FRONT(a, c) ((a) * fx + (c) * fz)
    int k = 0;
    // himself
    o[k++] = FRONT(b[2], b[3]) / 8; o[k++] = RIGHT(b[2], b[3]) / 8;
    o[k++] = soft((was[5] * b[4] - was[4] * b[5]) * m * 10, 2);
    o[k++] = s.keys[3][p]; o[k++] = b[6]; o[k++] = b[13];
    const real tx = b[7] - b[0], tz = b[9] - b[1], ux = b[10] - b[2], uz = b[12] - b[3];
    o[k++] = RIGHT(tx, tz) / 2; o[k++] = FRONT(tx, tz) / 2; o[k++] = lo(b[8], 2); o[k++] = soft(RIGHT(ux, uz) / 8, 3); o[k++] = soft(FRONT(ux, uz) / 8, 3);
    o[k++] = s.aim[p][0] / 45; o[k++] = s.aim[p][1] * m / 90; o[k++] = s.keys[5][p] * m / 4;
    // the puck: from his body, from his blade, and where it will be
    const real dx = x.x - b[0], dz = x.z - b[1], far = hyp(dx, dz), gx = x.x - b[7], gy = x.y - b[8], gz = x.z - b[9], gap = SQRT(gx * gx + gy * gy + gz * gz);
    o[k++] = soft(RIGHT(dx, dz) / 3, 3); o[k++] = soft(FRONT(dx, dz) / 3, 3); o[k++] = RIGHT(dx, dz) / hi(far, R(.1)); o[k++] = FRONT(dx, dz) / hi(far, R(.1)); o[k++] = LOG(far + R(.3));
    o[k++] = lo(x.y, 2); o[k++] = soft(v.y / 5, 2);
    const real wx = v.x - b[2], wz = v.z - b[3];
    o[k++] = soft(RIGHT(wx, wz) / 8, 3); o[k++] = soft(FRONT(wx, wz) / 8, 3); o[k++] = lo(hyp(v.x, v.z) / 10, 3);
    o[k++] = soft(RIGHT(gx, gz), 2); o[k++] = soft(FRONT(gx, gz), 2); o[k++] = LOG(gap + R(.15)); o[k++] = gap < R(.88) ? R(1) : R(0);
    o[k++] = soft(RIGHT(v.x - b[10], v.z - b[12]) / 8, 3); o[k++] = soft(FRONT(v.x - b[10], v.z - b[12]) / 8, 3);
    for (int j = 0; j < 2; j++) {
        const real t = j ? R(.8) : R(.3), ax = dx + t * wx, az = dz + t * wz, d = hyp(ax, az);
        o[k++] = RIGHT(ax, az) / hi(d, R(.3)); o[k++] = FRONT(ax, az) / hi(d, R(.3)); o[k++] = LOG(d + R(.3));
    }
    const real none[2] = {0, 0};
    real aim[2];
    point(s, p, none, R(.05), aim);
    o[k++] = (aim[0] - s.aim[p][0]) / 45; o[k++] = (aim[1] - s.aim[p][1]) * m / 90; o[k++] = aim[0] / 45; o[k++] = aim[1] * m / 90;
    // the ice: their net, the boards near him and near the puck
    const real nx = -b[0], nz = side * R(P_NET) - b[1], net = hyp(nx, nz);
    o[k++] = RIGHT(nx, nz) / hi(net, 1); o[k++] = FRONT(nx, nz) / hi(net, 1); o[k++] = net / 40; o[k++] = b[1] * side / 40; o[k++] = b[0] * side * m / 20;
    real cx, cz, clear = boards(b[0], b[1], cx, cz);
    real near = R(1) / (hi(clear, 0) + R(.5));
    o[k++] = near; o[k++] = RIGHT(cx, cz) * near; o[k++] = FRONT(cx, cz) * near;
    clear = boards(x.x, x.z, cx, cz); near = R(1) / (hi(clear, 0) + R(.5));
    o[k++] = near; o[k++] = RIGHT(cx, cz) * near; o[k++] = FRONT(cx, cz) * near;
    o[k++] = ABS(x.x) < 2 && ABS(ABS(x.z) - R(P_NET)) < R(1.8) ? R(1) : R(0);
    // the two mates and the two rivals who are nearest to the puck
    int who[2][2] = {{-1, -1}, {-1, -1}}, more[2] = {0, 0};
    real at[2][2] = {{99, 99}, {99, 99}};
    for (int i = 0; i < MEN; i++) if (i != p && i % 5 != 4 && s.here[i] > 0) {
        const int foe = (i < 5) != (p < 5);
        const real d = hyp(s.now[i][0] - x.x, s.now[i][1] - x.z);
        more[foe]++;
        if (d < at[foe][0]) { at[foe][1] = at[foe][0]; who[foe][1] = who[foe][0]; at[foe][0] = d; who[foe][0] = i; }
        else if (d < at[foe][1]) { at[foe][1] = d; who[foe][1] = i; }
    }
    for (int foe = 0; foe < 2; foe++) for (int j = 0; j < 2; j++) {
        const int i = who[foe][j];
        if (i < 0) { for (int c = 0; c < 6; c++) o[k++] = 0; o[k++] = LOG(R(20.)); continue; }
        const real *a = s.now[i], ax = a[0] - b[0], az = a[1] - b[1], d = hyp(ax, az), w = 1 / (1 + d / 4);
        o[k++] = RIGHT(ax, az) / hi(d, R(.3)) * w; o[k++] = FRONT(ax, az) / hi(d, R(.3)) * w; o[k++] = w;
        o[k++] = soft(RIGHT(a[2] - b[2], a[3] - b[3]) / 8, 2); o[k++] = soft(FRONT(a[2] - b[2], a[3] - b[3]) / 8, 2);
        o[k++] = lo(R(1.), R(.5) / (size(vec(a + 7) - x) + R(.1))); o[k++] = LOG(at[foe][j] + R(.5));
    }
    o[k++] = more[0] / R(3.); o[k++] = more[1] / R(4.);
    // who has the puck, and for how long
    real mine = 0, mates = 0, rivals = 0;
    for (int j = 0; j < 8; j++) {
        const int i = j + j / 4;
        const real r = lo(q.run[j], 11) / R(11.);
        if (i == p) mine = r; else if ((i < 5) == (p < 5)) mates = hi(mates, r); else rivals = hi(rivals, r);
    }
    o[k++] = mine; o[k++] = mates; o[k++] = rivals; o[k++] = lo(q.hit[p - p / 5], 30) / R(30.);
#undef RIGHT
#undef FRONT
    // k is the number of what he feels, see FEEL
    for (; k < FEEL; k++) o[k] = 0;
}

// What the network says to this. The weights stand in columns, so that a processor can work on eight cells at once
FN void mind(const real *w, const real *o, real *y) {
    real a[MIND], b[MIND];
    const real *w1 = w, *b1 = w1 + FEEL * MIND, *w2 = b1 + MIND, *b2 = w2 + MIND * MIND, *w3 = b2 + MIND, *b3 = w3 + MIND * SAYS, *skip = b3 + SAYS;
    for (int j = 0; j < MIND; j++) a[j] = b1[j];
    for (int i = 0; i < FEEL; i++) { const real x = o[i]; for (int j = 0; j < MIND; j++) a[j] += x * w1[i * MIND + j]; }
    for (int j = 0; j < MIND; j++) { a[j] = hi(a[j], 0); b[j] = b2[j]; }
    for (int i = 0; i < MIND; i++) { const real x = a[i]; for (int j = 0; j < MIND; j++) b[j] += x * w2[i * MIND + j]; }
    for (int k = 0; k < SAYS; k++) {
        real sum = b3[k];
        for (int j = 0; j < MIND; j++) sum += hi(b[j], 0) * w3[k * MIND + j];
        for (int i = 0; i < FEEL; i++) sum += o[i] * skip[k * FEEL + i];
        y[k] = sum;
    }
}

FN real chance(unsigned &h) { return (R(roll(h) >> 8) + 1) * R(1. / 16777217.); }

// The orders of a man who is played by the network w. heat 0: always what is most likely. Else he draws his keys, as often as they come
FN void copy(const real *w, const Rink &s, const Held &q, int p, real heat, unsigned &h, real *c) {
    real o[FEEL], y[SAYS];
    const real m = s.hand[p] < 0 ? R(-1) : R(1);
    feel(s, q, p, o);
    mind(w, o, y);
    if (heat > 0) {
        for (int k = 0; k < 6; k++) y[k] -= heat * LOG(-LOG(chance(h)));
        for (int k = 6; k < 9; k++) { const real u = chance(h); y[k] += heat * LOG(u / (R(1.0001) - u)); }
    }
    const int side = y[0] > y[1] ? (y[0] > y[2] ? -1 : 1) : (y[1] >= y[2] ? 0 : 1), way = y[3] > y[4] ? (y[3] > y[5] ? -1 : 1) : (y[4] >= y[5] ? 0 : 1);
    c[0] = side * m; c[1] = way; c[2] = y[6] > 0; c[3] = y[7] > 0; c[4] = y[8] > 0;
    c[5] = clamp(RINT(4 * y[9]), -4, 4) * m;
    c[6] = clamp(s.aim[p][0] + 10 * y[10], P_LOW0, P_HIGH0); c[7] = clamp(s.aim[p][1] + 10 * y[11] * m, P_LOW1, P_HIGH1);
}

// How good is this plan? all: the orders that everybody else keeps. plan: five keys for each part of the time, then the stick beside the puck in x and z,
// ahead of it in seconds, and the roll. ask: Held as it is now. To get the puck is worth 2 to 1, the sooner the more, and as much less when a rival gets it.
// When nobody has it at the end, near is good, control that has begun is better, and from far away every metre counts a little
FN real attempt(Rink &s, const real *all, const real *plan, const real *ask, int man, int parts, int ahead, int t, int seed, int r, bool noise, bool bump) {
    real u[13 * MEN], *c = u + 13 * man, best = 9, miss = 9;
    Held q = fresh(ask);
    for (int i = 0; i < 13 * MEN; i++) u[i] = all[i];
    c[5] = plan[5 * parts + 3]; c[12] = 1;                              // his wrist is at once where he wants it, as in level.py
    for (int h = 0; h < ahead; h++) {
        for (int i = 0; i < 5; i++) c[i] = plan[5 * (h * parts / ahead) + i];
        point(s, man, plan + 5 * parts, plan[5 * parts + 2], c + 6);
        decide(s, u, (t + h) % 3 == 1 ? 4 : 3, first(seed, t + h, r), noise, bump);
        const int said = whose(s, q);
        if (said) return (man < 5 ? said : -said) * (2 - R(h) / ahead);
        const real *b = s.now[man];
        miss = size(vec(b + 7) - vec(s.x)) + R(.04) * hyp(b[2] - s.v[0], b[3] - s.v[2]);
        best = lo(best, miss);
    }
    return R(.3) * EXP(-best) + R(.5) * EXP(-miss) + R(.7) * q.run[man - man / 5] / 11 - R(.1) * lo(miss, 9);
}

#ifdef __CUDACC__
extern "C" __global__ void imagine(real *rows, const real *all, int from, int to, const real *plans, const real *ask, real *worth, int man, int parts, int ahead, int t, int seed, int noise, int bump) {
    int r = from + blockIdx.x * blockDim.x + threadIdx.x;
    if (r < to) worth[r] = attempt(((Rink *)rows)[r], all, plans + r * (5 * parts + 4), ask, man, parts, ahead, t, seed, r, noise, bump);
}
#else
extern "C" void imagine(real *rows, const real *all, int from, int to, const real *plans, const real *ask, real *worth, int man, int parts, int ahead, int t, int seed, int noise, int bump) {
    for (int r = from; r < to; r++) worth[r] = attempt(((Rink *)rows)[r], all, plans + r * (5 * parts + 4), ask, man, parts, ahead, t, seed, r, noise, bump);
}
#endif

// ------------------------------------------------------------ a try in which everybody plays on

#define PLAN 24                                                         // his keys in three parts of the time (5 each), when each part ends, his stick (0 the network's, 1 at the puck, 2 a given aim), until when, and its four numbers
#define FATE 8                                                          // what comes of a try, see follow()

// The danger of a goal of this side, as research/danger/danger.py counts it
FN real danger(const Rink &s, real side) {
    const real x = s.x[0] * side, z = s.x[2] * side, vx = s.v[0] * side, vz = s.v[2] * side, away = P_NET - z, far = hyp(x, away);
    real ours = 99, theirs = 99, back = 0, flow = 0, men = 0;
    for (int p = 0; p < MEN; p++) if (p % 5 != 4 && s.here[p] > 0) {
        const real *b = s.now[p], bx = b[0] * side, bz = P_NET - b[1] * side, deep = hyp(bx, bz), gap = hyp(b[7] * side - x, b[9] * side - z);
        if ((p < 5) == (side > 0)) ours = lo(ours, gap); else { theirs = lo(theirs, gap); back += deep < far; }
        flow += (bz * b[3] * side - bx * b[2] * side) / hi(deep, R(.3)); men += 1;
    }
    const real view = away > 0 ? ATAN2(R(1.7191) - x, away) + ATAN2(R(1.7191) + x, away) : R(0);
    const real f = R(-2.034) + R(.8405) * LOG(hi(view, R(.02))) - R(.1483) * hi(far - 20, 0) + R(.07679) * clamp((away * vz - x * vx) / hi(far, R(.3)), -10, 10)
        - R(.8811) * LOG(ours + R(.5)) + R(.3875) * LOG(theirs + R(.5)) - R(.1603) * back + R(.1047) * clamp(flow / hi(men, 1), -10, 10);
    return 1 / (1 + EXP(-f));
}

// Link's orders for this decision. What is his own word comes from link.cpp, number by number. Where one of his big networks would speak, or the house player, his copy does
FN void link_plays(const real *w, const Rink &s, const Held &q, int p, Mind &m, real heat, unsigned &h, real *c) {
    real word[13];
    const int own = link(s, p, m, 0, word);
    if ((own & 255) != 255) copy(w, s, q, p, heat, h, c);
    for (int k = 0; k < 8; k++) if (own >> k & 1) c[k] = word[k];
    c[12] = 1;                                                          // his wrist is at once where he wants it, as in level.py
    told(m, c);
}

// Plays one try to its end. all: the orders of everybody now. cast: who plays him from then on: 0 he keeps these orders, 1 Link, 2 the house player's network.
// every: how many decisions he keeps one word. Our man begins with his plan, and Link goes on for him.
// fate, for his team: seconds with the puck minus theirs, expected goals minus theirs, who has it at the end, how much nearer his team is then, the goal, when he hits it first, when his team has it first, when they have
FN void follow(Rink &s, const real *all, const real *plan, const real *ask, const real *minds, const int *cast, const int *every, int man, int ahead, int t, int seed, int r, real heat, bool noise, bool bump, real *fate) {
    real u[13 * MEN], *c = u + 13 * man;
    const real side = man < 5 ? R(1) : R(-1), *own = plan + 15;
    unsigned h = first(seed + 77, t, r);
    Held q = fresh(ask);
    Mind mind[MEN];
    for (int p = 0; p < MEN; p++) if (p % 5 != 4 && s.here[p] > 0 && (p == man || cast[p] == 1)) sit(s, p, mind[p]);
    int net = 0, hit = 999, got = 999, lost = 999, n = 0;
    real risk = 0;
    for (int i = 0; i < 13 * MEN; i++) u[i] = all[i];
    for (; n < ahead && s.score == 0; n++) {
        for (int p = 0; p < MEN; p++) if (p != man && p % 5 != 4 && cast[p] && s.here[p] > 0 && n >= every[p] - 1 && (n + p) % every[p] == 0) {
            if (cast[p] == 1) link_plays(minds, s, q, p, mind[p], heat, h, u + 13 * p); else copy(minds + WEIGHTS, s, q, p, heat, h, u + 13 * p);
        }
        const bool feet = n < own[2], stick = plan[18] > 0 && n < plan[19];
        link_plays(minds, s, q, man, mind[man], r % 16 ? heat : R(0), h, c);                 // also where the plan speaks, so that he remembers what he would have done
        if (feet) { const int part = n < own[0] ? 0 : n < own[1] ? 1 : 2; for (int i = 0; i < 5; i++) c[i] = plan[5 * part + i]; }
        if (stick) {
            c[5] = plan[23];
            if (plan[18] > R(1.5)) { c[6] = plan[20]; c[7] = plan[21]; } else point(s, man, plan + 20, plan[22], c + 6);
        }
        told(mind[man], c);
        decide(s, u, (t + n) % 3 == 1 ? 4 : 3, first(seed, t + n, r), noise, bump);
        whose(s, q);
        if (q.held >= 3) {
            const int us = (q.last < 5) == (man < 5) ? 1 : -1;
            net += us * (q.held - q.paid); q.paid = q.held;
            if (us > 0 && got > n) got = n;
            if (us < 0 && lost > n) lost = n;
        }
        if (s.touch[man] > R(.001) && hit > n) hit = n;
        if (n % 3 == 2) risk += danger(s, side) - danger(s, -side);
    }
    real near[2] = {99, 99};
    for (int p = 0; p < MEN; p++) if (p % 5 != 4 && s.here[p] > 0) { const int foe = (p < 5) != (man < 5); near[foe] = lo(near[foe], hyp(s.now[p][0] + R(.3) * s.now[p][2] - s.x[0] - R(.3) * s.v[0], s.now[p][1] + R(.3) * s.now[p][3] - s.x[2] - R(.3) * s.v[2])); }
    const real won = s.score * side;
    fate[0] = (net + won * (ahead - n)) / R(30.); fate[1] = risk * R(3 * .986 / 90);
    fate[2] = q.held >= 3 ? ((q.last < 5) == (man < 5) ? 1 : -1) : 0; fate[3] = clamp(near[1] - near[0], -8, 8);
    fate[4] = won; fate[5] = hit; fate[6] = got; fate[7] = lost;
}

#ifdef __CUDACC__
extern "C" __global__ void follows(real *rows, const real *all, int from, int to, const real *plans, const real *ask, const real *minds, const int *cast, real *fates, int man, int ahead, int t, int seed, int heat, int noise, int bump) {
    int r = from + blockIdx.x * blockDim.x + threadIdx.x;
    if (r < to) follow(((Rink *)rows)[r], all, plans + r * PLAN, ask, minds, cast, cast + MEN, man, ahead, t, seed, r, R(heat) / 100, noise, bump, fates + r * FATE);
}
#else
extern "C" void follows(real *rows, const real *all, int from, int to, const real *plans, const real *ask, const real *minds, const int *cast, real *fates, int man, int ahead, int t, int seed, int heat, int noise, int bump) {
    for (int r = from; r < to; r++) follow(((Rink *)rows)[r], all, plans + r * PLAN, ask, minds, cast, cast + MEN, man, ahead, t, seed, r, R(heat) / 100, noise, bump, fates + r * FATE);
}
#endif

#ifndef __CUDACC__
// A recording as its men feel it: rows of one shift, one after the other. out: for each of them 8 x FEEL numbers, then Held
extern "C" int size_of_feel() { return FEEL * 10000 + MIND * 10 + (WEIGHTS == 0); }
extern "C" void trace(const real *rows, real *out, int from, int to) {
    Held q = fresh(0);
    for (int r = from; r < to; r++, out += 8 * FEEL + 24) {
        const Rink &s = ((const Rink *)rows)[r];
        whose(s, q);
        for (int k = 0; k < 8; k++) {
            const int p = k + k / 4;
            if (s.here[p] > 0) feel(s, q, p, out + k * FEEL); else for (int i = 0; i < FEEL; i++) out[k * FEEL + i] = 0;
            out[8 * FEEL + k] = q.run[k]; out[8 * FEEL + 8 + k] = q.miss[k]; out[8 * FEEL + 16 + k] = q.hit[k];
        }
    }
}
extern "C" void minds(const real *w, real *y, int from, int to, const real *o) { for (int r = from; r < to; r++) mind(w, o + r * FEEL, y + r * SAYS); }
#endif
