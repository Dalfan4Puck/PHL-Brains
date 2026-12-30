// One man tries out plans (imagine.py). fast.py builds this text behind rink.cpp. Every rink plays one try to its end, and nobody asks in between.
#ifdef DOUBLE
#define EXP exp
#else
#define EXP expf
#endif

struct Held { int run[8], miss[8], hit[8]; };                           // of the eight skaters: decisions with control, since he lost it, since his last hit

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

// How good is this plan? all: the orders that everybody else keeps. plan: five keys for each part of the time, then the stick beside the puck in x and z,
// ahead of it in seconds, and the roll. ask: Held as it is now. To get the puck is worth 2 to 1, the sooner the more, and as much less when a rival gets it.
// When nobody has it at the end, near is good, control that has begun is better, and from far away every metre counts a little
FN real attempt(Rink &s, const real *all, const real *plan, const real *ask, int man, int parts, int ahead, int t, int seed, int r, bool noise, bool bump) {
    real u[13 * MEN], *c = u + 13 * man, best = 9, miss = 9;
    Held q;
    for (int i = 0; i < 13 * MEN; i++) u[i] = all[i];
    for (int i = 0; i < 8; i++) { q.run[i] = (int)ask[i]; q.miss[i] = (int)ask[8 + i]; q.hit[i] = (int)ask[16 + i]; }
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
