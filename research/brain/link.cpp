// Link as a player inside one rink, for tries (imagine.cpp). link.py writes his small brain, coach(), in front of this text. fast.py puts both behind rink.cpp.
// He is research/teamplay/exit.py with release="finish" and lanes=True, like the guest "link" in level.py. Four parts of him speak:
//     the small brain   the feet, and the stick where one of its rules says so. Everything of it is here, number by number
//     the big wrist     the stick, as soon as the puck is in reach. Networks about 200 wide, not here
//     the route         the feet, as long as he has the puck. Not here
//     the escape        the feet, when he has stood at the boards, at a net or against somebody for five decisions. Not here
// Where his brain has no word of its own he takes the house player's order. link() says for each control whose word it is.

// what he remembers between two decisions: the cells of the small brain, where his stick was told to be, whether the route spoke last, how long he has been
// stuck, how long the escape has been going on, and which decision of a shot comes next, 1 to 14, or 0. He goes on with a shot that is on its way, but he
// begins none here
struct Mind { num mem[8], pitch, yaw, roll, way, stuck, out, swing; };

// He takes seat p. His stick is where it is now
FN void sit(const Rink &s, int p, Mind &m) {
    const real *b = s.now[p], side = p < 5 ? R(1) : R(-1), h = hi(hyp(b[4], b[5]), R(1e-4));
    for (int i = 0; i < 8; i++) m.mem[i] = 0;
    m.mem[0] = atan2(num(-b[4] / h * side), num(b[5] / h * side));
    m.pitch = s.aim[p][0]; m.yaw = s.aim[p][1]; m.roll = s.keys[5][p];
    m.way = m.stuck = m.out = m.swing = 0;
}

// What his stick was really told, if somebody has changed c after link(). His next order goes on from there
FN void told(Mind &m, const real *c) { m.roll = c[5]; m.pitch = c[6]; m.yaw = c[7]; }

FN num toward(num a, num b, num most, num low, num high) {              // from a to b, but not farther than this in one decision
    const num d = b - a, r = a + (d < -most ? -most : d > most ? most : d);
    return r < low ? low : r > high ? high : r;
}

// His orders for this decision, as decide() wants them: strafe drive sprint slide stop roll pitch yaw, and c[12] = 1. base: the house player's eight orders for
// this seat. If nobody knows them, 0: then his last keys and his last aim stand for them. Bit k of the answer is 1 where c[k] is Link's own word and does not
// depend on base. Where it is 0 he would have asked one of the other three parts, or the house player, and c[k] is what his small brain makes of base.
// 256 more: the big wrist speaks. 512: the route. 1024: the escape. 2048: a shot is on its way and has his stick
FN int link(const Rink &s, int p, Mind &m, const real *base, real *c) {
    Seen seen[MEN];
    real o[152];
    num x[152], b[8], u[8];
    glance(s, seen);
    sight(s, seen, p, COACH_FEW, o);
    for (int k = 0; k < (COACH_FEW ? 44 : 152); k++) x[k] = o[k];
    if (base) for (int k = 0; k < 8; k++) b[k] = base[k];
    else { for (int k = 0; k < 6; k++) b[k] = s.keys[k][p]; b[6] = m.pitch; b[7] = m.yaw; }
    const bool up = !(o[9] > 0), swing = up && m.swing > 0;
    m.mem[7] = swing;
    int own = coach(x, b, m.mem, u);

    // x: 2 speed, 9 fallen, 11 and 12 his place, 16 puck ahead, 17 its distance, 18 its height, 29 blade to puck, 36 the boards, 40 he has it
    const bool reach = !swing && up && o[29] < R(1.45) && o[18] < R(.42);
    const bool way = !swing && up && o[18] <= R(.42) && o[16] >= R(-.65) && o[17] <= R(3.35)
        && (o[40] > 0 || (m.way > 0 && o[29] < R(1.14) && hyp(o[3] - o[19], o[4] - o[20]) < R(7.3)));
    const bool free = !swing && !way && up && !(o[40] > 0) && o[17] >= R(2.65) && o[29] >= R(1.68);
    const real close = lo(lo(o[46], o[82]), lo(o[130], o[142])), cage = hyp(hi(0, ABS(o[11]) - R(1.68)), hi(0, ABS(ABS(o[12]) - R(40.72)) - R(.86)));
    m.stuck = free && o[2] < R(1.6) && (cage < R(.97) || close < R(1.14) || o[36] < R(.64)) ? m.stuck + 1 : num(0);
    const bool escape = free && (m.stuck >= 5 || m.out > 0);
    m.out = escape ? m.out + 1 : num(0);
    if (m.out >= 80 || (m.out >= 33 && close > R(2.2) && cage > R(1.48) && o[2] > R(4.25))) m.out = m.stuck = 0;
    m.way = way; m.swing = swing && m.swing < 14 ? m.swing + 1 : num(0);
    if (reach || swing) own &= ~0xe0;
    if (way || escape) own &= ~0x1f;
    m.roll = rint(toward(m.roll, u[5], 1, -4, 4)); m.pitch = toward(m.pitch, u[6], num(11.5), -12, 70); m.yaw = toward(m.yaw, u[7], 17, num(-92.5), num(92.5));
    for (int k = 0; k < 5; k++) c[k] = u[k];
    c[5] = m.roll; c[6] = m.pitch; c[7] = m.yaw; c[8] = c[9] = c[10] = c[11] = 0; c[12] = 1;                                        // his wrist is at once where he wants it, as in level.py
    return own + 256 * reach + 512 * way + 1024 * escape + 2048 * swing;
}

// Link for link.py: in all seats of many rinks at once, where the bit of the seat is set. fresh: he sits down there now
FN void links_of(const Rink &s, const real *base, num *minds, real *orders, int *said, int seats, int fresh) {
    for (int p = 0; p < MEN; p++) if (p % 5 != 4 && seats >> p & 1 && s.here[p] > 0) {
        Mind &m = ((Mind *)minds)[p];
        if (fresh >> p & 1) sit(s, p, m);
        said[p] = link(s, p, m, base ? base + 8 * p : 0, orders + 13 * p);
    }
}

#ifdef __CUDACC__
extern "C" __global__ void links(const real *rows, const real *base, int from, int to, num *minds, real *orders, int *said, int *seats, int *fresh) {
    int r = from + blockIdx.x * blockDim.x + threadIdx.x;
    if (r < to) links_of(((const Rink *)rows)[r], base + r * 80, minds + r * MEN * COACH_MIND, orders + r * 130, said + r * MEN, seats[r], fresh[r]);
}
#else
extern "C" int size_of_mind() { return sizeof(Mind) / sizeof(num); }
extern "C" void links(const real *rows, const real *base, int from, int to, num *minds, real *orders, int *said, int *seats, int *fresh) {
    for (int r = from; r < to; r++) links_of(((const Rink *)rows)[r], base + r * 80, minds + r * MEN * COACH_MIND, orders + r * 130, said + r * MEN, seats[r], fresh[r]);
}
#endif
