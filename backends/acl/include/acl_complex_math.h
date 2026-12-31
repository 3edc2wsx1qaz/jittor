#pragma once

// Shared by standalone and fused AIV kernels. Scalar device code has no
// dependency on host libm. Keep contraction and finite-math-only disabled.
static constexpr const char* acl_complex_math = R"MATH(
struct Pair { float r, i; };

__aicore__ inline uint32_t cp_bits(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, sizeof(u));
    return u;
}

__aicore__ inline float cp_float(uint32_t u) {
    float x;
    __builtin_memcpy(&x, &u, sizeof(x));
    return x;
}

__aicore__ inline float cp_abs(float x) { return cp_float(cp_bits(x) & 0x7fffffffu); }
__aicore__ inline bool cp_inf(float x) { return (cp_bits(x) & 0x7fffffffu) == 0x7f800000u; }
__aicore__ inline bool cp_nan(float x) { return (cp_bits(x) & 0x7fffffffu) > 0x7f800000u; }
__aicore__ inline float cp_sign(float x, float y) {
    return cp_float(cp_bits(x) ^ (cp_bits(y) & 0x80000000u));
}

__aicore__ inline Pair pair_conj(Pair z) {
    return {z.r, cp_float(cp_bits(z.i) ^ 0x80000000u)};
}

// Decompose a finite float into a signed mantissa in [1,2) and a binary
// exponent. Normalize subnormals in integer registers before arithmetic.
__aicore__ inline float cp_unpack(float x, int& e) {
    uint32_t u = cp_bits(x);
    uint32_t m = u & 0x7fffffu;
    e = int((u >> 23) & 255) - 127;
    if (e == -127) {
        if (!m) return x;
        e = -126;
        while (m < 0x800000u) { m <<= 1; --e; }
    }
    return cp_float((u & 0x80000000u) | 0x3f800000u | (m & 0x7fffffu));
}

__aicore__ inline float cp_scale(float x, int shift) {
    if (!(cp_bits(x) & 0x7fffffffu)) return x;
    int e;
    uint32_t u = cp_bits(cp_unpack(x, e));
    uint32_t sign = u & 0x80000000u;
    e += shift;
    if (e > 127) return cp_float(sign | 0x7f800000u);
    if (e >= -126) return cp_float(sign | (uint32_t(e + 127) << 23) | (u & 0x7fffffu));
    if (e < -150) return cp_float(sign);
    // Round a subnormal result to nearest, ties to even.
    unsigned n = unsigned(-126 - e);
    uint32_t m = 0x800000u | (u & 0x7fffffu);
    return cp_float(sign | ((m + ((1u << (n-1)) - 1) + ((m >> n) & 1)) >> n));
}

// Recover the low bits of a product of two normalized mantissas (Dekker
// split). Needed only when two nearly equal products cancel.
__aicore__ inline float cp_error(float x, float y, float product) {
    float hx = cp_float(cp_bits(x) & 0xfffff000u);
    float hy = cp_float(cp_bits(y) & 0xfffff000u);
    float lx = x - hx, ly = y - hy;
    return (((hx*hy - product) + hx*ly) + lx*hy) + lx*ly;
}

// Keep independent scales for the two terms, even when the ratio in Smith's
// division is smaller than the least subnormal. Align only for the final sum.
// For division evaluate (x + y*d/c)/divisor, recovering cancellation via
// (x*c + y*d)/(c*divisor) when the rounded ratio loses significant bits.
__aicore__ inline float cp_sum(float x, float c, int ea, float y, float d, int eb,
                               float divisor, int shift, bool mul = false) {
    float a = mul ? x*c : x, b = mul ? y*d : y*(d/c);
    int e = (a == 0 || (b != 0 && eb > ea)) ? eb : ea;
    float s = cp_scale(a, ea-e) + cp_scale(b, eb-e);
    if (a != 0 && b != 0 && cp_abs(s) < 0.25f) {
        x = cp_scale(x, ea-e);
        y = cp_scale(y, eb-e);
        // Dekker's residual needs the rounded products even on AIV targets
        // that contract a multiply into the following addition.
        volatile float u = x*c, v = y*d;
        s = ((u+v) + (cp_error(x,c,u) + cp_error(y,d,v)));
        if (!mul && s != 0) s /= c;
    }
    return cp_scale(s / divisor, e + shift);
}

__aicore__ inline Pair pair_mul(Pair a, Pair b) {
    if ((cp_bits(cp_abs(a.r)) >= 0x7f800000u) || (cp_bits(cp_abs(a.i)) >= 0x7f800000u)
        || (cp_bits(cp_abs(b.r)) >= 0x7f800000u) || (cp_bits(cp_abs(b.i)) >= 0x7f800000u))
        return {a.r*b.r - a.i*b.i, a.r*b.i + a.i*b.r};
    int ea, eb, ec, ed;
    float x = cp_unpack(a.r, ea), y = cp_unpack(a.i, eb);
    float c = cp_unpack(b.r, ec), d = cp_unpack(b.i, ed);
    return {cp_sum(x, c, ea+ec, -y, d, eb+ed, 1, 0, true),
            cp_sum(x, d, ea+ed, y, c, eb+ec, 1, 0, true)};
}

__aicore__ inline Pair pair_div(Pair a, Pair b) {
    const float nan = cp_float(0x7fc00000u), inf = cp_float(0x7f800000u);
    if (cp_nan(b.r) || cp_nan(b.i) || (cp_inf(b.r) && cp_inf(b.i))) return {nan, nan};
    if (!(cp_bits(cp_abs(b.r)) | cp_bits(cp_abs(b.i)))) return {a.r*inf, a.i*inf};
    bool swap = cp_bits(cp_abs(b.i)) > cp_bits(cp_abs(b.r));
    float c = swap ? b.i : b.r, d = swap ? b.r : b.i;
    float x = swap ? a.i : a.r, y = swap ? a.r : a.i;
    if (cp_inf(c) || cp_inf(x) || cp_inf(y) || cp_nan(x) || cp_nan(y)) {
        float r = d/c, den = c + d*r;
        return {(x + y*r)/den, (swap ? x*r-y : y-x*r)/den};
    }
    int ex, ey, ec, ed;
    x = cp_unpack(x, ex);
    y = cp_unpack(y, ey);
    c = cp_unpack(c, ec);
    d = cp_unpack(d, ed);
    float r = d/c;
    int er = ed - ec;
    float den = c + cp_scale(d*r, 2*er);
    return {cp_sum(x, c, ex, y, d, ey+er, den, -ec),
            swap ? cp_sum(-y, c, ey, x, d, ex+er, den, -ec)
                 : cp_sum(y, c, ey, -x, d, ex+er, den, -ec)};
}

__aicore__ inline Pair pair_abs(Pair z) {
    float m = cp_abs(z.r), n = cp_abs(z.i);
    if (cp_inf(m) || cp_inf(n)) return {cp_float(0x7f800000u), 0};
    if (cp_nan(m) || cp_nan(n)) return {cp_float(0x7fc00000u), 0};
    if (cp_bits(m) < cp_bits(n)) { float t = m; m = n; n = t; }
    if (!cp_bits(n)) return {m, 0};
    int em, en;
    m = cp_unpack(m, em);
    n = cp_unpack(n, en);
    float r = cp_scale(n/m, en-em);
    // Newton iteration for sqrt on [1,2].
    float t = 1 + r*r, s = 1;
    for (int j = 0; j < 4; ++j) s = 0.5f * (s + t/s);
    return {cp_scale(m*s, em), 0};
}

// Reduce a binary32 angle to [-pi/4,pi/4]. Multiply its 24-bit significand
// by floor(2/pi * 2^192), little endian. Extract two quadrant bits and 62
// fractional bits around the binary point without subtracting large floats.
__aicore__ inline Pair cp_sincos(float x) {
    float t = cp_abs(x);
    if (t < 0.0001f) return {x, 1};
    unsigned q = 0;
    if (t > 0.78539816f) {
        const uint32_t limbs[] = {0x3c439041u, 0xdb629599u, 0xf534ddc0u,
                                  0xfc2757d1u, 0x4e441529u, 0xa2f9836eu};
        uint32_t p[7];
        uint32_t m = (cp_bits(t) & 0x7fffffu) | 0x800000u;
        uint64_t carry = 0;
        for (int j = 0; j < 6; ++j) {
            carry += uint64_t(m) * limbs[j];
            p[j] = uint32_t(carry);
            carry >>= 32;
        }
        p[6] = uint32_t(carry);
        int bit = 192 + 23 - (int(cp_bits(t) >> 23) - 127) - 62;
        int idx = bit / 32, offset = bit % 32;
        uint64_t w = (uint64_t(p[idx]) | (uint64_t(p[idx+1]) << 32)) >> offset;
        if (offset) w |= uint64_t(p[idx+2]) << (64-offset);
        q = unsigned(w >> 62);
        uint64_t f = w & ((1ull << 62) - 1);
        bool round_up = f >= (1ull << 61);
        if (round_up) { ++q; f = (1ull << 62) - f; }
        // AIV scalar conversion can narrow a 64-bit integer before casting
        // to float. Convert two signed 31-bit chunks, retaining small angles.
        float fraction = float(int(f >> 31)) * 0x1p-31f
                       + float(int(f & 0x7fffffffu)) * 0x1p-62f;
        t = fraction * 1.5707963267948966f;
        if (round_up) t = -t;
    }
    float u = t*t;
    float s = t + t*u*(-1.f/6 + u*(1.f/120 + u*(-1.f/5040 + u/362880)));
    float c = 1 + u*(-0.5f + u*(1.f/24 + u*(-1.f/720 + u*(1.f/40320 - u/3628800))));
    if (q & 1) { float tmp = s; s = c; c = -tmp; }
    if (q & 2) { s = -s; c = -c; }
    return {cp_sign(s, x), c};
}

// exp(x) = exp(r) * 2^e. Split ln(2) makes the first subtraction exact.
// Clamp only beyond the range where any nonzero binary32 factor could help.
__aicore__ inline float cp_exp_split(float x, int& e) {
    if (x > 200) { e = 300; return 1; }
    if (x < -200) { e = -300; return 1; }
    e = int(x * 1.44269504f + (x < 0 ? -0.5f : 0.5f));
    float r = (x - e * 0.693145751953125f) - e * 1.42860682e-6f;
    return 1 + r*(1 + r*(0.5f + r*(1.f/6 + r*(1.f/24 + r*(1.f/120
           + r*(1.f/720 + r*(1.f/5040 + r/40320)))))));
}

__aicore__ inline float cp_scaled_product(float x, float m, int e) {
    int ex;
    float t = cp_unpack(x, ex);
    return cp_scale(t*m, e+ex);
}

__aicore__ inline Pair pair_exp(Pair z) {
    const float nan = cp_float(0x7fc00000u);
    if (cp_inf(z.i) || cp_nan(z.i)) {
        if (cp_inf(z.r)) return z.r < 0 ? Pair{0, cp_sign(0, z.i)} : Pair{z.r, nan};
        return {nan, nan};
    }
    if (cp_nan(z.r)) return {nan, cp_bits(cp_abs(z.i)) ? nan : z.i};
    Pair f = cp_sincos(z.i);
    int e;
    float m = cp_exp_split(z.r, e);
    return {cp_scaled_product(f.i, m, e), cp_scaled_product(f.r, m, e)};
}

__aicore__ inline Pair cp_trig(Pair z, bool cosine) {
    const float nan = cp_float(0x7fc00000u), inf = cp_float(0x7f800000u);
    if (cp_inf(z.r) || cp_nan(z.r)) {
        if (cp_inf(z.i)) return cosine ? Pair{inf, nan} : Pair{nan, inf};
        return {nan, cp_bits(cp_abs(z.i)) ? nan : (cosine ? 0.f : z.i)};
    }
    if (cp_nan(z.i)) {
        if (!cp_bits(cp_abs(z.r))) return cosine ? Pair{nan, z.r} : Pair{z.r, nan};
        return {nan, nan};
    }
    Pair f = cp_sincos(z.r);
    float a = cosine ? f.i : f.r, b = cp_sign(cosine ? -f.r : f.i, z.i);
    float y = cp_abs(z.i);
    // Below this threshold cosh(y) rounds to 1 and sinh(y) to y.
    // Avoid multiplying subnormal inputs directly on flush-to-zero cores.
    if (y < 0.0001f) {
        int ey;
        float my = cp_unpack(y, ey);
        return {a, cp_scaled_product(b, my, ey)};
    }
    int e;
    float m = cp_exp_split(y, e);
    if (y >= 9) return {cp_scaled_product(a, m, e-1), cp_scaled_product(b, m, e-1)};
    float h = cp_scale(m, e);
    float ch = (h + 1/h)*0.5f;
    float sh = (h - 1/h)*0.5f;
    if (y < 0.5f) {
        float t = y*y;
        sh = y*(1 + t*(1.f/6 + t*(1.f/120 + t/5040)));
    }
    return {cp_scaled_product(a, ch, 0), cp_scaled_product(b, sh, 0)};
}

__aicore__ inline Pair pair_sin(Pair z) { return cp_trig(z, false); }
__aicore__ inline Pair pair_cos(Pair z) { return cp_trig(z, true); }
)MATH";
