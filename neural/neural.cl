// This file is part of the Conscious Artificial Intelligence project
// located at:
// https://sourceforge.net/projects/cai/

// The kernels build with -cl-fast-relaxed-math and PoCL runs them with the
// host's FP traps unmasked, so the helpers below keep every intermediate finite.
// Squares are taken of |x| capped here (or at CAI_SQUARE_CAP where a product
// follows), so they stay finite.
#define CAI_SQRT_FLT_MAX 1.8e19f
#define CAI_SQUARE_CAP 1e15f

// sqrt(x*x + 1), which is |x| in single precision once |x| > 1e4.
static inline float cai_sqrt_square_plus1(const float x)
{
  const float a = fabs(x);
  const float ac = fmin(a, CAI_SQUARE_CAP);
  return (a > CAI_SQUARE_CAP) ? a : sqrt(ac * ac + 1.0f);
}

// ISRU: x / sqrt(1 + alpha*x^2). Past |x| = 1e15 the result is +-1/sqrt(alpha)
// in single precision, so the clamp is exact for alpha > 1e-22.
static inline float cai_isru(const float x, const float alpha)
{
  const float xc = clamp(x, -CAI_SQUARE_CAP, CAI_SQUARE_CAP);
  return xc / sqrt(fmax(1.0f + alpha * xc * xc, FLT_MIN));
}

// exp with its argument floored at -87 (exp(-87) = 1.6e-38): PoCL's exp traps
// on far-negative arguments under unmasked FP exceptions instead of underflowing.
static inline float cai_exp_floored(const float x)
{
  return exp(fmax(x, -87.0f));
}

// erf with its argument clamped to [-10, 10], where it is already +-1.0f: PoCL's
// erf traps on huge arguments.
static inline float cai_erf(const float x)
{
  return erf(clamp(x, -10.0f, 10.0f));
}

// x minus the nearest multiple of 2*pi. The relaxed-math sin/cos are specified
// on [-pi, pi] only and may reduce a larger x with an error of |x| * 2^-24. The
// first fma is exact and the second subtracts the rounding error of the float
// 2*pi, so this error stays near 1e-7 up to the cap; fma() is never reassociated.
// Past 1e8 float spacing exceeds 2*pi and the result is noise anyway: x is
// clamped there because PoCL's own range reduction traps on huge arguments.
// Adding 2^23 rounds to an integer held in the low mantissa bits; rint() would
// trap on PoCL, whose float to int conversion also reads stale vector lanes.
#define CAI_TRIG_ARG_CAP 1e8f
static inline float cai_reduce_angle(const float x)
{
  const float a = fmin(fabs(x), CAI_TRIG_ARG_CAP);
  const float q = a * 0.15915494f;
  const float Rounded = (float)(as_int(q + 8388608.0f) - 0x4B000000);
  const float Turns = (q < 8388608.0f) ? Rounded : q;
  const float r = fma(-Turns, -1.7484556e-7f, fma(-Turns, 6.2831855f, a));
  return (x < 0.0f) ? -r : r;
}
static inline float cai_sin(const float x)
{
  return sin(cai_reduce_angle(x));
}
static inline float cai_cos(const float x)
{
  return cos(cai_reduce_angle(x));
}

// The lower of the two pixels a bilinear sample at coordinate x reads. floor()
// would trap on PoCL, whose scalar floor and rint convert all four lanes of the
// vector register, stale ones included. A negative integer gives x - 1, which
// moves the whole weight to the other pixel: the same sample.
static inline int cai_lower_pixel(const float x)
{
  return (int)x - (x < 0.0f);
}

// log of a positive x; above 1e18 it is taken of x*2^-64 plus 64*ln(2), since
// PoCL's log traps on large arguments (its denormal rescale overflows).
static inline float cai_log(const float x)
{
  const bool IsLarge = (x > 1e18f);
  const float scaled = IsLarge ? x * 0x1p-64f : x;
  return log(scaled) + (IsLarge ? 44.361419555836500f : 0.0f);
}

// tanh of x clamped to [-10, 10] (already +-1.0f there), from e = exp(-2|x|) so
// every intermediate stays in [0, 1] and a reassociated x * tanh cannot overflow.
static inline float cai_tanh(const float x)
{
  const float e = exp(-2.0f * fmin(fabs(x), 10.0f));
  return copysign((1.0f - e) / (1.0f + e), x);
}

// The activation applied in-register by the GEMM kernels after their fused
// bias-add, and by cai_activation for the same opcodes. Opcodes are the csAct*
// constants: 1 = ReLU, 2 = Sigmoid, 3 = HyperbolicTangent, 4 = Swish/SiLU,
// 5 = GELU (tanh approximation), 6 = GELUErf, 7 = HardSwish, 8 = HardSigmoid;
// 0/other = pass-through. This is every parameterless opcode, which is what the
// GEMM kernels can fuse: they carry no FParamA/B/C, so the host gate
// TNNetLayer.IsActivationFunctionInOpenCL passes them nothing else.
// cai_activation keeps its own cases for the parameterized activations
// (9, 10, 15, 18-21, 24-28, 40, 41, 43-55, 59, 68-70) and for the
// standalone-only ones that no GEMM fuses. PoCL if-converts the branches on v,
// so both sides of every branch run: each must stay finite for any finite v.
// Coded by Claude (AI).
static inline float cai_fused_act(float v, const int ActFN)
{
  if (ActFN == 1) // ReLU: max(x, 0)
  {
    return (v > 0.0f) ? v : 0.0f;
  }
  else if (ActFN == 2) // Sigmoid: numerically-stable two-branch 1/(1+exp(-x))
  {
    const float e = cai_exp_floored(-fabs(v)); // exp(-v) above zero, exp(v) below
    return (v > 0.0f) ? 1.0f / (1.0f + e) : e / (1.0f + e);
  }
  else if (ActFN == 3) // HyperbolicTangent
  {
    return cai_tanh(v);
  }
  else if (ActFN == 4) // Swish / SiLU: x * sigmoid(x), sigmoid in the same two-branch form
  {
    const float e = cai_exp_floored(-fabs(v));
    return (v > 0.0f) ? v / (1.0f + e) : v * e / (1.0f + e);
  }
  else if (ActFN == 5) // GELU (tanh approximation): x * 0.5 * (1 + tanh(arg))
  {
    const float SQRT_2_OVER_PI = 0.7978845608f;
    const float GELU_CONST = 0.044715f;
    // The cubic term drives arg past 100 by |x| ~ 15, and tanh is already 1.0f
    // in single precision by |arg| ~ 9, so clamping x to [-10,10] for the cube
    // changes no representable result.
    const float vc = clamp(v, -10.0f, 10.0f);
    const float arg = SQRT_2_OVER_PI * (vc + GELU_CONST * vc * vc * vc);
    return v * 0.5f * (1.0f + cai_tanh(arg));
  }
  else if (ActFN == 6) // GELUErf (exact form): x * 0.5 * (1 + erf(x/sqrt(2)))
  {
    const float INV_SQRT_2 = 0.7071067811865476f;
    return v * 0.5f * (1.0f + cai_erf(v * INV_SQRT_2));
  }
  else if (ActFN == 7) // HardSwish: x for x > 3, 0 for x < -3, else x*(x+3)/6
  {
    const float vc = clamp(v, -3.0f, 3.0f); // keeps the speculated product finite
    if (v > 3.0f) return v;
    if (v < -3.0f) return 0.0f;
    return vc * (vc + 3.0f) / 6.0f;
  }
  else if (ActFN == 8) // HardSigmoid: 1 for x > 3, 0 for x < -3, else (x+3)/6
  {
    if (v > 3.0f) return 1.0f;
    if (v < -3.0f) return 0.0f;
    return (v + 3.0f) / 6.0f;
  }
  return v;
}

// CAI Dot Product
// A vectors (A1, A2, A3, ...) are operated with a number of
// B vectors (B1, B2, B3, ...) via dot product. There is a resulting vector
// R with all dot products A1.B1 .. A1.B2 .. A2.B1 .. AN.BN .
// A vectors are sometimes interleaved.
__kernel void cai_dot_product
(
  const int FThreadCount,
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  int ActFN,
  __global float* FInputBufferAs,
  __global float* FInputBufferBs,
  __global float* FResultBuffer,
  // Optional fused bias: when UseBias != 0, FRowBias[a_id] (one float per A
  // row, FNumAs in all) is added to the reduced dot product BEFORE the
  // activation, so an inference forward computes act(W.x + b) entirely on the
  // device. When UseBias == 0 the pointer is unread and may be NULL.
  // Coded by Claude (AI).
  const int UseBias,
  __global const float* FRowBias
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);

  if ( (a_id < FNumAs) && (b_id < FNumBs) )
  {
    const int VectBPos = b_id * FSize;

    float DotProductResult = 0;
    int i = 0;

    const int FSizeMinus8  = FSize -  8;
    const int FSizeMinus32 = FSize - 32;

    while (i < FSizeMinus32)
    {
      const int startBPos = i + VectBPos;

      DotProductResult =
        mad(FInputBufferAs[a_id + (i+ 0)*FNumAs], FInputBufferBs[startBPos +  0],
        mad(FInputBufferAs[a_id + (i+ 1)*FNumAs], FInputBufferBs[startBPos +  1],
        mad(FInputBufferAs[a_id + (i+ 2)*FNumAs], FInputBufferBs[startBPos +  2],
        mad(FInputBufferAs[a_id + (i+ 3)*FNumAs], FInputBufferBs[startBPos +  3],
        mad(FInputBufferAs[a_id + (i+ 4)*FNumAs], FInputBufferBs[startBPos +  4],
        mad(FInputBufferAs[a_id + (i+ 5)*FNumAs], FInputBufferBs[startBPos +  5],
        mad(FInputBufferAs[a_id + (i+ 6)*FNumAs], FInputBufferBs[startBPos +  6],
        mad(FInputBufferAs[a_id + (i+ 7)*FNumAs], FInputBufferBs[startBPos +  7],
        mad(FInputBufferAs[a_id + (i+ 8)*FNumAs], FInputBufferBs[startBPos +  8],
        mad(FInputBufferAs[a_id + (i+ 9)*FNumAs], FInputBufferBs[startBPos +  9],
        mad(FInputBufferAs[a_id + (i+10)*FNumAs], FInputBufferBs[startBPos + 10],
        mad(FInputBufferAs[a_id + (i+11)*FNumAs], FInputBufferBs[startBPos + 11],
        mad(FInputBufferAs[a_id + (i+12)*FNumAs], FInputBufferBs[startBPos + 12],
        mad(FInputBufferAs[a_id + (i+13)*FNumAs], FInputBufferBs[startBPos + 13],
        mad(FInputBufferAs[a_id + (i+14)*FNumAs], FInputBufferBs[startBPos + 14],
        mad(FInputBufferAs[a_id + (i+15)*FNumAs], FInputBufferBs[startBPos + 15],
        mad(FInputBufferAs[a_id + (i+16)*FNumAs], FInputBufferBs[startBPos + 16],
        mad(FInputBufferAs[a_id + (i+17)*FNumAs], FInputBufferBs[startBPos + 17],
        mad(FInputBufferAs[a_id + (i+18)*FNumAs], FInputBufferBs[startBPos + 18],
        mad(FInputBufferAs[a_id + (i+19)*FNumAs], FInputBufferBs[startBPos + 19],
        mad(FInputBufferAs[a_id + (i+20)*FNumAs], FInputBufferBs[startBPos + 20],
        mad(FInputBufferAs[a_id + (i+21)*FNumAs], FInputBufferBs[startBPos + 21],
        mad(FInputBufferAs[a_id + (i+22)*FNumAs], FInputBufferBs[startBPos + 22],
        mad(FInputBufferAs[a_id + (i+23)*FNumAs], FInputBufferBs[startBPos + 23],
        mad(FInputBufferAs[a_id + (i+24)*FNumAs], FInputBufferBs[startBPos + 24],
        mad(FInputBufferAs[a_id + (i+25)*FNumAs], FInputBufferBs[startBPos + 25],
        mad(FInputBufferAs[a_id + (i+26)*FNumAs], FInputBufferBs[startBPos + 26],
        mad(FInputBufferAs[a_id + (i+27)*FNumAs], FInputBufferBs[startBPos + 27],
        mad(FInputBufferAs[a_id + (i+28)*FNumAs], FInputBufferBs[startBPos + 28],
        mad(FInputBufferAs[a_id + (i+29)*FNumAs], FInputBufferBs[startBPos + 29],
        mad(FInputBufferAs[a_id + (i+30)*FNumAs], FInputBufferBs[startBPos + 30],
        mad(FInputBufferAs[a_id + (i+31)*FNumAs], FInputBufferBs[startBPos + 31],
        DotProductResult
        ))))))))
        ))))))))
        ))))))))
        ))))))));

      i += 32;
    }

    while (i < FSizeMinus8)
    {
      const int startBPos = i + VectBPos;

      DotProductResult =
        mad(FInputBufferAs[a_id + (i+0)*FNumAs], FInputBufferBs[startBPos + 0],
        mad(FInputBufferAs[a_id + (i+1)*FNumAs], FInputBufferBs[startBPos + 1],
        mad(FInputBufferAs[a_id + (i+2)*FNumAs], FInputBufferBs[startBPos + 2],
        mad(FInputBufferAs[a_id + (i+3)*FNumAs], FInputBufferBs[startBPos + 3],
        mad(FInputBufferAs[a_id + (i+4)*FNumAs], FInputBufferBs[startBPos + 4],
        mad(FInputBufferAs[a_id + (i+5)*FNumAs], FInputBufferBs[startBPos + 5],
        mad(FInputBufferAs[a_id + (i+6)*FNumAs], FInputBufferBs[startBPos + 6],
        mad(FInputBufferAs[a_id + (i+7)*FNumAs], FInputBufferBs[startBPos + 7],
        DotProductResult))))))));
      i += 8;
    }

    while (i < FSize)
    {
      DotProductResult =
        mad(FInputBufferAs[a_id + i*FNumAs], FInputBufferBs[i + VectBPos], DotProductResult);
        i += 1;
    }

    // Fused bias-add (see the FRowBias arg comment): act must see W.x + b.
    if (UseBias != 0) DotProductResult += FRowBias[a_id];

    // Optional fused activation, applied in-register to the reduced dot product
    // before it is written back, so an inference forward skips the host-side
    // bias-add + activation sweep over the whole output volume. cai_fused_act
    // holds the math (shared with cai_activation), so device and host agree to
    // ~1e-6. Coded by Claude (AI).
    DotProductResult = cai_fused_act(DotProductResult, ActFN);

    FResultBuffer[b_id * FNumAs + a_id] = DotProductResult;
  }
} // end of kernel

// cai_dot_product with a half B, read through vload_half; the FP32 weights and
// the float accumulator are unchanged. Same accuracy note as cai_dot_product_int8_h.
__kernel void cai_dot_product_h
(
  const int FThreadCount,
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  int ActFN,
  __global float* FInputBufferAs,
  __global const half* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);

  if ( (a_id < FNumAs) && (b_id < FNumBs) )
  {
    const int VectBPos = b_id * FSize;

    float DotProductResult = 0;
    int i = 0;

    const int FSizeMinus8  = FSize -  8;
    const int FSizeMinus32 = FSize - 32;

    while (i < FSizeMinus32)
    {
      const int startBPos = i + VectBPos;

      DotProductResult =
        mad(FInputBufferAs[a_id + (i+ 0)*FNumAs], vload_half(startBPos +  0, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 1)*FNumAs], vload_half(startBPos +  1, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 2)*FNumAs], vload_half(startBPos +  2, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 3)*FNumAs], vload_half(startBPos +  3, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 4)*FNumAs], vload_half(startBPos +  4, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 5)*FNumAs], vload_half(startBPos +  5, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 6)*FNumAs], vload_half(startBPos +  6, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 7)*FNumAs], vload_half(startBPos +  7, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 8)*FNumAs], vload_half(startBPos +  8, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 9)*FNumAs], vload_half(startBPos +  9, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+10)*FNumAs], vload_half(startBPos + 10, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+11)*FNumAs], vload_half(startBPos + 11, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+12)*FNumAs], vload_half(startBPos + 12, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+13)*FNumAs], vload_half(startBPos + 13, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+14)*FNumAs], vload_half(startBPos + 14, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+15)*FNumAs], vload_half(startBPos + 15, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+16)*FNumAs], vload_half(startBPos + 16, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+17)*FNumAs], vload_half(startBPos + 17, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+18)*FNumAs], vload_half(startBPos + 18, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+19)*FNumAs], vload_half(startBPos + 19, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+20)*FNumAs], vload_half(startBPos + 20, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+21)*FNumAs], vload_half(startBPos + 21, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+22)*FNumAs], vload_half(startBPos + 22, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+23)*FNumAs], vload_half(startBPos + 23, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+24)*FNumAs], vload_half(startBPos + 24, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+25)*FNumAs], vload_half(startBPos + 25, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+26)*FNumAs], vload_half(startBPos + 26, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+27)*FNumAs], vload_half(startBPos + 27, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+28)*FNumAs], vload_half(startBPos + 28, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+29)*FNumAs], vload_half(startBPos + 29, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+30)*FNumAs], vload_half(startBPos + 30, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+31)*FNumAs], vload_half(startBPos + 31, FInputBufferBs),
        DotProductResult
        ))))))))
        ))))))))
        ))))))))
        ))))))));

      i += 32;
    }

    while (i < FSizeMinus8)
    {
      const int startBPos = i + VectBPos;

      DotProductResult =
        mad(FInputBufferAs[a_id + (i+0)*FNumAs], vload_half(startBPos + 0, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+1)*FNumAs], vload_half(startBPos + 1, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+2)*FNumAs], vload_half(startBPos + 2, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+3)*FNumAs], vload_half(startBPos + 3, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+4)*FNumAs], vload_half(startBPos + 4, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+5)*FNumAs], vload_half(startBPos + 5, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+6)*FNumAs], vload_half(startBPos + 6, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+7)*FNumAs], vload_half(startBPos + 7, FInputBufferBs),
        DotProductResult))))))));
      i += 8;
    }

    while (i < FSize)
    {
      DotProductResult =
        mad(FInputBufferAs[a_id + i*FNumAs], vload_half(i + VectBPos, FInputBufferBs), DotProductResult);
        i += 1;
    }

    // The fused bias and activation, in cai_dot_product's order.
    if (UseBias != 0) DotProductResult += FRowBias[a_id];
    DotProductResult = cai_fused_act(DotProductResult, ActFN);

    FResultBuffer[b_id * FNumAs + a_id] = DotProductResult;
  }
} // end of kernel

// Int8-weight twin of cai_dot_product: the A operand is per-output-row
// symmetric int8 codes (dequantized value = code * FScales[a_id]) stored in
// the SAME interleaved layout ([a_id + i*FNumAs], one byte per element), so
// adjacent work-items read adjacent bytes - 4 lanes per 32-bit transaction,
// 1/4 of the FP32 weight traffic. Codes convert to float in-register
// (convert_float on OpenCL's signed char); the per-row scale is applied ONCE
// to the reduced raw code sum, before the fused bias-add, mirroring the host
// fused kernel (TNNetVolume.DotProductInt8 + deferred scale) so device and
// host agree to normal float tolerance. B, the result layout, and the fused
// bias/activation tail (args 8/9, the cai_fused_act opcodes) are identical to
// cai_dot_product; FScales rides as arg 10. Coded by Claude (AI).
__kernel void cai_dot_product_int8
(
  const int FThreadCount,
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  int ActFN,
  __global const char* FInputBufferAs,
  __global float* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);

  if ( (a_id < FNumAs) && (b_id < FNumBs) )
  {
    const int VectBPos = b_id * FSize;

    float DotProductResult = 0;
    int i = 0;

    const int FSizeMinus8  = FSize -  8;
    const int FSizeMinus32 = FSize - 32;

    while (i < FSizeMinus32)
    {
      const int startBPos = i + VectBPos;

      DotProductResult =
        mad(convert_float(FInputBufferAs[a_id + (i+ 0)*FNumAs]), FInputBufferBs[startBPos +  0],
        mad(convert_float(FInputBufferAs[a_id + (i+ 1)*FNumAs]), FInputBufferBs[startBPos +  1],
        mad(convert_float(FInputBufferAs[a_id + (i+ 2)*FNumAs]), FInputBufferBs[startBPos +  2],
        mad(convert_float(FInputBufferAs[a_id + (i+ 3)*FNumAs]), FInputBufferBs[startBPos +  3],
        mad(convert_float(FInputBufferAs[a_id + (i+ 4)*FNumAs]), FInputBufferBs[startBPos +  4],
        mad(convert_float(FInputBufferAs[a_id + (i+ 5)*FNumAs]), FInputBufferBs[startBPos +  5],
        mad(convert_float(FInputBufferAs[a_id + (i+ 6)*FNumAs]), FInputBufferBs[startBPos +  6],
        mad(convert_float(FInputBufferAs[a_id + (i+ 7)*FNumAs]), FInputBufferBs[startBPos +  7],
        mad(convert_float(FInputBufferAs[a_id + (i+ 8)*FNumAs]), FInputBufferBs[startBPos +  8],
        mad(convert_float(FInputBufferAs[a_id + (i+ 9)*FNumAs]), FInputBufferBs[startBPos +  9],
        mad(convert_float(FInputBufferAs[a_id + (i+10)*FNumAs]), FInputBufferBs[startBPos + 10],
        mad(convert_float(FInputBufferAs[a_id + (i+11)*FNumAs]), FInputBufferBs[startBPos + 11],
        mad(convert_float(FInputBufferAs[a_id + (i+12)*FNumAs]), FInputBufferBs[startBPos + 12],
        mad(convert_float(FInputBufferAs[a_id + (i+13)*FNumAs]), FInputBufferBs[startBPos + 13],
        mad(convert_float(FInputBufferAs[a_id + (i+14)*FNumAs]), FInputBufferBs[startBPos + 14],
        mad(convert_float(FInputBufferAs[a_id + (i+15)*FNumAs]), FInputBufferBs[startBPos + 15],
        mad(convert_float(FInputBufferAs[a_id + (i+16)*FNumAs]), FInputBufferBs[startBPos + 16],
        mad(convert_float(FInputBufferAs[a_id + (i+17)*FNumAs]), FInputBufferBs[startBPos + 17],
        mad(convert_float(FInputBufferAs[a_id + (i+18)*FNumAs]), FInputBufferBs[startBPos + 18],
        mad(convert_float(FInputBufferAs[a_id + (i+19)*FNumAs]), FInputBufferBs[startBPos + 19],
        mad(convert_float(FInputBufferAs[a_id + (i+20)*FNumAs]), FInputBufferBs[startBPos + 20],
        mad(convert_float(FInputBufferAs[a_id + (i+21)*FNumAs]), FInputBufferBs[startBPos + 21],
        mad(convert_float(FInputBufferAs[a_id + (i+22)*FNumAs]), FInputBufferBs[startBPos + 22],
        mad(convert_float(FInputBufferAs[a_id + (i+23)*FNumAs]), FInputBufferBs[startBPos + 23],
        mad(convert_float(FInputBufferAs[a_id + (i+24)*FNumAs]), FInputBufferBs[startBPos + 24],
        mad(convert_float(FInputBufferAs[a_id + (i+25)*FNumAs]), FInputBufferBs[startBPos + 25],
        mad(convert_float(FInputBufferAs[a_id + (i+26)*FNumAs]), FInputBufferBs[startBPos + 26],
        mad(convert_float(FInputBufferAs[a_id + (i+27)*FNumAs]), FInputBufferBs[startBPos + 27],
        mad(convert_float(FInputBufferAs[a_id + (i+28)*FNumAs]), FInputBufferBs[startBPos + 28],
        mad(convert_float(FInputBufferAs[a_id + (i+29)*FNumAs]), FInputBufferBs[startBPos + 29],
        mad(convert_float(FInputBufferAs[a_id + (i+30)*FNumAs]), FInputBufferBs[startBPos + 30],
        mad(convert_float(FInputBufferAs[a_id + (i+31)*FNumAs]), FInputBufferBs[startBPos + 31],
        DotProductResult
        ))))))))
        ))))))))
        ))))))))
        ))))))));

      i += 32;
    }

    while (i < FSizeMinus8)
    {
      const int startBPos = i + VectBPos;

      DotProductResult =
        mad(convert_float(FInputBufferAs[a_id + (i+0)*FNumAs]), FInputBufferBs[startBPos + 0],
        mad(convert_float(FInputBufferAs[a_id + (i+1)*FNumAs]), FInputBufferBs[startBPos + 1],
        mad(convert_float(FInputBufferAs[a_id + (i+2)*FNumAs]), FInputBufferBs[startBPos + 2],
        mad(convert_float(FInputBufferAs[a_id + (i+3)*FNumAs]), FInputBufferBs[startBPos + 3],
        mad(convert_float(FInputBufferAs[a_id + (i+4)*FNumAs]), FInputBufferBs[startBPos + 4],
        mad(convert_float(FInputBufferAs[a_id + (i+5)*FNumAs]), FInputBufferBs[startBPos + 5],
        mad(convert_float(FInputBufferAs[a_id + (i+6)*FNumAs]), FInputBufferBs[startBPos + 6],
        mad(convert_float(FInputBufferAs[a_id + (i+7)*FNumAs]), FInputBufferBs[startBPos + 7],
        DotProductResult))))))));
      i += 8;
    }

    while (i < FSize)
    {
      DotProductResult =
        mad(convert_float(FInputBufferAs[a_id + i*FNumAs]), FInputBufferBs[i + VectBPos], DotProductResult);
        i += 1;
    }

    // Deferred per-row dequantization scale: applied ONCE to the raw code sum,
    // BEFORE the (FP32, unscaled) bias - same order as the host fused path.
    DotProductResult *= FScales[a_id];

    // Fused bias-add (see cai_dot_product): act must see W.x + b.
    if (UseBias != 0) DotProductResult += FRowBias[a_id];

    // Fused activation, the same cai_fused_act call as cai_dot_product.
    DotProductResult = cai_fused_act(DotProductResult, ActFN);

    FResultBuffer[b_id * FNumAs + a_id] = DotProductResult;
  }
} // end of kernel

// HALF-ACTIVATION twin of cai_dot_product_int8. The A operand is unchanged
// (per-row symmetric int8 codes + per-row FP32 scales); only B - the im2col
// column matrix, the operand every one of the FNumAs output rows re-reads -
// is stored as half, halving the device read traffic that dominates a
// convolution GEMM. half is used as a STORAGE format only: every element is
// read through vload_half, which is core OpenCL (no cl_khr_fp16, no half
// arithmetic anywhere) and returns a float, so the mad chain, the accumulator,
// the deferred per-row scale, the fused bias and the fused activation are
// bit-for-bit the same code as cai_dot_product_int8. The result buffer stays
// FP32. The int8 code needs no convert_float: OpenCL's scalar implicit
// conversion picks the float mad overload, and every char is exactly
// representable in float, so the cast would be a no-op. B carries ~5e-4
// relative error, so this kernel does NOT hold the 1e-4 parity tolerance the
// FP32 path is tested at. Coded by Claude (AI).
__kernel void cai_dot_product_int8_h
(
  const int FThreadCount,
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  int ActFN,
  __global const char* FInputBufferAs,
  __global const half* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);

  if ( (a_id < FNumAs) && (b_id < FNumBs) )
  {
    const int VectBPos = b_id * FSize;

    float DotProductResult = 0;
    int i = 0;

    const int FSizeMinus8  = FSize -  8;
    const int FSizeMinus32 = FSize - 32;

    while (i < FSizeMinus32)
    {
      const int startBPos = i + VectBPos;

      DotProductResult =
        mad(FInputBufferAs[a_id + (i+ 0)*FNumAs], vload_half(startBPos +  0, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 1)*FNumAs], vload_half(startBPos +  1, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 2)*FNumAs], vload_half(startBPos +  2, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 3)*FNumAs], vload_half(startBPos +  3, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 4)*FNumAs], vload_half(startBPos +  4, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 5)*FNumAs], vload_half(startBPos +  5, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 6)*FNumAs], vload_half(startBPos +  6, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 7)*FNumAs], vload_half(startBPos +  7, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 8)*FNumAs], vload_half(startBPos +  8, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 9)*FNumAs], vload_half(startBPos +  9, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+10)*FNumAs], vload_half(startBPos + 10, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+11)*FNumAs], vload_half(startBPos + 11, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+12)*FNumAs], vload_half(startBPos + 12, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+13)*FNumAs], vload_half(startBPos + 13, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+14)*FNumAs], vload_half(startBPos + 14, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+15)*FNumAs], vload_half(startBPos + 15, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+16)*FNumAs], vload_half(startBPos + 16, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+17)*FNumAs], vload_half(startBPos + 17, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+18)*FNumAs], vload_half(startBPos + 18, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+19)*FNumAs], vload_half(startBPos + 19, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+20)*FNumAs], vload_half(startBPos + 20, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+21)*FNumAs], vload_half(startBPos + 21, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+22)*FNumAs], vload_half(startBPos + 22, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+23)*FNumAs], vload_half(startBPos + 23, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+24)*FNumAs], vload_half(startBPos + 24, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+25)*FNumAs], vload_half(startBPos + 25, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+26)*FNumAs], vload_half(startBPos + 26, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+27)*FNumAs], vload_half(startBPos + 27, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+28)*FNumAs], vload_half(startBPos + 28, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+29)*FNumAs], vload_half(startBPos + 29, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+30)*FNumAs], vload_half(startBPos + 30, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+31)*FNumAs], vload_half(startBPos + 31, FInputBufferBs),
        DotProductResult
        ))))))))
        ))))))))
        ))))))))
        ))))))));

      i += 32;
    }

    while (i < FSizeMinus8)
    {
      const int startBPos = i + VectBPos;

      DotProductResult =
        mad(FInputBufferAs[a_id + (i+ 0)*FNumAs], vload_half(startBPos +  0, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 1)*FNumAs], vload_half(startBPos +  1, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 2)*FNumAs], vload_half(startBPos +  2, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 3)*FNumAs], vload_half(startBPos +  3, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 4)*FNumAs], vload_half(startBPos +  4, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 5)*FNumAs], vload_half(startBPos +  5, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 6)*FNumAs], vload_half(startBPos +  6, FInputBufferBs),
        mad(FInputBufferAs[a_id + (i+ 7)*FNumAs], vload_half(startBPos +  7, FInputBufferBs),
        DotProductResult))))))));
      i += 8;
    }

    while (i < FSize)
    {
      DotProductResult =
        mad(FInputBufferAs[a_id + i*FNumAs],
          vload_half(i + VectBPos, FInputBufferBs), DotProductResult);
        i += 1;
    }

    // Deferred per-row dequantization scale, the fused bias and the fused
    // activation, in cai_dot_product_int8's order.
    DotProductResult *= FScales[a_id];
    if (UseBias != 0) DotProductResult += FRowBias[a_id];
    DotProductResult = cai_fused_act(DotProductResult, ActFN);

    FResultBuffer[b_id * FNumAs + a_id] = DotProductResult;
  }
} // end of kernel

// SPLIT-K PASS 1. cai_dot_product_int8 gives one work-item per (output row,
// sample), so a decode GEMV (FNumBs=1) launches only FNumAs work-items and
// leaves a large device mostly idle. This kernel adds a third grid axis over
// the reduction: work-item (a_id, b_id, s) sums the slab
// [s*KChunk, (s+1)*KChunk) of row a_id and writes its RAW code sum (no scale,
// no bias, no activation) to FPartialBuffer. The A operand keeps the
// codes[a + i*FNumAs] layout, so consecutive a_id lanes still read consecutive
// bytes; splitting across work-GROUPS rather than lanes is what preserves that.
// cai_dot_product_int8_splitk_reduce finishes the job. Coded by Claude (AI).
__kernel void cai_dot_product_int8_splitk
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int KSplits,
  __global const char* FInputBufferAs,
  __global const float* FInputBufferBs,
  __global float* FPartialBuffer
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);
  const int s    = get_global_id(2);

  if ( (a_id < FNumAs) && (b_id < FNumBs) && (s < KSplits) )
  {
    const int KChunk = (FSize + KSplits - 1) / KSplits;
    const int kStart = s * KChunk;
    int kEnd = kStart + KChunk;
    if (kEnd > FSize) kEnd = FSize;

    float PartialResult = 0;
    int i = kStart;

    if (i < kEnd)
    {
      const int VectBPos = b_id * FSize;
      const int kEndMinus8 = kEnd - 8;

      while (i < kEndMinus8)
      {
        const int startBPos = i + VectBPos;

        PartialResult =
          mad(convert_float(FInputBufferAs[a_id + (i+0)*FNumAs]), FInputBufferBs[startBPos + 0],
          mad(convert_float(FInputBufferAs[a_id + (i+1)*FNumAs]), FInputBufferBs[startBPos + 1],
          mad(convert_float(FInputBufferAs[a_id + (i+2)*FNumAs]), FInputBufferBs[startBPos + 2],
          mad(convert_float(FInputBufferAs[a_id + (i+3)*FNumAs]), FInputBufferBs[startBPos + 3],
          mad(convert_float(FInputBufferAs[a_id + (i+4)*FNumAs]), FInputBufferBs[startBPos + 4],
          mad(convert_float(FInputBufferAs[a_id + (i+5)*FNumAs]), FInputBufferBs[startBPos + 5],
          mad(convert_float(FInputBufferAs[a_id + (i+6)*FNumAs]), FInputBufferBs[startBPos + 6],
          mad(convert_float(FInputBufferAs[a_id + (i+7)*FNumAs]), FInputBufferBs[startBPos + 7],
          PartialResult))))))));
        i += 8;
      }

      while (i < kEnd)
      {
        PartialResult =
          mad(convert_float(FInputBufferAs[a_id + i*FNumAs]), FInputBufferBs[i + VectBPos], PartialResult);
        i += 1;
      }
    }

    // Slab-major layout: pass 1 writes and pass 2 reads with consecutive a_id
    // lanes hitting consecutive floats, so both passes stay coalesced.
    FPartialBuffer[s * FNumAs * FNumBs + b_id * FNumAs + a_id] = PartialResult;
  }
} // end of kernel

// cai_dot_product_int8_splitk with a half B, read through vload_half. Partials
// are float: a raw slab sum can exceed 65504, half's maximum. Coded by Claude (AI).
__kernel void cai_dot_product_int8_splitk_h
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int KSplits,
  __global const char* FInputBufferAs,
  __global const half* FInputBufferBs,
  __global float* FPartialBuffer
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);
  const int s    = get_global_id(2);

  if ( (a_id < FNumAs) && (b_id < FNumBs) && (s < KSplits) )
  {
    const int KChunk = (FSize + KSplits - 1) / KSplits;
    const int kStart = s * KChunk;
    int kEnd = kStart + KChunk;
    if (kEnd > FSize) kEnd = FSize;

    float PartialResult = 0;
    int i = kStart;

    if (i < kEnd)
    {
      const int VectBPos = b_id * FSize;
      const int kEndMinus8 = kEnd - 8;

      while (i < kEndMinus8)
      {
        const int startBPos = i + VectBPos;

        PartialResult =
          mad(FInputBufferAs[a_id + (i+ 0)*FNumAs], vload_half(startBPos +  0, FInputBufferBs),
          mad(FInputBufferAs[a_id + (i+ 1)*FNumAs], vload_half(startBPos +  1, FInputBufferBs),
          mad(FInputBufferAs[a_id + (i+ 2)*FNumAs], vload_half(startBPos +  2, FInputBufferBs),
          mad(FInputBufferAs[a_id + (i+ 3)*FNumAs], vload_half(startBPos +  3, FInputBufferBs),
          mad(FInputBufferAs[a_id + (i+ 4)*FNumAs], vload_half(startBPos +  4, FInputBufferBs),
          mad(FInputBufferAs[a_id + (i+ 5)*FNumAs], vload_half(startBPos +  5, FInputBufferBs),
          mad(FInputBufferAs[a_id + (i+ 6)*FNumAs], vload_half(startBPos +  6, FInputBufferBs),
          mad(FInputBufferAs[a_id + (i+ 7)*FNumAs], vload_half(startBPos +  7, FInputBufferBs),
          PartialResult))))))));
        i += 8;
      }

      while (i < kEnd)
      {
        PartialResult =
          mad(FInputBufferAs[a_id + i*FNumAs],
            vload_half(i + VectBPos, FInputBufferBs), PartialResult);
        i += 1;
      }
    }

    // Slab-major layout, same as cai_dot_product_int8_splitk: both passes stay
    // coalesced over a_id.
    FPartialBuffer[s * FNumAs * FNumBs + b_id * FNumAs + a_id] = PartialResult;
  }
} // end of kernel

// SPLIT-K PASS 1, Q4_0 WEIGHT twin. Same grid, same slab-major
// FPartialBuffer and the same reduce (cai_dot_product_int8_splitk_reduce) as
// cai_dot_product_int8_splitk, but the A operand is Q4_0: two 4-bit codes per
// byte in the interleaved layout FPackedAs[a + p*FNumAs] (p = k/2, low nibble
// = code k, high nibble = code k+1, both biased by +8), and one float scale
// per block of 32 codes, FBlockScales[a + blk*FNumAs]. Adjacent work-items
// still read adjacent bytes, at half the int8 traffic. The block scale is
// applied HERE, per block, so the partial is already dequantized and the
// reduce's per-row FScales must be 1. A slab is a whole number of blocks
// (FSize is a multiple of 32 - the TNNetVolumeQuant4 invariant), and a slab
// past the last block writes 0. Coded by Claude (AI).
__kernel void cai_dot_product_int4_splitk
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int KSplits,
  __global const uchar* FPackedAs,
  __global const float* FInputBufferBs,
  __global float* FPartialBuffer,
  __global const float* FBlockScales
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);
  const int s    = get_global_id(2);

  if ( (a_id < FNumAs) && (b_id < FNumBs) && (s < KSplits) )
  {
    const int BlockCount = FSize >> 5;
    const int BlocksPerSlab = (BlockCount + KSplits - 1) / KSplits;
    const int blkStart = s * BlocksPerSlab;
    int blkEnd = blkStart + BlocksPerSlab;
    if (blkEnd > BlockCount) blkEnd = BlockCount;

    float PartialResult = 0;
    // Pair index p = k/2 = 16*blk, so the packed position of a block's first
    // byte is a_id + 16*blk*FNumAs; the 16 bytes of a block are FNumAs apart.
    int PackedPos = a_id + (blkStart << 4) * FNumAs;
    __global const float* B = FInputBufferBs + b_id * FSize + (blkStart << 5);

    for (int blk = blkStart; blk < blkEnd; blk++)
    {
      float BlockSum = 0;
      for (int pair = 0; pair < 16; pair += 4)
      {
        const int Packed0 = FPackedAs[PackedPos];
        const int Packed1 = FPackedAs[PackedPos + FNumAs];
        const int Packed2 = FPackedAs[PackedPos + 2 * FNumAs];
        const int Packed3 = FPackedAs[PackedPos + 3 * FNumAs];
        const float8 Bv = vload8(0, B);
        BlockSum =
          mad(convert_float((Packed0 & 15) - 8), Bv.s0,
          mad(convert_float((Packed0 >> 4) - 8), Bv.s1,
          mad(convert_float((Packed1 & 15) - 8), Bv.s2,
          mad(convert_float((Packed1 >> 4) - 8), Bv.s3,
          mad(convert_float((Packed2 & 15) - 8), Bv.s4,
          mad(convert_float((Packed2 >> 4) - 8), Bv.s5,
          mad(convert_float((Packed3 & 15) - 8), Bv.s6,
          mad(convert_float((Packed3 >> 4) - 8), Bv.s7,
          BlockSum))))))));
        PackedPos += 4 * FNumAs;
        B += 8;
      }
      PartialResult = mad(BlockSum, FBlockScales[a_id + blk * FNumAs],
        PartialResult);
    }

    FPartialBuffer[s * FNumAs * FNumBs + b_id * FNumAs + a_id] = PartialResult;
  }
} // end of kernel

// HALF BLOCK SCALE twin of cai_dot_product_int4_splitk: the same body, but
// FBlockScales holds one half per block (PrepareForComputeInt4 narrowed them
// with cai_f32_to_half), read through vload_half; 18 instead of 20 bytes per
// 32 codes. A separate body, not a shared inline one, so the FP32-scale kernel
// stays as it was. Coded by Claude (AI).
__kernel void cai_dot_product_int4_splitk_hs
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int KSplits,
  __global const uchar* FPackedAs,
  __global const float* FInputBufferBs,
  __global float* FPartialBuffer,
  __global const half* FBlockScales
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);
  const int s    = get_global_id(2);

  if ( (a_id < FNumAs) && (b_id < FNumBs) && (s < KSplits) )
  {
    const int BlockCount = FSize >> 5;
    const int BlocksPerSlab = (BlockCount + KSplits - 1) / KSplits;
    const int blkStart = s * BlocksPerSlab;
    int blkEnd = blkStart + BlocksPerSlab;
    if (blkEnd > BlockCount) blkEnd = BlockCount;

    float PartialResult = 0;
    int PackedPos = a_id + (blkStart << 4) * FNumAs;
    __global const float* B = FInputBufferBs + b_id * FSize + (blkStart << 5);

    for (int blk = blkStart; blk < blkEnd; blk++)
    {
      float BlockSum = 0;
      for (int pair = 0; pair < 16; pair += 4)
      {
        const int Packed0 = FPackedAs[PackedPos];
        const int Packed1 = FPackedAs[PackedPos + FNumAs];
        const int Packed2 = FPackedAs[PackedPos + 2 * FNumAs];
        const int Packed3 = FPackedAs[PackedPos + 3 * FNumAs];
        const float8 Bv = vload8(0, B);
        BlockSum =
          mad(convert_float((Packed0 & 15) - 8), Bv.s0,
          mad(convert_float((Packed0 >> 4) - 8), Bv.s1,
          mad(convert_float((Packed1 & 15) - 8), Bv.s2,
          mad(convert_float((Packed1 >> 4) - 8), Bv.s3,
          mad(convert_float((Packed2 & 15) - 8), Bv.s4,
          mad(convert_float((Packed2 >> 4) - 8), Bv.s5,
          mad(convert_float((Packed3 & 15) - 8), Bv.s6,
          mad(convert_float((Packed3 >> 4) - 8), Bv.s7,
          BlockSum))))))));
        PackedPos += 4 * FNumAs;
        B += 8;
      }
      PartialResult = mad(BlockSum, vload_half(a_id + blk * FNumAs, FBlockScales),
        PartialResult);
    }

    FPartialBuffer[s * FNumAs * FNumBs + b_id * FNumAs + a_id] = PartialResult;
  }
} // end of kernel

// Body of the int4 split-K pass 1 with a half B; the compile-time constant
// ScalesHalf reads the block scales from SH (half). Coded by Claude (AI).
static inline void cai_dot_product_int4_splitk_h_body(const int FNumAs,
  const int FNumBs, const int FSize, const int KSplits,
  __global const uchar* FPackedAs, __global const half* Bh,
  __global float* FPartialBuffer, __global const float* FBlockScales,
  __global const half* SH, const int ScalesHalf)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);
  const int s    = get_global_id(2);

  if ( (a_id < FNumAs) && (b_id < FNumBs) && (s < KSplits) )
  {
    const int BlockCount = FSize >> 5;
    const int BlocksPerSlab = (BlockCount + KSplits - 1) / KSplits;
    const int blkStart = s * BlocksPerSlab;
    int blkEnd = blkStart + BlocksPerSlab;
    if (blkEnd > BlockCount) blkEnd = BlockCount;

    float PartialResult = 0;
    int PackedPos = a_id + (blkStart << 4) * FNumAs;
    __global const half* B = Bh + b_id * FSize + (blkStart << 5);

    for (int blk = blkStart; blk < blkEnd; blk++)
    {
      float BlockSum = 0;
      for (int pair = 0; pair < 16; pair += 4)
      {
        const int Packed0 = FPackedAs[PackedPos];
        const int Packed1 = FPackedAs[PackedPos + FNumAs];
        const int Packed2 = FPackedAs[PackedPos + 2 * FNumAs];
        const int Packed3 = FPackedAs[PackedPos + 3 * FNumAs];
        const float8 Bv = vload_half8(0, B);
        BlockSum =
          mad(convert_float((Packed0 & 15) - 8), Bv.s0,
          mad(convert_float((Packed0 >> 4) - 8), Bv.s1,
          mad(convert_float((Packed1 & 15) - 8), Bv.s2,
          mad(convert_float((Packed1 >> 4) - 8), Bv.s3,
          mad(convert_float((Packed2 & 15) - 8), Bv.s4,
          mad(convert_float((Packed2 >> 4) - 8), Bv.s5,
          mad(convert_float((Packed3 & 15) - 8), Bv.s6,
          mad(convert_float((Packed3 >> 4) - 8), Bv.s7,
          BlockSum))))))));
        PackedPos += 4 * FNumAs;
        B += 8;
      }
      const int ScalePos = a_id + blk * FNumAs;
      PartialResult = mad(BlockSum,
        ScalesHalf ? vload_half(ScalePos, SH) : FBlockScales[ScalePos],
        PartialResult);
    }

    FPartialBuffer[s * FNumAs * FNumBs + b_id * FNumAs + a_id] = PartialResult;
  }
}

// cai_dot_product_int4_splitk with a half B, read through vload_half8. Partials
// are float, for the shared reduce pass. Coded by Claude (AI).
__kernel void cai_dot_product_int4_splitk_h
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int KSplits,
  __global const uchar* FPackedAs,
  __global const half* FInputBufferBs,
  __global float* FPartialBuffer,
  __global const float* FBlockScales
)
{
  cai_dot_product_int4_splitk_h_body(FNumAs, FNumBs, FSize, KSplits, FPackedAs,
    FInputBufferBs, FPartialBuffer, FBlockScales, 0, 0);
} // end of kernel

// cai_dot_product_int4_splitk_hs with a half B. Coded by Claude (AI).
__kernel void cai_dot_product_int4_splitk_h_hs
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int KSplits,
  __global const uchar* FPackedAs,
  __global const half* FInputBufferBs,
  __global float* FPartialBuffer,
  __global const half* FBlockScales
)
{
  cai_dot_product_int4_splitk_h_body(FNumAs, FNumBs, FSize, KSplits, FPackedAs,
    FInputBufferBs, FPartialBuffer, 0, FBlockScales, 1);
} // end of kernel

// SPLIT-K PASS 2. Sums the KSplits raw partials of one (a_id, b_id), then
// applies the deferred per-row scale, the fused bias and the fused activation
// in cai_dot_product_int8's order, and writes the final result. One work-item
// per output element. With UseResidual != 0 it adds FResidual (same layout as
// the result) after the activation, which is the TNNetSum of the residual
// stream and this linear (cai_volume_sum adds the same two floats).
// Coded by Claude (AI).
__kernel void cai_dot_product_int8_splitk_reduce
(
  const int FNumAs,
  const int FNumBs,
  const int KSplits,
  const int ActFN,
  __global const float* FPartialBuffer,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales,
  const int UseResidual,
  __global const float* FResidual
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);

  if ( (a_id < FNumAs) && (b_id < FNumBs) )
  {
    const int RowStride = FNumAs * FNumBs;
    const int BasePos = b_id * FNumAs + a_id;

    float DotProductResult = 0;
    for (int s = 0; s < KSplits; s++)
    {
      DotProductResult += FPartialBuffer[s * RowStride + BasePos];
    }

    // Deferred per-row dequantization scale, then the (FP32, unscaled) bias -
    // same order as cai_dot_product_int8 and as the host fused path.
    DotProductResult *= FScales[a_id];
    if (UseBias != 0) DotProductResult += FRowBias[a_id];

    float Activated = cai_fused_act(DotProductResult, ActFN);
    if (UseResidual != 0) Activated += FResidual[BasePos];
    FResultBuffer[BasePos] = Activated;
  }
} // end of kernel

// TILED GEMM for a window of columns. cai_dot_product_int8 and the split-K
// pair give one work-item per (row, column) and every work-item streams its
// whole weight row, so a K-column prefill moves each weight byte through L2
// K times. Here one work-group owns a tile of rows x CAI_TILED_COLS columns:
// the B tile (CAI_TILED_COLS columns x CAI_TILED_KSTEP reduction elements) is
// staged in __local once per K-step and every lane reads each weight of its
// rows ONCE, multiplying it into CAI_TILED_COLS accumulators, so a weight
// crosses the memory system once per column tile instead of once per column.
// Weights keep the [a + i*FNumAs] layout and the result keeps [b*FNumAs + a].
//
// Tile constants (mirrored by csTiledGemm* in neuralopencl.pas; the host
// derives the launch geometry from them, so both copies must agree):
// - CAI_TILED_COLS 16 and CAI_TILED_KSTEP 32 (one Q4_0 block, so the int4
//   kernel loads one block scale per row per step); the tile is 2 KB.
// - FP32 kernels (cai_dot_product_tiled, cai_conv_implicit_tiled):
//   CAI_TILED_LANES 64 lanes of CAI_TILED_ROWS_PER_LANE 2 rows CAI_TILED_LANES
//   apart, so both per-k loads of a work-group are coalesced; 2x16 = 32
//   accumulators per lane, 128 rows per work-group.
// - Code kernels (int8 / int8_h / int4 / int4_h): CAI_CODES_ROWS_PER_LANE 4
//   CONSECUTIVE rows per lane, adjacent in the code layout, so one 4-byte load
//   reads 4 rows' codes at one k. A lane issues the whole K-step's code loads
//   before the tile barrier, so their latency overlaps the B stage. 4x16 = 64
//   accumulators, about 120 registers with the 32 staged code words; each
//   local float4 broadcast feeds 16 mads and each code load 64.
//   CAI_CODES_LANES 128 lanes give 512 rows per work-group (the large grid).
//   A second grid, 128x128 tiles in the _block entry points, is described
//   after cai_dot_product_int4_tiled.
//
// Ragged edges: an FP32 lane whose row passes FNumAs-1 reads row FNumAs-1
// instead (a valid address) and skips its store; a code-kernel lane reads
// rows FNumAs-4..FNumAs-1 and stores the ones it owns. Columns past FNumBs and
// reduction elements past FSize are staged as 0 and never stored; the weight
// loop stops at FSize, never reading past the codes buffer. The tail applies
// the per-row scale, the fused bias and the fused activation in
// cai_dot_product_int8's order, so each tiled kernel differs from its untiled
// twin only by float summation order.
//
// Indices are int32, as in cai_dot_product: FNumAs*FSize, FNumBs*FSize and
// FNumBs*FNumAs must each stay below 2^31. The implicit-GEMM convolution
// (cai_conv_implicit_tiled) has no FNumBs*FSize term: its B index is the
// source volume's, so the source must stay below 2^31 elements instead.
// Coded by Claude (AI).
#define CAI_TILED_LANES 64
#define CAI_TILED_ROWS_PER_LANE 2
#define CAI_TILED_COLS 16
#define CAI_TILED_KSTEP 32
#define CAI_TILED_B_ELEMS (CAI_TILED_COLS * CAI_TILED_KSTEP)

// Stages B[b0..b0+CAI_TILED_COLS) x [k0..k0+CAI_TILED_KSTEP) into Bs, column
// major (Bs[b*CAI_TILED_KSTEP + k]), zero past FNumBs and FSize, from Bf or,
// when BIsHalf, the half-storage Bh. Lanes is the work-group size; BIsHalf
// and Lanes are compile-time constants at every call site. Coalesced over k.
// The caller owns the barriers.
static inline void cai_tiled_stage_b(const int FNumBs, const int FSize,
  const int b0, const int k0, __global const float* Bf,
  __global const half* Bh, const int BIsHalf, __local float* Bs,
  const int lid, const int Lanes)
{
  for (int idx = lid; idx < CAI_TILED_B_ELEMS; idx += Lanes)
  {
    const int b = idx / CAI_TILED_KSTEP;
    const int k = idx - b * CAI_TILED_KSTEP;
    const int gb = b0 + b;
    const int gk = k0 + k;
    float v = 0.0f;
    if ((gb < FNumBs) && (gk < FSize))
      v = BIsHalf ? vload_half(gb * FSize + gk, Bh) : Bf[gb * FSize + gk];
    Bs[idx] = v;
  }
}

// Four consecutive reduction elements (w0..w3 = k..k+3) of one row against
// the staged tile, into the row's CAI_TILED_COLS accumulators. Every lane of
// the work-group reads the same tile address, so the float4 load is a
// broadcast.
static inline void cai_tiled_mad4(float* acc, __local const float* Bs,
  const float w0, const float w1, const float w2, const float w3, const int k)
{
  #pragma unroll
  for (int b = 0; b < CAI_TILED_COLS; b++)
  {
    const float4 bv = vload4(0, Bs + b * CAI_TILED_KSTEP + k);
    acc[b] = mad(w3, bv.s3, mad(w2, bv.s2, mad(w1, bv.s1,
      mad(w0, bv.s0, acc[b]))));
  }
}

// Result column of GEMM column b: b itself, or under UpsampleFold (see
// cai_conv_gather) the 2x output pixel of low-res pixel b in phase Phase.
static inline int cai_conv_result_column(const int UpsampleFold,
  const int OutSizeX, const int b, const int Phase)
{
  if (UpsampleFold == 0) return b;
  const int LowResSizeX = max(OutSizeX, 1);
  const int oy = b / LowResSizeX;
  const int ox = b - oy * LowResSizeX;
  return (2 * oy + (Phase >> 1)) * 2 * LowResSizeX + 2 * ox + (Phase & 1);
}

// Per-row scale, fused bias, fused activation and store of one row's
// CAI_TILED_COLS results; a row past FNumAs-1 or a column past FNumBs-1 is
// skipped. Columns map through cai_conv_result_column.
static inline void cai_tiled_store_row(const int FNumAs, const int FNumBs,
  const int ActFN, const int UseBias, __global float* R,
  __global const float* Bias, const float RowScale,
  const int row, const int b0, const float* acc, const int UpsampleFold,
  const int OutSizeX, const int Phase)
{
  if (row >= FNumAs) return;
  #pragma unroll
  for (int b = 0; b < CAI_TILED_COLS; b++)
  {
    const int gb = b0 + b;
    if (gb < FNumBs)
    {
      const int pos = cai_conv_result_column(UpsampleFold, OutSizeX, gb,
        Phase) * FNumAs + row;
      float v = acc[b] * RowScale;
      if (UseBias != 0) v += Bias[row];
      R[pos] = cai_fused_act(v, ActFN);
    }
  }
}

// IMPLICIT-GEMM CONVOLUTION. Column b of the B operand is output position b
// and reduction element k is tap (ky, kx, d) with k = ky*RowSpan + kx*InDepth
// + d - the im2col layout of cai_im2col - so the tile stage reads the
// unpadded source directly and the column matrix never exists. Taps in the
// zero padding stage 0, exactly as cai_im2col writes them.
// A 3-D conv over frames packed along depth (TNNetConvolution3D) folds the
// output frame into the column, b = pixel * OutFrames + frame: the tap window
// is the InDepth floats at frame * FrameStep of a PixelStride-float pixel.
// A 2-D conv has OutFrames 1, FrameStep 0 and PixelStride = InDepth.
// UpsampleFold 1 is a 3x3 pad-1 conv over a nearest-2x upsample of the source:
// axis 2 is the output phase py*2+px, whose 2x2 A slab (FNumAs*FSize floats
// each, cai_conv_upsample_fold_weights) reads source rows y-1+py.. and
// columns x-1+px..; column b = low-res pixel stores to pixel (2y+py, 2x+px).
typedef struct
{
  int OutSizeX;  // FOutput.SizeX
  int RowSpan;   // InDepth * FeatureSizeX: one kernel row of a column
  int InSizeX, InSizeY, InDepth;
  int Stride;
  int PaddingX;  // zero columns left and right of the source
  int PaddingY;  // zero rows above and below the source
  int DilationX; // spacing of the kernel taps along X
  int DilationY; // spacing of the kernel taps along Y
  int PixelStride; // source floats per pixel
  int OutFrames;   // output frames per output pixel
  int FrameStep;   // source depth offset between consecutive output frames
  int UpsampleFold; // 0 or 1, see above
} cai_conv_gather;

// cai_tiled_stage_b gives a lane the fixed reduction slot lid % KSTEP and the
// columns lid / KSTEP + j * CAI_TILED_B_COL_STEP; the gather keeps that map.
#if (CAI_TILED_LANES % CAI_TILED_KSTEP) != 0
#error "the implicit-GEMM gather needs CAI_TILED_LANES to be a multiple of CAI_TILED_KSTEP"
#endif
#if (CAI_TILED_B_ELEMS % CAI_TILED_LANES) != 0
#error "the implicit-GEMM gather needs CAI_TILED_B_ELEMS to be a multiple of CAI_TILED_LANES"
#endif
#define CAI_TILED_B_COLS_PER_LANE (CAI_TILED_B_ELEMS / CAI_TILED_LANES)
#define CAI_TILED_B_COL_STEP (CAI_TILED_LANES / CAI_TILED_KSTEP)

// Top-left source tap and frame offset of each column this lane stages, once
// per work-group; a column past FNumBs gets a first row no tap can reach.
static inline void cai_conv_gather_columns(const cai_conv_gather G,
  const int FNumBs, const int b0, const int lid, int* FirstY, int* FirstX,
  int* FirstD)
{
  #pragma unroll
  for (int j = 0; j < CAI_TILED_B_COLS_PER_LANE; j++)
  {
    const int gb = b0 + lid / CAI_TILED_KSTEP + j * CAI_TILED_B_COL_STEP;
    const int pixel = gb / G.OutFrames;
    const int frame = gb - pixel * G.OutFrames;
    const int oy = pixel / G.OutSizeX;
    const int ox = pixel - oy * G.OutSizeX;
    FirstY[j] = (gb < FNumBs) ? oy * G.Stride - G.PaddingY : G.InSizeY;
    FirstX[j] = ox * G.Stride - G.PaddingX;
    FirstD[j] = frame * G.FrameStep;
  }
}

// cai_tiled_stage_b with the B element gathered from the source: the same Bs
// layout and the same zeros, so the tile math after it is unchanged.
static inline void cai_tiled_stage_b_conv(const cai_conv_gather G,
  const int FSize, const int k0, __global const float* Src,
  __local float* Bs, const int lid, const int* FirstY, const int* FirstX,
  const int* FirstD)
{
  const int kLane = lid % CAI_TILED_KSTEP;
  const int bLane = lid / CAI_TILED_KSTEP;
  const int gk = k0 + kLane;
  // Past FSize the row offset puts every column below the source.
  const int ky = (gk < FSize) ? gk / G.RowSpan : G.InSizeY + G.PaddingY;
  const int rem = gk - ky * G.RowSpan;
  const int kx = rem / G.InDepth;
  const int d = rem - kx * G.InDepth;
  const int TapX = kx * G.DilationX;
  const int TapY = ky * G.DilationY;
  #pragma unroll
  for (int j = 0; j < CAI_TILED_B_COLS_PER_LANE; j++)
  {
    const int y = FirstY[j] + TapY;
    const int x = FirstX[j] + TapX;
    float v = 0.0f;
    if ((y >= 0) && (y < G.InSizeY) && (x >= 0) && (x < G.InSizeX))
      v = Src[(y * G.InSizeX + x) * G.PixelStride + FirstD[j] + d];
    Bs[(bLane + j * CAI_TILED_B_COL_STEP) * CAI_TILED_KSTEP + kLane] = v;
  }
}

// Tiled body of the FP32-weight and implicit-GEMM entry points; the
// call-site constant BIsConv picks the B stage from Bf (from Bh when the
// constant BIsHalf) or the gather from Bf through G. Coded by Claude (AI).
static inline void cai_dot_product_tiled_body(const int FNumAs,
  const int FNumBs, const int FSize, const int ActFN,
  __global const float* Af, __global const float* Bf,
  __global const half* Bh, const int BIsHalf,
  const int BIsConv, const cai_conv_gather G,
  __global float* FResultBuffer, const int UseBias,
  __global const float* FRowBias, __local float* Bs)
{
  // 0 on a 2-D launch; the output phase under G.UpsampleFold.
  const int Phase = get_group_id(2);
  cai_conv_gather PG = G;
  PG.PaddingY -= Phase >> 1;
  PG.PaddingX -= Phase & 1;
  Af += Phase * FNumAs * FSize;
  const int lid = get_local_id(0);
  const int a0 = get_group_id(0) * (CAI_TILED_LANES * CAI_TILED_ROWS_PER_LANE);
  const int b0 = get_group_id(1) * CAI_TILED_COLS;
  const int MaxRow = FNumAs - 1;
  const int row0 = min(a0 + lid, MaxRow);
  const int row1 = min(a0 + lid + CAI_TILED_LANES, MaxRow);

  float acc0[CAI_TILED_COLS];
  float acc1[CAI_TILED_COLS];
  #pragma unroll
  for (int b = 0; b < CAI_TILED_COLS; b++) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

  int FirstY[CAI_TILED_B_COLS_PER_LANE];
  int FirstX[CAI_TILED_B_COLS_PER_LANE];
  int FirstD[CAI_TILED_B_COLS_PER_LANE];
  if (BIsConv)
    cai_conv_gather_columns(PG, FNumBs, b0, lid, FirstY, FirstX, FirstD);

  const int RowStep4 = 4 * FNumAs;
  for (int k0 = 0; k0 < FSize; k0 += CAI_TILED_KSTEP)
  {
    // The previous step's reads must finish before the tile is overwritten.
    barrier(CLK_LOCAL_MEM_FENCE);
    if (BIsConv)
      cai_tiled_stage_b_conv(PG, FSize, k0, Bf, Bs, lid, FirstY, FirstX,
        FirstD);
    else
      cai_tiled_stage_b(FNumBs, FSize, b0, k0, Bf, Bh, BIsHalf, Bs, lid,
        CAI_TILED_LANES);
    barrier(CLK_LOCAL_MEM_FENCE);

    const int kEnd = min(CAI_TILED_KSTEP, FSize - k0);
    int APos0 = row0 + k0 * FNumAs;
    int APos1 = row1 + k0 * FNumAs;
    int k = 0;
    for (; k + 3 < kEnd; k += 4)
    {
      const float w00 = Af[APos0];
      const float w01 = Af[APos0 + FNumAs];
      const float w02 = Af[APos0 + 2 * FNumAs];
      const float w03 = Af[APos0 + 3 * FNumAs];
      const float w10 = Af[APos1];
      const float w11 = Af[APos1 + FNumAs];
      const float w12 = Af[APos1 + 2 * FNumAs];
      const float w13 = Af[APos1 + 3 * FNumAs];
      APos0 += RowStep4;
      APos1 += RowStep4;
      cai_tiled_mad4(acc0, Bs, w00, w01, w02, w03, k);
      cai_tiled_mad4(acc1, Bs, w10, w11, w12, w13, k);
    }
    // Ragged FSize: the last step's remainder (fewer than 4 elements).
    for (; k < kEnd; k++)
    {
      const float w0 = Af[APos0];
      const float w1 = Af[APos1];
      APos0 += FNumAs;
      APos1 += FNumAs;
      #pragma unroll
      for (int b = 0; b < CAI_TILED_COLS; b++)
      {
        const float bv = Bs[b * CAI_TILED_KSTEP + k];
        acc0[b] = mad(w0, bv, acc0[b]);
        acc1[b] = mad(w1, bv, acc1[b]);
      }
    }
  }

  cai_tiled_store_row(FNumAs, FNumBs, ActFN, UseBias, FResultBuffer,
    FRowBias, 1.0f, a0 + lid, b0, acc0, G.UpsampleFold, G.OutSizeX, Phase);
  cai_tiled_store_row(FNumAs, FNumBs, ActFN, UseBias, FResultBuffer,
    FRowBias, 1.0f, a0 + lid + CAI_TILED_LANES, b0, acc1, G.UpsampleFold,
    G.OutSizeX, Phase);
}

// Tiled twin of cai_dot_product: FP32 weights in its [a + k*FNumAs] layout,
// no row scales. Launch: global (ceil(FNumAs / (CAI_TILED_LANES *
// CAI_TILED_ROWS_PER_LANE)) * CAI_TILED_LANES, ceil(FNumBs / CAI_TILED_COLS)),
// local (CAI_TILED_LANES, 1). Coded by Claude (AI).
__kernel void cai_dot_product_tiled
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const float* FInputBufferAs,
  __global const float* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  const cai_conv_gather NoGather = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0};
  cai_dot_product_tiled_body(FNumAs, FNumBs, FSize, ActFN, FInputBufferAs,
    FInputBufferBs, 0, 0, 0, NoGather, FResultBuffer, UseBias, FRowBias, Bs);
}

// cai_dot_product_tiled with a half B, read through vload_half while it is staged.
__kernel void cai_dot_product_tiled_h
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const float* FInputBufferAs,
  __global const half* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  const cai_conv_gather NoGather = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0};
  cai_dot_product_tiled_body(FNumAs, FNumBs, FSize, ActFN, FInputBufferAs,
    0, FInputBufferBs, 1, 0, NoGather, FResultBuffer, UseBias, FRowBias, Bs);
}

#define CAI_CODES_LANES 128
#define CAI_CODES_ROWS_PER_LANE 4

// Reduction elements k..k+3 of a lane's 4 rows (w0..w3: the 4 rows at k..k+3)
// against the staged tile, into acc[b] (the 4 rows of column b). Every lane
// reads the same tile address, so the float4 load is a broadcast.
static inline void cai_codes_mad4(float4* acc, __local const float* Bs,
  const float4 w0, const float4 w1, const float4 w2, const float4 w3,
  const int k)
{
  #pragma unroll
  for (int b = 0; b < CAI_TILED_COLS; b++)
  {
    const float4 bv = vload4(0, Bs + b * CAI_TILED_KSTEP + k);
    acc[b] = mad(w3, (float4)(bv.s3), mad(w2, (float4)(bv.s2),
      mad(w1, (float4)(bv.s1), mad(w0, (float4)(bv.s0), acc[b]))));
  }
}

// Scale, bias, activation and store of column gb's rows Base..Base+3 (acc);
// skips rows below FirstRow (the previous lane's). The caller checks gb.
static inline void cai_codes_store_col4(const int FNumAs, const int ActFN,
  const int UseBias, __global float* R, const float4 RowScale,
  const float4 RowBias, const int Base, const int FirstRow, const int gb,
  const float4 acc)
{
  float4 v = acc * RowScale;
  if (UseBias != 0) v += RowBias;
  v.s0 = cai_fused_act(v.s0, ActFN);
  v.s1 = cai_fused_act(v.s1, ActFN);
  v.s2 = cai_fused_act(v.s2, ActFN);
  v.s3 = cai_fused_act(v.s3, ActFN);
  __global float* Dst = R + gb * FNumAs + Base;
  if (Base == FirstRow) vstore4(v, 0, Dst);
  else
  {
    // The last lane of a ragged FNumAs: Base < FirstRow <= Base + 3.
    if (Base + 1 >= FirstRow) Dst[1] = v.s1;
    if (Base + 2 >= FirstRow) Dst[2] = v.s2;
    Dst[3] = v.s3;
  }
}

// cai_codes_store_col4 over CAI_TILED_COLS columns from b0, skipping rows/columns
// past the edges; RawPartials (compile-time) stores raw sums, no scale/bias/act.
static inline void cai_codes_store_rows(const int FNumAs, const int FNumBs,
  const int ActFN, const int UseBias, __global float* R,
  __global const float* Bias, __global const float* FScales, const int Base,
  const int FirstRow, const int b0, const float4* acc, const int RawPartials)
{
  if (FirstRow >= FNumAs) return;
  const float4 RowScale = RawPartials ? (float4)(1.0f) : vload4(0, FScales + Base);
  const float4 RowBias = (UseBias != 0) ? vload4(0, Bias + Base) : (float4)(0.0f);
  #pragma unroll
  for (int b = 0; b < CAI_TILED_COLS; b++)
    if (b0 + b < FNumBs)
      cai_codes_store_col4(FNumAs, ActFN, UseBias, R, RowScale, RowBias, Base,
        FirstRow, b0 + b, acc[b]);
}

// The int8 codes of 4 consecutive rows at one k. RowsAligned (FNumAs a
// multiple of 4) is a compile-time constant and allows one 4-byte load.
static inline char4 cai_codes_load4(__global const char* P,
  const int RowsAligned)
{
  return RowsAligned ? *((__global const char4*)P) : vload4(0, P);
}

// int8 body: lanes of rows FirstRow..+3 (from min(FirstRow, FNumAs-4)), K-steps
// [StepFirst, StepEnd) of ceil(FSize/32); the ragged tail goes to the last range.
static inline void cai_codes_int8_body(const int FNumAs, const int FNumBs,
  const int FSize, const int ActFN, __global const char* A8,
  __global const float* Bf, __global const half* Bh, const int BIsHalf,
  const int RowsAligned, const int StepFirst, const int StepEnd,
  const int RawPartials, __global float* R, const int UseBias,
  __global const float* Bias, __global const float* FScales,
  __local float* Bs)
{
  const int lid = get_local_id(0);
  const int FirstRow =
    get_group_id(0) * (CAI_CODES_LANES * CAI_CODES_ROWS_PER_LANE) +
    lid * CAI_CODES_ROWS_PER_LANE;
  const int Base = min(FirstRow, FNumAs - CAI_CODES_ROWS_PER_LANE);
  const int b0 = get_group_id(1) * CAI_TILED_COLS;
  float4 acc[CAI_TILED_COLS];
  #pragma unroll
  for (int b = 0; b < CAI_TILED_COLS; b++) acc[b] = (float4)(0.0f);

  __global const char* P = A8 + Base + StepFirst * CAI_TILED_KSTEP * FNumAs;
  const int TailLen = FSize & (CAI_TILED_KSTEP - 1);
  const int FullSteps = FSize / CAI_TILED_KSTEP;
  const int MaxStepPos = min(StepEnd, FullSteps) - 1;
  for (int step = StepFirst; step <= MaxStepPos; step++)
  {
    // Issued before the barrier, so the loads fly while the tile is staged.
    char4 Codes[CAI_TILED_KSTEP];
    #pragma unroll
    for (int k = 0; k < CAI_TILED_KSTEP; k++)
    {
      Codes[k] = cai_codes_load4(P, RowsAligned);
      P += FNumAs;
    }
    // The previous step's reads must finish before the tile is overwritten.
    barrier(CLK_LOCAL_MEM_FENCE);
    cai_tiled_stage_b(FNumBs, FSize, b0, step * CAI_TILED_KSTEP, Bf, Bh,
      BIsHalf, Bs, lid, CAI_CODES_LANES);
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (int k = 0; k < CAI_TILED_KSTEP; k += 4)
      cai_codes_mad4(acc, Bs, convert_float4(Codes[k]),
        convert_float4(Codes[k + 1]), convert_float4(Codes[k + 2]),
        convert_float4(Codes[k + 3]), k);
  }
  // Ragged FSize: the staged tile is zero past FSize, the code loop stops there.
  if ((TailLen > 0) && (StepEnd > FullSteps))
  {
    barrier(CLK_LOCAL_MEM_FENCE);
    cai_tiled_stage_b(FNumBs, FSize, b0, FSize - TailLen, Bf, Bh, BIsHalf, Bs,
      lid, CAI_CODES_LANES);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 0; k < TailLen; k++)
    {
      const float4 w = convert_float4(cai_codes_load4(P, RowsAligned));
      P += FNumAs;
      #pragma unroll
      for (int b = 0; b < CAI_TILED_COLS; b++)
        acc[b] = mad(w, (float4)(Bs[b * CAI_TILED_KSTEP + k]), acc[b]);
    }
  }
  cai_codes_store_rows(FNumAs, FNumBs, ActFN, UseBias, R, Bias, FScales, Base,
    FirstRow, b0, acc, RawPartials);
}

// Shared by the int8 entry points: one uniform branch picks the 4-byte load
// instance. BIsHalf and RawPartials are compile-time constants at each caller.
static inline void cai_codes_int8_launch(const int FNumAs, const int FNumBs,
  const int FSize, const int ActFN, __global const char* A8,
  __global const float* Bf, __global const half* Bh, const int BIsHalf,
  const int StepFirst, const int StepEnd, const int RawPartials,
  __global float* R, const int UseBias, __global const float* Bias,
  __global const float* FScales, __local float* Bs)
{
  if ((FNumAs & (CAI_CODES_ROWS_PER_LANE - 1)) == 0)
    cai_codes_int8_body(FNumAs, FNumBs, FSize, ActFN, A8, Bf, Bh, BIsHalf, 1,
      StepFirst, StepEnd, RawPartials, R, UseBias, Bias, FScales, Bs);
  else
    cai_codes_int8_body(FNumAs, FNumBs, FSize, ActFN, A8, Bf, Bh, BIsHalf, 0,
      StepFirst, StepEnd, RawPartials, R, UseBias, Bias, FScales, Bs);
}

// The K-steps [*StepFirst, *StepEnd) of split get_group_id(2) of a split-K
// launch: StepsPerSplit steps each, the last split cut at ceil(FSize/32).
static inline void cai_codes_split_steps(const int FSize,
  const int StepsPerSplit, int* StepFirst, int* StepEnd)
{
  const int TotalSteps = (FSize + CAI_TILED_KSTEP - 1) / CAI_TILED_KSTEP;
  *StepFirst = get_group_id(2) * StepsPerSplit;
  *StepEnd = min(*StepFirst + StepsPerSplit, TotalSteps);
}

// Tiled twin of cai_dot_product_int8 for FNumBs >= CAI_TILED_COLS and
// FNumAs >= 4. Launch: global (ceil(FNumAs / (4 * CAI_CODES_LANES)) *
// CAI_CODES_LANES, ceil(FNumBs / CAI_TILED_COLS)), local (CAI_CODES_LANES, 1).
// Same operands, scale order and fused tail as cai_dot_product_int8; the
// result differs from it only by float summation order. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int8_tiled
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const char* FInputBufferAs,
  __global const float* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  cai_codes_int8_launch(FNumAs, FNumBs, FSize, ActFN, FInputBufferAs,
    FInputBufferBs, 0, 0, 0, (FSize + CAI_TILED_KSTEP - 1) / CAI_TILED_KSTEP,
    0, FResultBuffer, UseBias, FRowBias, FScales, Bs);
}

// SPLIT-K twin of cai_dot_product_int8_tiled: group axis 2 is split s; raw sums of its K-steps
// to FPartialBuffer + s*FNumAs*FNumBs, for cai_dot_product_int8_splitk_reduce. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int8_tiled_splitk
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int StepsPerSplit,
  __global const char* FInputBufferAs,
  __global const float* FInputBufferBs,
  __global float* FPartialBuffer
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  int StepFirst, StepEnd;
  cai_codes_split_steps(FSize, StepsPerSplit, &StepFirst, &StepEnd);
  cai_codes_int8_launch(FNumAs, FNumBs, FSize, 0, FInputBufferAs,
    FInputBufferBs, 0, 0, StepFirst, StepEnd, 1,
    FPartialBuffer + get_group_id(2) * FNumAs * FNumBs, 0, 0, 0, Bs);
}

// HALF-ACTIVATION twin of cai_dot_product_int8_tiled: B is read through
// vload_half while it is staged, everything after the stage is the same
// float code. Same accuracy note as cai_dot_product_int8_h. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int8_tiled_h
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const char* FInputBufferAs,
  __global const half* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  cai_codes_int8_launch(FNumAs, FNumBs, FSize, ActFN, FInputBufferAs, 0,
    FInputBufferBs, 1, 0, (FSize + CAI_TILED_KSTEP - 1) / CAI_TILED_KSTEP, 0,
    FResultBuffer, UseBias, FRowBias, FScales, Bs);
}

// HALF-ACTIVATION twin of cai_dot_product_int8_tiled_splitk; the partials
// stay FP32. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int8_tiled_h_splitk
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int StepsPerSplit,
  __global const char* FInputBufferAs,
  __global const half* FInputBufferBs,
  __global float* FPartialBuffer
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  int StepFirst, StepEnd;
  cai_codes_split_steps(FSize, StepsPerSplit, &StepFirst, &StepEnd);
  cai_codes_int8_launch(FNumAs, FNumBs, FSize, 0, FInputBufferAs, 0,
    FInputBufferBs, 1, StepFirst, StepEnd, 1,
    FPartialBuffer + get_group_id(2) * FNumAs * FNumBs, 0, 0, 0, Bs);
}

// cai_dot_product_tiled with B gathered from the unpadded source FSrc: the
// same Bs tiles as cai_im2col + cai_dot_product_tiled. Coded by Claude (AI).
__kernel void cai_conv_implicit_tiled
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const float* FInputBufferAs,
  __global const float* FSrc,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  const int OutSizeX,
  const int RowSpan,
  const int InSizeX,
  const int InSizeY,
  const int InDepth,
  const int Stride,
  const int PaddingX,
  const int PaddingY,
  const int DilationX,
  const int DilationY,
  const int PixelStride,
  const int OutFrames,
  const int FrameStep,
  const int UpsampleFold
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  const cai_conv_gather G = {OutSizeX, RowSpan, InSizeX, InSizeY, InDepth,
    Stride, PaddingX, PaddingY, DilationX, DilationY, PixelStride, OutFrames,
    FrameStep, UpsampleFold};
  cai_dot_product_tiled_body(FNumAs, FNumBs, FSize, ActFN, FInputBufferAs,
    FSrc, 0, 0, 1, G, FResultBuffer, UseBias, FRowBias, Bs);
}

// Untiled twin of cai_conv_implicit_tiled (same arguments), one work-item per
// (row, position, phase) as cai_dot_product; sums in k order. Coded by Claude (AI).
__kernel void cai_conv_implicit
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const float* FInputBufferAs,
  __global const float* FSrc,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  const int OutSizeX,
  const int RowSpan,
  const int InSizeX,
  const int InSizeY,
  const int InDepth,
  const int Stride,
  const int PaddingX,
  const int PaddingY,
  const int DilationX,
  const int DilationY,
  const int PixelStride,
  const int OutFrames,
  const int FrameStep,
  const int UpsampleFold
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);
  const int Phase = get_global_id(2);
  if ((a_id >= FNumAs) || (b_id >= FNumBs)) return;
  const int FeatureSizeX = RowSpan / InDepth;
  const int FeatureSizeY = FSize / RowSpan;
  const int pixel = b_id / OutFrames;
  const int FrameOffset = (b_id - pixel * OutFrames) * FrameStep;
  const int oy = pixel / OutSizeX;
  const int ox = pixel - oy * OutSizeX;
  const int FirstY = oy * Stride - PaddingY + (Phase >> 1);
  const int FirstX = ox * Stride - PaddingX + (Phase & 1);
  const int TapStep = InDepth * FNumAs;
  // A element (a_id, k) of the phase slab sits at a_id + k * FNumAs.
  int APos = a_id + Phase * FNumAs * FSize;
  float acc = 0.0f;
  for (int ky = 0; ky < FeatureSizeY; ky++)
  {
    const int y = FirstY + ky * DilationY;
    const int RowInside = (y >= 0) && (y < InSizeY);
    for (int kx = 0; kx < FeatureSizeX; kx++)
    {
      const int x = FirstX + kx * DilationX;
      if (RowInside && (x >= 0) && (x < InSizeX))
      {
        const int SrcPos = (y * InSizeX + x) * PixelStride + FrameOffset;
        int TapAPos = APos;
        for (int d = 0; d < InDepth; d++)
        {
          acc = mad(FInputBufferAs[TapAPos], FSrc[SrcPos + d], acc);
          TapAPos += FNumAs;
        }
      }
      APos += TapStep;
    }
  }
  const int ResultPos = cai_conv_result_column(UpsampleFold, OutSizeX, b_id,
    Phase) * FNumAs + a_id;
  if (UseBias != 0) acc += FRowBias[a_id];
  FResultBuffer[ResultPos] = cai_fused_act(acc, ActFN);
}

// TRANSPOSED CONVOLUTION (TNNetDeconvolution) as a gather, no atomics: output
// (ox, oy, row a) sums every tap (kx, ky) whose source pixel ((ox + PaddingX -
// kx) / Stride, (oy + PaddingY - ky) / Stride) is whole and inside the source,
// dotting A's tap column with row a's group slice of that pixel. A element
// (a, k) sits at a + k * FNumAs, k = (ky * FeatureSizeX + kx) * GroupInDepth
// + d (the neuron weight layout); row a belongs to group a / (FNumAs / Groups).
// One work-item per (row, output position), launch (FNumAs, FNumBs).
// Coded by Claude (AI).
__kernel void cai_conv_transpose
(
  const int FNumAs,
  const int FNumBs,
  const int ActFN,
  __global const float* FInputBufferAs,
  __global const float* FSrc,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  const int OutSizeX,
  const int InSizeX,
  const int InSizeY,
  const int InDepth,
  const int FeatureSizeX,
  const int FeatureSizeY,
  const int Stride,
  const int PaddingX,
  const int PaddingY,
  const int Groups
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);
  if ((a_id >= FNumAs) || (b_id >= FNumBs)) return;
  const int GroupInDepth = InDepth / Groups;
  const int SrcOffset = (a_id / (FNumAs / Groups)) * GroupInDepth;
  const int oy = b_id / OutSizeX;
  const int ox = b_id - oy * OutSizeX;
  const int ShiftedY = oy + PaddingY;
  const int ShiftedX = ox + PaddingX;
  const int TapStep = GroupInDepth * FNumAs;
  float acc = 0.0f;
  // Only taps congruent to the shifted position modulo Stride land on a whole
  // source pixel; the source index falls as the tap index rises.
  for (int ky = ShiftedY % Stride; ky < FeatureSizeY; ky += Stride)
  {
    const int iy = (ShiftedY - ky) / Stride;
    if (iy < 0) break;
    if (iy >= InSizeY) continue;
    for (int kx = ShiftedX % Stride; kx < FeatureSizeX; kx += Stride)
    {
      const int ix = (ShiftedX - kx) / Stride;
      if (ix < 0) break;
      if (ix < InSizeX)
      {
        const int SrcPos = (iy * InSizeX + ix) * InDepth + SrcOffset;
        int APos = a_id + (ky * FeatureSizeX + kx) * TapStep;
        for (int d = 0; d < GroupInDepth; d++)
        {
          acc = mad(FInputBufferAs[APos], FSrc[SrcPos + d], acc);
          APos += FNumAs;
        }
      }
    }
  }
  if (UseBias != 0) acc += FRowBias[a_id];
  FResultBuffer[b_id * FNumAs + a_id] = cai_fused_act(acc, ActFN);
}

// Phase weights of a 3x3 conv over a nearest-2x upsample (UpsampleFold): tap
// (r, c) of phase (py, px) sums the 3x3 taps ky in [r*(1+py), py+r*(2-py)]
// (same for kx), i.e. the taps that land on one source pixel. Src is the
// [a + k*NumAs] 3x3 layout, Dst four such 2x2 slabs. Launch (NumAs, InDepth, 16).
__kernel void cai_conv_upsample_fold_weights
(
  const int NumAs,
  const int InDepth,
  __global const float* Src,
  __global float* Dst
)
{
  const int a = get_global_id(0);
  const int d = get_global_id(1);
  const int PhaseTap = get_global_id(2);
  if ((a >= NumAs) || (d >= InDepth)) return;
  const int Phase = PhaseTap >> 2;
  const int py = Phase >> 1;
  const int px = Phase & 1;
  const int r = (PhaseTap >> 1) & 1;
  const int c = PhaseTap & 1;
  const int FirstKy = r * (1 + py);
  const int LastKy = py + r * (2 - py);
  const int FirstKx = c * (1 + px);
  const int LastKx = px + c * (2 - px);
  float Sum = 0.0f;
  for (int ky = FirstKy; ky <= LastKy; ky++)
    for (int kx = FirstKx; kx <= LastKx; kx++)
      Sum += Src[a + ((ky * 3 + kx) * InDepth + d) * NumAs];
  Dst[a + (Phase * 4 * InDepth + (r * 2 + c) * InDepth + d) * NumAs] = Sum;
}

// MODULATED CONVOLUTION (StyleGAN2): the slab cai_conv_implicit reads is
// w''(a, k) = w(a, k) * Style[k mod InDepth] * RowScales[a], derived per
// forward from the resident base kernel w in the [a + k*NumAs] layout.

// SquareSums(a, d) = sum over the taps of w(a, tap*InDepth + d)^2, stored at
// d*NumAs + a; it depends on w only. Launch (NumAs, InDepth).
__kernel void cai_conv_weight_square_sums
(
  const int NumAs,
  const int InDepth,
  const int FSize,
  __global const float* A,
  __global float* SquareSums
)
{
  const int a = get_global_id(0);
  const int d = get_global_id(1);
  if ((a >= NumAs) || (d >= InDepth)) return;
  const int TapStep = InDepth * NumAs;
  const int MaxPos = FSize * NumAs;
  float Sum = 0.0f;
  for (int Pos = a + d * NumAs; Pos < MaxPos; Pos += TapStep)
    Sum = mad(A[Pos], A[Pos], Sum);
  SquareSums[d * NumAs + a] = Sum;
}

// RowScales[a] = Gain / sqrt(sum_d SquareSums(a, d) * Style[d]^2 + Eps), the
// demodulation factor, or Gain when Demodulate is 0. Launch (NumAs).
__kernel void cai_conv_modulation_row_scales
(
  const int NumAs,
  const int InDepth,
  const int Demodulate,
  const float Eps,
  const float Gain,
  __global const float* SquareSums,
  __global const float* Style,
  __global float* RowScales
)
{
  const int a = get_global_id(0);
  if (a >= NumAs) return;
  float Sum = 0.0f;
  for (int d = 0; d < InDepth; d++)
  {
    const float s = Style[d];
    Sum = mad(SquareSums[d * NumAs + a], s * s, Sum);
  }
  // Sum + Eps > 0, so the division never traps even when Demodulate is 0.
  RowScales[a] = (Demodulate != 0) ? Gain / sqrt(Sum + Eps) : Gain;
}

// Dst(a, k) = A(a, k) * Style[k mod InDepth] * RowScales[a], both in the
// [a + k*NumAs] layout. Launch (NumAs, FSize).
__kernel void cai_conv_modulate_weights
(
  const int NumAs,
  const int FSize,
  const int InDepth,
  __global const float* A,
  __global const float* Style,
  __global const float* RowScales,
  __global float* Dst
)
{
  const int a = get_global_id(0);
  const int k = get_global_id(1);
  if ((a >= NumAs) || (k >= FSize)) return;
  const int Pos = a + k * NumAs;
  Dst[Pos] = (A[Pos] * Style[k % InDepth]) * RowScales[a];
}

// int4 body: the int8 lane map, one Q4_0 block per K-step (blocks [StepFirst,
// StepEnd)), weight = (code - 8) * scale; RawPartials as cai_codes_int8_body.
// The compile-time constants BIsHalf and ScalesHalf read B from Bh and the
// block scales from SH (both half) instead of Bf and FBlockScales (float).
static inline void cai_codes_int4_body(const int FNumAs, const int FNumBs,
  const int FSize, const int ActFN, __global const uchar* FPackedAs,
  __global const float* Bf, __global const half* Bh, const int BIsHalf,
  const int RowsAligned, const int StepFirst,
  const int StepEnd, const int RawPartials, __global float* R,
  const int UseBias, __global const float* Bias,
  __global const float* FScales, __global const float* FBlockScales,
  __global const half* SH, const int ScalesHalf, __local float* Bs)
{
  const int lid = get_local_id(0);
  const int FirstRow =
    get_group_id(0) * (CAI_CODES_LANES * CAI_CODES_ROWS_PER_LANE) +
    lid * CAI_CODES_ROWS_PER_LANE;
  const int Base = min(FirstRow, FNumAs - CAI_CODES_ROWS_PER_LANE);
  const int b0 = get_group_id(1) * CAI_TILED_COLS;
  float4 acc[CAI_TILED_COLS];
  #pragma unroll
  for (int b = 0; b < CAI_TILED_COLS; b++) acc[b] = (float4)(0.0f);

  // Pair p = k/2 holds codes k (low nibble) and k+1; one row's pairs are
  // FNumAs bytes apart and its block scales FNumAs floats apart.
  __global const uchar* P =
    FPackedAs + Base + StepFirst * (CAI_TILED_KSTEP / 2) * FNumAs;
  __global const float* S = FBlockScales + Base + StepFirst * FNumAs;
  __global const half* S16 = SH + Base + StepFirst * FNumAs;
  const int MaxBlockPos = StepEnd - 1;
  for (int blk = StepFirst; blk <= MaxBlockPos; blk++)
  {
    uchar4 Pairs[CAI_TILED_KSTEP / 2];
    #pragma unroll
    for (int p = 0; p < CAI_TILED_KSTEP / 2; p++)
    {
      Pairs[p] = RowsAligned ? *((__global const uchar4*)P) : vload4(0, P);
      P += FNumAs;
    }
    float4 s;
    if (ScalesHalf)
    {
      s = vload_half4(0, S16);
      S16 += FNumAs;
    }
    else
    {
      s = RowsAligned ? *((__global const float4*)S) : vload4(0, S);
      S += FNumAs;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    cai_tiled_stage_b(FNumBs, FSize, b0, blk * CAI_TILED_KSTEP, Bf, Bh,
      BIsHalf, Bs, lid, CAI_CODES_LANES);
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for (int p = 0; p < CAI_TILED_KSTEP / 2; p += 2)
    {
      const int4 c0 = convert_int4(Pairs[p]);
      const int4 c1 = convert_int4(Pairs[p + 1]);
      cai_codes_mad4(acc, Bs, convert_float4((c0 & 15) - 8) * s,
        convert_float4((c0 >> 4) - 8) * s, convert_float4((c1 & 15) - 8) * s,
        convert_float4((c1 >> 4) - 8) * s, 2 * p);
    }
  }
  cai_codes_store_rows(FNumAs, FNumBs, ActFN, UseBias, R, Bias, FScales, Base,
    FirstRow, b0, acc, RawPartials);
}

// Used by the int4 entry points; picks the aligned instance as
// cai_codes_int8_launch.
static inline void cai_codes_int4_launch(const int FNumAs, const int FNumBs,
  const int FSize, const int ActFN, __global const uchar* FPackedAs,
  __global const float* Bf, __global const half* Bh, const int BIsHalf,
  const int StepFirst, const int StepEnd, const int RawPartials,
  __global float* R, const int UseBias,
  __global const float* Bias, __global const float* FScales,
  __global const float* FBlockScales, __global const half* SH,
  const int ScalesHalf, __local float* Bs)
{
  if ((FNumAs & (CAI_CODES_ROWS_PER_LANE - 1)) == 0)
    cai_codes_int4_body(FNumAs, FNumBs, FSize, ActFN, FPackedAs, Bf, Bh,
      BIsHalf, 1, StepFirst, StepEnd, RawPartials, R, UseBias, Bias, FScales,
      FBlockScales, SH, ScalesHalf, Bs);
  else
    cai_codes_int4_body(FNumAs, FNumBs, FSize, ActFN, FPackedAs, Bf, Bh,
      BIsHalf, 0, StepFirst, StepEnd, RawPartials, R, UseBias, Bias, FScales,
      FBlockScales, SH, ScalesHalf, Bs);
}

// Q4_0 WEIGHT twin of cai_dot_product_int8_tiled: same tile, same launch
// geometry, same fused tail (FScales is the row of 1.0 PrepareForComputeInt4
// uploads). The A operand is the interleaved packed layout of
// cai_dot_product_int4_splitk (FPackedAs[a + p*FNumAs], p = k/2, low nibble
// = code k, high = code k+1, +8 biased; FBlockScales[a + blk*FNumAs]). The
// dequantize-then-multiply order differs from pass 1's block-sum-then-scale
// by float rounding order only. FSize is a multiple of 32 (the
// PrepareForComputeInt4 invariant), so no step is ragged. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int4_tiled
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const uchar* FPackedAs,
  __global const float* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales,
  __global const float* FBlockScales
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  cai_codes_int4_launch(FNumAs, FNumBs, FSize, ActFN, FPackedAs,
    FInputBufferBs, 0, 0, 0, FSize / CAI_TILED_KSTEP, 0, FResultBuffer,
    UseBias, FRowBias, FScales, FBlockScales, 0, 0, Bs);
} // end of kernel

// HALF BLOCK SCALE twin of cai_dot_product_int4_tiled (FBlockScales holds one
// half per block, as cai_dot_product_int4_splitk_hs). Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int4_tiled_hs
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const uchar* FPackedAs,
  __global const float* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales,
  __global const half* FBlockScales
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  cai_codes_int4_launch(FNumAs, FNumBs, FSize, ActFN, FPackedAs,
    FInputBufferBs, 0, 0, 0, FSize / CAI_TILED_KSTEP, 0, FResultBuffer,
    UseBias, FRowBias, FScales, 0, FBlockScales, 1, Bs);
} // end of kernel

// Q4_0 twin of cai_dot_product_int8_tiled_splitk; the partials carry the block
// scales, so the merge applies FScales' row of 1.0. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int4_tiled_splitk
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int StepsPerSplit,
  __global const uchar* FPackedAs,
  __global const float* FInputBufferBs,
  __global float* FPartialBuffer,
  __global const float* FBlockScales
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  int StepFirst, StepEnd;
  cai_codes_split_steps(FSize, StepsPerSplit, &StepFirst, &StepEnd);
  cai_codes_int4_launch(FNumAs, FNumBs, FSize, 0, FPackedAs, FInputBufferBs,
    0, 0, StepFirst, StepEnd, 1,
    FPartialBuffer + get_group_id(2) * FNumAs * FNumBs, 0, 0, 0,
    FBlockScales, 0, 0, Bs);
} // end of kernel

// HALF BLOCK SCALE twin of cai_dot_product_int4_tiled_splitk. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int4_tiled_hs_splitk
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int StepsPerSplit,
  __global const uchar* FPackedAs,
  __global const float* FInputBufferBs,
  __global float* FPartialBuffer,
  __global const half* FBlockScales
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  int StepFirst, StepEnd;
  cai_codes_split_steps(FSize, StepsPerSplit, &StepFirst, &StepEnd);
  cai_codes_int4_launch(FNumAs, FNumBs, FSize, 0, FPackedAs, FInputBufferBs,
    0, 0, StepFirst, StepEnd, 1,
    FPartialBuffer + get_group_id(2) * FNumAs * FNumBs, 0, 0, 0, 0,
    FBlockScales, 1, Bs);
} // end of kernel

// HALF-ACTIVATION twin of cai_dot_product_int4_tiled: B is read through
// vload_half while it is staged, as cai_dot_product_int8_tiled_h. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int4_tiled_h
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const uchar* FPackedAs,
  __global const half* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales,
  __global const float* FBlockScales
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  cai_codes_int4_launch(FNumAs, FNumBs, FSize, ActFN, FPackedAs,
    0, FInputBufferBs, 1, 0, FSize / CAI_TILED_KSTEP, 0, FResultBuffer,
    UseBias, FRowBias, FScales, FBlockScales, 0, 0, Bs);
} // end of kernel

// cai_dot_product_int4_tiled_hs with a half B. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int4_tiled_h_hs
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const uchar* FPackedAs,
  __global const half* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales,
  __global const half* FBlockScales
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  cai_codes_int4_launch(FNumAs, FNumBs, FSize, ActFN, FPackedAs,
    0, FInputBufferBs, 1, 0, FSize / CAI_TILED_KSTEP, 0, FResultBuffer,
    UseBias, FRowBias, FScales, 0, FBlockScales, 1, Bs);
} // end of kernel

// cai_dot_product_int4_tiled_splitk with a half B; the partials stay FP32.
// Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int4_tiled_h_splitk
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int StepsPerSplit,
  __global const uchar* FPackedAs,
  __global const half* FInputBufferBs,
  __global float* FPartialBuffer,
  __global const float* FBlockScales
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  int StepFirst, StepEnd;
  cai_codes_split_steps(FSize, StepsPerSplit, &StepFirst, &StepEnd);
  cai_codes_int4_launch(FNumAs, FNumBs, FSize, 0, FPackedAs, 0,
    FInputBufferBs, 1, StepFirst, StepEnd, 1,
    FPartialBuffer + get_group_id(2) * FNumAs * FNumBs, 0, 0, 0,
    FBlockScales, 0, 0, Bs);
} // end of kernel

// cai_dot_product_int4_tiled_hs_splitk with a half B. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_CODES_LANES, 1, 1)))
void cai_dot_product_int4_tiled_h_hs_splitk
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int StepsPerSplit,
  __global const uchar* FPackedAs,
  __global const half* FInputBufferBs,
  __global float* FPartialBuffer,
  __global const half* FBlockScales
)
{
  __local float Bs[CAI_TILED_B_ELEMS] __attribute__((aligned(16)));
  int StepFirst, StepEnd;
  cai_codes_split_steps(FSize, StepsPerSplit, &StepFirst, &StepEnd);
  cai_codes_int4_launch(FNumAs, FNumBs, FSize, 0, FPackedAs, 0,
    FInputBufferBs, 1, StepFirst, StepEnd, 1,
    FPartialBuffer + get_group_id(2) * FNumAs * FNumBs, 0, 0, 0, 0,
    FBlockScales, 1, Bs);
} // end of kernel

// BLOCK GRID of the code kernels (the _block entry points): a work-group of
// CAI_BLOCK_LANES lanes owns CAI_BLOCK_ROWS rows x CAI_BLOCK_COLS columns, so a
// weight crosses the memory system once per 128 columns instead of once per 16.
// Per K-step of CAI_TILED_KSTEP the work-group stages the A tile, dequantized
// to float (As[k][row], 16 KB), and the B tile (Bs[k][col], 16.5 KB) in local
// memory; each lane then reads 2 float4 of A and 2 float4 of B per k from
// local and does 64 multiply-adds into its 8 rows x 8 columns (64 float
// accumulators). 32.5 KB of local memory per work-group leaves no room for a
// second stage under the 48 KB limit, so the next step's global loads go to
// registers before the multiply-adds (about 20 registers) and land in local
// memory after them. Register estimate per lane: 64 accumulators + 16 operands
// + 20-22 staged loads + addresses, about 115, so two work-groups fit an SM of
// 64K registers.
//
// Lane maps (shifts and masks of the lane id only):
// - A stage: row quad lid & 31 (4 rows, one 4-byte code load, read from
//   min(row, FNumAs-4) as cai_codes_int8_body), K lanes lid >> 5 + 8j; a warp
//   stores 32 consecutive float4, no bank conflict.
// - B stage: column lid >> 1, float4 j at k = (lid & 1)*4 + 8j (a lane pair
//   reads 32 contiguous bytes of a column); the 4-float row padding of Bs puts
//   the pair's scalar stores 16 banks apart.
// - Multiply-add: rows 4*(lid & 15) + {0..3, 64..67}, columns 4*(lid >> 4) +
//   {0..3, 64..67}; a warp reads 16 A float4 and 2 broadcast B float4 per k.
// Ragged edges: a row quad past FNumAs-4 stages rows FNumAs-4..FNumAs-1 and
// stores only its own; columns past FNumBs and k past FSize (the int8 tail)
// stage zeros. The scale/bias/activation tail is cai_codes_store_col4.
#define CAI_BLOCK_LANES 256
#define CAI_BLOCK_ROWS 128
#define CAI_BLOCK_COLS 128
#define CAI_BLOCK_HALF 64
#define CAI_BLOCK_A_STRIDE CAI_BLOCK_ROWS
#define CAI_BLOCK_B_STRIDE (CAI_BLOCK_COLS + 4)
#define CAI_BLOCK_A_ELEMS (CAI_TILED_KSTEP * CAI_BLOCK_A_STRIDE)
#define CAI_BLOCK_B_ELEMS (CAI_TILED_KSTEP * CAI_BLOCK_B_STRIDE)

// The lane maps above are written out for these values (lid & 31 row quads x
// lid >> 5 K lanes, lid >> 1 columns, 16 x 16 multiply-add lanes).
#if (CAI_BLOCK_LANES != 256) || (CAI_TILED_KSTEP != 32) || (CAI_BLOCK_ROWS != 128) || (CAI_BLOCK_COLS != 128)
#error "the _block lane maps need CAI_BLOCK_LANES 256, CAI_TILED_KSTEP 32 and 128x128 tiles"
#endif

// B element (column ColPos / FSize, reduction k), or 0 past FSize or when the
// column is not Valid. BIsHalf is a compile-time constant at every call site.
static inline float cai_block_b1(__global const float* Bf,
  __global const half* Bh, const int BIsHalf, const int FSize,
  const int ColPos, const int k, const int Valid)
{
  if (!(Valid && (k < FSize))) return 0.0f;
  return BIsHalf ? vload_half(ColPos + k, Bh) : Bf[ColPos + k];
}

// Global loads of this lane's 16 B elements of the K-step at k0 into Reg.
static inline void cai_block_load_b(__global const float* Bf,
  __global const half* Bh, const int BIsHalf, const int FNumBs,
  const int FSize, const int b0, const int k0, const int lid, float4* Reg)
{
  const int gb = b0 + (lid >> 1);
  const int Valid = gb < FNumBs;
  const int ColPos = min(gb, FNumBs - 1) * FSize;
  const int kLane = k0 + ((lid & 1) << 2);
  if ((FSize & 3) == 0)
  {
    // Each float4 lies wholly inside or past FSize and is 16-byte aligned.
    #pragma unroll
    for (int j = 0; j < 4; j++)
    {
      const int k = kLane + 8 * j;
      if (Valid && (k < FSize))
        Reg[j] = BIsHalf ? vloada_half4((ColPos + k) >> 2, Bh)
          : *((__global const float4*)(Bf + ColPos + k));
      else Reg[j] = (float4)(0.0f);
    }
  }
  else
  {
    #pragma unroll
    for (int j = 0; j < 4; j++)
    {
      const int k = kLane + 8 * j;
      Reg[j] = (float4)(cai_block_b1(Bf, Bh, BIsHalf, FSize, ColPos, k, Valid),
        cai_block_b1(Bf, Bh, BIsHalf, FSize, ColPos, k + 1, Valid),
        cai_block_b1(Bf, Bh, BIsHalf, FSize, ColPos, k + 2, Valid),
        cai_block_b1(Bf, Bh, BIsHalf, FSize, ColPos, k + 3, Valid));
    }
  }
}

// Stores cai_block_load_b's Reg as Bs[k][column]. The caller owns the barriers.
static inline void cai_block_store_b(__local float* Bs, const float4* Reg,
  const int lid)
{
  __local float* Dst = Bs + ((lid & 1) << 2) * CAI_BLOCK_B_STRIDE + (lid >> 1);
  #pragma unroll
  for (int j = 0; j < 4; j++)
  {
    Dst[0] = Reg[j].s0;
    Dst[CAI_BLOCK_B_STRIDE] = Reg[j].s1;
    Dst[2 * CAI_BLOCK_B_STRIDE] = Reg[j].s2;
    Dst[3 * CAI_BLOCK_B_STRIDE] = Reg[j].s3;
    Dst += 8 * CAI_BLOCK_B_STRIDE;
  }
}

// Global loads of the lane's A codes of the K-step at k0: int8 at k0 + (lid >> 5)
// + 8j (zero past FSize), or int4 pairs k0/2 + (lid >> 5) + 8j and block scales
// (from SH as half when ScalesHalf, a compile-time constant).
static inline void cai_block_load_a(__global const char* A8,
  __global const uchar* A4, __global const float* FBlockScales,
  __global const half* SH, const int ScalesHalf,
  const int AIsInt4, const int RowsAligned, const int FNumAs, const int FSize,
  const int Base, const int k0, const int lid, char4* Codes8, uchar4* Pairs4,
  float4* BlockScale)
{
  if (AIsInt4)
  {
    __global const uchar* P = A4 + Base + ((k0 >> 1) + (lid >> 5)) * FNumAs;
    #pragma unroll
    for (int j = 0; j < 2; j++)
      Pairs4[j] = RowsAligned ? *((__global const uchar4*)(P + 8 * j * FNumAs))
        : vload4(0, P + 8 * j * FNumAs);
    if (ScalesHalf)
      *BlockScale = vload_half4(0, SH + Base + (k0 >> 5) * FNumAs);
    else
    {
      __global const float* S = FBlockScales + Base + (k0 >> 5) * FNumAs;
      *BlockScale = RowsAligned ? *((__global const float4*)S) : vload4(0, S);
    }
  }
  else
  {
    const int kLane = k0 + (lid >> 5);
    #pragma unroll
    for (int j = 0; j < 4; j++)
    {
      const int k = kLane + 8 * j;
      Codes8[j] = (k < FSize)
        ? cai_codes_load4(A8 + Base + k * FNumAs, RowsAligned) : (char4)(0);
    }
  }
}

// Stores cai_block_load_a's registers as float weights As[k][row].
static inline void cai_block_store_a(__local float* As, const int AIsInt4,
  const char4* Codes8, const uchar4* Pairs4, const float4 BlockScale,
  const int lid)
{
  __local float* Dst = As + ((lid & 31) << 2);
  if (AIsInt4)
  {
    #pragma unroll
    for (int j = 0; j < 2; j++)
    {
      const int4 c = convert_int4(Pairs4[j]);
      const int k = 2 * ((lid >> 5) + 8 * j);
      *((__local float4*)(Dst + k * CAI_BLOCK_A_STRIDE)) =
        convert_float4((c & 15) - 8) * BlockScale;
      *((__local float4*)(Dst + (k + 1) * CAI_BLOCK_A_STRIDE)) =
        convert_float4((c >> 4) - 8) * BlockScale;
    }
  }
  else
  {
    #pragma unroll
    for (int j = 0; j < 4; j++)
      *((__local float4*)(Dst + ((lid >> 5) + 8 * j) * CAI_BLOCK_A_STRIDE)) =
        convert_float4(Codes8[j]);
  }
}

// Columns Col (0..7 of the lane) times the lane's two row quads a0/a1.
#define CAI_BLOCK_MAD_COL(Col, BValue) \
  acc[2 * (Col)] = mad(a0, (float4)(BValue), acc[2 * (Col)]); \
  acc[2 * (Col) + 1] = mad(a1, (float4)(BValue), acc[2 * (Col) + 1]);

// Block body of the _block entry points; AIsInt4, BIsHalf and
// RowsAligned are compile-time constants at every call site. Coded by Claude (AI).
static inline void cai_block_body(const int FNumAs, const int FNumBs,
  const int FSize, const int ActFN, __global const char* A8,
  __global const uchar* A4, __global const float* FBlockScales,
  __global const half* SH, const int ScalesHalf,
  const int AIsInt4, __global const float* Bf, __global const half* Bh,
  const int BIsHalf, const int RowsAligned, __global float* R,
  const int UseBias, __global const float* Bias,
  __global const float* FScales, __local float* As, __local float* Bs)
{
  const int lid = get_local_id(0);
  const int a0Tile = get_group_id(0) * CAI_BLOCK_ROWS;
  const int b0 = get_group_id(1) * CAI_BLOCK_COLS;
  const int StageBase = min(a0Tile + ((lid & 31) << 2),
    FNumAs - CAI_CODES_ROWS_PER_LANE);
  const int RowLane = (lid & 15) << 2;
  const int ColLane = (lid >> 4) << 2;
  float4 acc[16];
  #pragma unroll
  for (int i = 0; i < 16; i++) acc[i] = (float4)(0.0f);

  char4 Codes8[4];
  uchar4 Pairs4[2];
  float4 BlockScale = (float4)(0.0f);
  float4 BReg[4];
  cai_block_load_a(A8, A4, FBlockScales, SH, ScalesHalf, AIsInt4, RowsAligned,
    FNumAs, FSize, StageBase, 0, lid, Codes8, Pairs4, &BlockScale);
  cai_block_load_b(Bf, Bh, BIsHalf, FNumBs, FSize, b0, 0, lid, BReg);
  const int MaxStepPos = (FSize - 1) / CAI_TILED_KSTEP;
  for (int step = 0; step <= MaxStepPos; step++)
  {
    // The previous step's reads must finish before the tiles are overwritten.
    barrier(CLK_LOCAL_MEM_FENCE);
    cai_block_store_a(As, AIsInt4, Codes8, Pairs4, BlockScale, lid);
    cai_block_store_b(Bs, BReg, lid);
    barrier(CLK_LOCAL_MEM_FENCE);
    // The next step's loads fly during this step's multiply-adds.
    if (step < MaxStepPos)
    {
      const int kNext = (step + 1) * CAI_TILED_KSTEP;
      cai_block_load_a(A8, A4, FBlockScales, SH, ScalesHalf, AIsInt4,
        RowsAligned, FNumAs, FSize, StageBase, kNext, lid, Codes8, Pairs4,
        &BlockScale);
      cai_block_load_b(Bf, Bh, BIsHalf, FNumBs, FSize, b0, kNext, lid, BReg);
    }
    #pragma unroll
    for (int k = 0; k < CAI_TILED_KSTEP; k++)
    {
      __local const float* ARow = As + k * CAI_BLOCK_A_STRIDE + RowLane;
      __local const float* BRow = Bs + k * CAI_BLOCK_B_STRIDE + ColLane;
      const float4 a0 = *((__local const float4*)ARow);
      const float4 a1 = *((__local const float4*)(ARow + CAI_BLOCK_HALF));
      const float4 b0v = *((__local const float4*)BRow);
      const float4 b1v = *((__local const float4*)(BRow + CAI_BLOCK_HALF));
      CAI_BLOCK_MAD_COL(0, b0v.s0)
      CAI_BLOCK_MAD_COL(1, b0v.s1)
      CAI_BLOCK_MAD_COL(2, b0v.s2)
      CAI_BLOCK_MAD_COL(3, b0v.s3)
      CAI_BLOCK_MAD_COL(4, b1v.s0)
      CAI_BLOCK_MAD_COL(5, b1v.s1)
      CAI_BLOCK_MAD_COL(6, b1v.s2)
      CAI_BLOCK_MAD_COL(7, b1v.s3)
    }
  }

  // acc[2c + h]: column c of the lane (ColLane + (c & 3) + 64*(c >> 2)), row
  // quad h (RowLane + 64*h).
  #pragma unroll
  for (int h = 0; h < 2; h++)
  {
    const int FirstRow = a0Tile + RowLane + h * CAI_BLOCK_HALF;
    if (FirstRow < FNumAs)
    {
      const int Base = min(FirstRow, FNumAs - CAI_CODES_ROWS_PER_LANE);
      const float4 RowScale = vload4(0, FScales + Base);
      const float4 RowBias = (UseBias != 0) ? vload4(0, Bias + Base)
        : (float4)(0.0f);
      #pragma unroll
      for (int c = 0; c < 8; c++)
      {
        const int gb = b0 + ColLane + (c & 3) + (c >> 2) * CAI_BLOCK_HALF;
        if (gb < FNumBs)
          cai_codes_store_col4(FNumAs, ActFN, UseBias, R, RowScale, RowBias,
            Base, FirstRow, gb, acc[2 * c + h]);
      }
    }
  }
}

// Shared by the _block entry points: one uniform branch picks the
// 4-byte load instance, as cai_codes_int8_launch.
static inline void cai_block_launch(const int FNumAs, const int FNumBs,
  const int FSize, const int ActFN, __global const char* A8,
  __global const uchar* A4, __global const float* FBlockScales,
  __global const half* SH, const int ScalesHalf,
  const int AIsInt4, __global const float* Bf, __global const half* Bh,
  const int BIsHalf, __global float* R, const int UseBias,
  __global const float* Bias, __global const float* FScales,
  __local float* As, __local float* Bs)
{
  if ((FNumAs & (CAI_CODES_ROWS_PER_LANE - 1)) == 0)
    cai_block_body(FNumAs, FNumBs, FSize, ActFN, A8, A4, FBlockScales, SH,
      ScalesHalf, AIsInt4, Bf, Bh, BIsHalf, 1, R, UseBias, Bias, FScales, As,
      Bs);
  else
    cai_block_body(FNumAs, FNumBs, FSize, ActFN, A8, A4, FBlockScales, SH,
      ScalesHalf, AIsInt4, Bf, Bh, BIsHalf, 0, R, UseBias, Bias, FScales, As,
      Bs);
}

// cai_dot_product_int8_tiled on the block grid. Launch: global (ceil(FNumAs /
// 128) * 256, ceil(FNumBs / 128)), local (256, 1). Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_BLOCK_LANES, 1, 1)))
void cai_dot_product_int8_tiled_block
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const char* FInputBufferAs,
  __global const float* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales
)
{
  __local float As[CAI_BLOCK_A_ELEMS] __attribute__((aligned(16)));
  __local float Bs[CAI_BLOCK_B_ELEMS] __attribute__((aligned(16)));
  cai_block_launch(FNumAs, FNumBs, FSize, ActFN, FInputBufferAs, 0, 0, 0, 0, 0,
    FInputBufferBs, 0, 0, FResultBuffer, UseBias, FRowBias, FScales, As, Bs);
}

// cai_dot_product_int8_tiled_h on the block grid. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_BLOCK_LANES, 1, 1)))
void cai_dot_product_int8_tiled_h_block
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const char* FInputBufferAs,
  __global const half* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales
)
{
  __local float As[CAI_BLOCK_A_ELEMS] __attribute__((aligned(16)));
  __local float Bs[CAI_BLOCK_B_ELEMS] __attribute__((aligned(16)));
  cai_block_launch(FNumAs, FNumBs, FSize, ActFN, FInputBufferAs, 0, 0, 0, 0, 0,
    0, FInputBufferBs, 1, FResultBuffer, UseBias, FRowBias, FScales, As, Bs);
}

// cai_dot_product_int4_tiled on the block grid (FSize a multiple of 32: one
// Q4_0 block per K-step). Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_BLOCK_LANES, 1, 1)))
void cai_dot_product_int4_tiled_block
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const uchar* FPackedAs,
  __global const float* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales,
  __global const float* FBlockScales
)
{
  __local float As[CAI_BLOCK_A_ELEMS] __attribute__((aligned(16)));
  __local float Bs[CAI_BLOCK_B_ELEMS] __attribute__((aligned(16)));
  cai_block_launch(FNumAs, FNumBs, FSize, ActFN, 0, FPackedAs, FBlockScales, 0,
    0, 1, FInputBufferBs, 0, 0, FResultBuffer, UseBias, FRowBias, FScales, As,
    Bs);
}

// cai_dot_product_int4_tiled_hs on the block grid. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_BLOCK_LANES, 1, 1)))
void cai_dot_product_int4_tiled_hs_block
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const uchar* FPackedAs,
  __global const float* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales,
  __global const half* FBlockScales
)
{
  __local float As[CAI_BLOCK_A_ELEMS] __attribute__((aligned(16)));
  __local float Bs[CAI_BLOCK_B_ELEMS] __attribute__((aligned(16)));
  cai_block_launch(FNumAs, FNumBs, FSize, ActFN, 0, FPackedAs, 0, FBlockScales,
    1, 1, FInputBufferBs, 0, 0, FResultBuffer, UseBias, FRowBias, FScales, As,
    Bs);
}

// cai_dot_product_int4_tiled_h on the block grid. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_BLOCK_LANES, 1, 1)))
void cai_dot_product_int4_tiled_h_block
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const uchar* FPackedAs,
  __global const half* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales,
  __global const float* FBlockScales
)
{
  __local float As[CAI_BLOCK_A_ELEMS] __attribute__((aligned(16)));
  __local float Bs[CAI_BLOCK_B_ELEMS] __attribute__((aligned(16)));
  cai_block_launch(FNumAs, FNumBs, FSize, ActFN, 0, FPackedAs, FBlockScales, 0,
    0, 1, 0, FInputBufferBs, 1, FResultBuffer, UseBias, FRowBias, FScales, As,
    Bs);
}

// cai_dot_product_int4_tiled_h_hs on the block grid. Coded by Claude (AI).
__kernel __attribute__((reqd_work_group_size(CAI_BLOCK_LANES, 1, 1)))
void cai_dot_product_int4_tiled_h_hs_block
(
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  const int ActFN,
  __global const uchar* FPackedAs,
  __global const half* FInputBufferBs,
  __global float* FResultBuffer,
  const int UseBias,
  __global const float* FRowBias,
  __global const float* FScales,
  __global const half* FBlockScales
)
{
  __local float As[CAI_BLOCK_A_ELEMS] __attribute__((aligned(16)));
  __local float Bs[CAI_BLOCK_B_ELEMS] __attribute__((aligned(16)));
  cai_block_launch(FNumAs, FNumBs, FSize, ActFN, 0, FPackedAs, 0, FBlockScales,
    1, 1, 0, FInputBufferBs, 1, FResultBuffer, UseBias, FRowBias, FScales, As,
    Bs);
}

__kernel void cai_dot_product2
(
  const int FThreadCount,
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  int ActFN,
  __global float* FInputBufferAs,
  __global float* FInputBufferBs,
  __global float* FResultBuffer
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);

  if ( (a_id < FNumAs) && (b_id < FNumBs) )
  {
    const int VectBPos = b_id * FSize;

    float DotProductResult = 0;
    int i = 0;

    const int FSizeMinus8  = FSize -  8;
    const int FSizeMinus32 = FSize - 32;

    const int a0 =  0*FNumAs;
    const int a1 =  1*FNumAs;
    const int a2 =  2*FNumAs;
    const int a3 =  3*FNumAs;
    const int a4 =  4*FNumAs;
    const int a5 =  5*FNumAs;
    const int a6 =  6*FNumAs;
    const int a7 =  7*FNumAs;
    const int a8 =  8*FNumAs;
    const int a9 =  9*FNumAs;
    const int a10 = 10*FNumAs;
    const int a11 = 11*FNumAs;
    const int a12 = 12*FNumAs;
    const int a13 = 13*FNumAs;
    const int a14 = 14*FNumAs;
    const int a15 = 15*FNumAs;
    const int a16 = 16*FNumAs;
    const int a17 = 17*FNumAs;
    const int a18 = 18*FNumAs;
    const int a19 = 19*FNumAs;
    const int a20 = 20*FNumAs;
    const int a21 = 21*FNumAs;
    const int a22 = 22*FNumAs;
    const int a23 = 23*FNumAs;
    const int a24 = 24*FNumAs;
    const int a25 = 25*FNumAs;
    const int a26 = 26*FNumAs;
    const int a27 = 27*FNumAs;
    const int a28 = 28*FNumAs;
    const int a29 = 29*FNumAs;
    const int a30 = 30*FNumAs;
    const int a31 = 31*FNumAs;

    while (i < FSizeMinus32)
    {
      const int startBPos = i + VectBPos;

      //a_id + (i+31)*FNumAs -> a_id + i*FNumAs + FNumAs * 31 -> ai + a31

      const int ai =  a_id + i*FNumAs;

      DotProductResult =
        mad(FInputBufferAs[ai +  a0], FInputBufferBs[startBPos +  0],
        mad(FInputBufferAs[ai +  a1], FInputBufferBs[startBPos +  1],
        mad(FInputBufferAs[ai +  a2], FInputBufferBs[startBPos +  2],
        mad(FInputBufferAs[ai +  a3], FInputBufferBs[startBPos +  3],
        mad(FInputBufferAs[ai +  a4], FInputBufferBs[startBPos +  4],
        mad(FInputBufferAs[ai +  a5], FInputBufferBs[startBPos +  5],
        mad(FInputBufferAs[ai +  a6], FInputBufferBs[startBPos +  6],
        mad(FInputBufferAs[ai +  a7], FInputBufferBs[startBPos +  7],
        mad(FInputBufferAs[ai +  a8], FInputBufferBs[startBPos +  8],
        mad(FInputBufferAs[ai +  a9], FInputBufferBs[startBPos +  9],
        mad(FInputBufferAs[ai + a10], FInputBufferBs[startBPos + 10],
        mad(FInputBufferAs[ai + a11], FInputBufferBs[startBPos + 11],
        mad(FInputBufferAs[ai + a12], FInputBufferBs[startBPos + 12],
        mad(FInputBufferAs[ai + a13], FInputBufferBs[startBPos + 13],
        mad(FInputBufferAs[ai + a14], FInputBufferBs[startBPos + 14],
        mad(FInputBufferAs[ai + a15], FInputBufferBs[startBPos + 15],
        mad(FInputBufferAs[ai + a16], FInputBufferBs[startBPos + 16],
        mad(FInputBufferAs[ai + a17], FInputBufferBs[startBPos + 17],
        mad(FInputBufferAs[ai + a18], FInputBufferBs[startBPos + 18],
        mad(FInputBufferAs[ai + a19], FInputBufferBs[startBPos + 19],
        mad(FInputBufferAs[ai + a20], FInputBufferBs[startBPos + 20],
        mad(FInputBufferAs[ai + a21], FInputBufferBs[startBPos + 21],
        mad(FInputBufferAs[ai + a22], FInputBufferBs[startBPos + 22],
        mad(FInputBufferAs[ai + a23], FInputBufferBs[startBPos + 23],
        mad(FInputBufferAs[ai + a24], FInputBufferBs[startBPos + 24],
        mad(FInputBufferAs[ai + a25], FInputBufferBs[startBPos + 25],
        mad(FInputBufferAs[ai + a26], FInputBufferBs[startBPos + 26],
        mad(FInputBufferAs[ai + a27], FInputBufferBs[startBPos + 27],
        mad(FInputBufferAs[ai + a28], FInputBufferBs[startBPos + 28],
        mad(FInputBufferAs[ai + a29], FInputBufferBs[startBPos + 29],
        mad(FInputBufferAs[ai + a30], FInputBufferBs[startBPos + 30],
        mad(FInputBufferAs[ai + a31], FInputBufferBs[startBPos + 31],
        DotProductResult
        ))))))))
        ))))))))
        ))))))))
        ))))))));
      i += 32;
    }

    while (i < FSizeMinus8)
    {
      const int startBPos = i + VectBPos;
      const int ai =  a_id + i*FNumAs;

      DotProductResult =
        mad(FInputBufferAs[ai +  a0], FInputBufferBs[startBPos +  0],
        mad(FInputBufferAs[ai +  a1], FInputBufferBs[startBPos +  1],
        mad(FInputBufferAs[ai +  a2], FInputBufferBs[startBPos +  2],
        mad(FInputBufferAs[ai +  a3], FInputBufferBs[startBPos +  3],
        mad(FInputBufferAs[ai +  a4], FInputBufferBs[startBPos +  4],
        mad(FInputBufferAs[ai +  a5], FInputBufferBs[startBPos +  5],
        mad(FInputBufferAs[ai +  a6], FInputBufferBs[startBPos +  6],
        mad(FInputBufferAs[ai +  a7], FInputBufferBs[startBPos +  7],
        DotProductResult))))))));
      i += 8;
    }

    while (i < FSize)
    {
      DotProductResult =
        mad(FInputBufferAs[a_id + i*FNumAs], FInputBufferBs[i + VectBPos], DotProductResult);
        i += 1;
    }

    FResultBuffer[b_id * FNumAs + a_id] = DotProductResult;
  }
} // end of kernel

#define TS 16 // The tile-size
__kernel void simpleGEMMT(
  const int FThreadCount,
  const int M, const int N, const int K,
  int ActFN,
  __global float* A,
  __global float* B,
  __global float* C) {

    // Thread identifiers
    const int row = get_local_id(0); // Local row ID (max: TS)
    const int col = get_local_id(1); // Local col ID (max: TS)
    const int globalRow = TS*get_group_id(0) + row; // 0..M
    const int globalCol = TS*get_group_id(1) + col; // 0..N

    // Local memory to fit a tile of A and B
    __local float Asub[TS][TS];
    __local float Bsub[TS][TS];

    // Initialise the accumulation registers
    float acc;
    acc = 0.0f;

    // Loop over all tiles
    int numTiles = K/TS;
    for (int t=0; t<numTiles; t++) {

        // Load one tile of A and B into local memory
        int tiledIndex = TS*t;
        //int indexA = globalRow*K + tiledIndex + col; // not interleaved: a_id*K + i // a_id = globalRow; i = tileIndex + col
        int indexA = globalRow + (tiledIndex + col)*M; // interleaved: a_id + (i+0)*FNumAs
        int indexB = globalCol*K + tiledIndex + row;
        Asub[row][col] = A[indexA];
        Bsub[row][col] = B[indexB];

        // Synchronise to make sure the tile is loaded
        barrier(CLK_LOCAL_MEM_FENCE);

        // Perform the computation for a single tile
        for (int k=0; k<TS; k++) {
          acc += Asub[row][k] * Bsub[k][col];
        }

        // Synchronise before loading the next tile
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    C[globalCol * M + globalRow] = acc;
}

__kernel void cai_dot_product_simple
(
  const int FThreadCount,
  const int FNumAs,
  const int FNumBs,
  const int FSize,
  int ActFN,
  __global   float16* FInputBufferAs,
  __global   float16* FInputBufferBs,
  __global   float* FResultBuffer
)
{
  const int a_id = get_global_id(0);
  const int b_id = get_global_id(1);
  const int SizeDiv16 = FSize / 16;

  if ( (a_id < FNumAs) && (b_id < FNumBs) )
  {
    const int VectAPos = a_id * SizeDiv16;
    const int VectBPos = b_id * SizeDiv16;

    float16 DotProductResult = 0.0f;
    int i = 0;

    while (i < SizeDiv16)
    {
      DotProductResult =
        mad(FInputBufferAs[VectAPos + i], FInputBufferBs[VectBPos + i], DotProductResult);
        i += 1;
    }

    float8 Final8 = DotProductResult.lo + DotProductResult.hi;
    float4 Final4 = Final8.lo + Final8.hi;
    float2 Final2 = Final4.lo + Final4.hi;
    float FinalResult   = Final2.lo + Final2.hi;

    if (ActFN == 1)
    {
      if (FinalResult < 0.0f) { FinalResult = 0.0f; }
    }

    FResultBuffer[b_id * FNumAs + a_id] = FinalResult;//b_id + a_id;
  }
} // end of kernel

// myGEMM5 adapted from https://cnugteren.github.io/tutorial/pages/page7.html
#define TSM 16                 // The tile-size in dimension M
#define TSN 16                 // The tile-size in dimension N
#define TSK 16                 // The tile-size in dimension K
#define WPTM 1                 // The work-per-thread in dimension N
#define WPTN 1                 // The work-per-thread in dimension N
#define RTSM (TSM/WPTN)        // The reduced tile-size in dimension M
#define RTSN (TSN/WPTN)        // The reduced tile-size in dimension N
#define LPT ((TSK*TSM)/(RTSM*RTSN)) // The loads-per-thread for a tile
__kernel void myGEMM5(
  const int FThreadCount,
  const int M, const int N, const int K,
  int ActFN,
  __global float* A,
  __global float* B,
  __global float* C) {

    // Thread identifiers
    const int row = get_local_id(0); // Local row ID (max: TSM)
    const int col = get_local_id(1); // Local col ID (max: TSN/WPTN)
    const int globalRow = TSM*get_group_id(0) + row; // 0..M
    const int globalCol = TSN*get_group_id(1) + col; // 0..N

    // Local memory to fit a tile of A and B
    __local float Asub[TSK][TSM];
    __local float Bsub[TSN][TSK];

    // Initialise the accumulation registers
    float acc[WPTN];
    for (int w=0; w<WPTN; w++) {
        acc[w] = 0.0f;
    }

    // Loop over all tiles
    int numTiles = K/TSK;
    for (int t=0; t<numTiles; t++) {

        // Load one tile of A and B into local memory
        for (int l=0; l<LPT; l++) {
            int tiledIndex = TSK*t + col + l*RTSN;
            int indexA = tiledIndex*M + TSM*get_group_id(0) + row;
            int indexB = tiledIndex*N + TSN*get_group_id(1) + row;
            Asub[col + l*RTSN][row] = A[indexA];
            Bsub[row][col + l*RTSN] = B[indexB];
       }

        // Synchronise to make sure the tile is loaded
        barrier(CLK_LOCAL_MEM_FENCE);

        // Perform the computation for a single tile
        for (int k=0; k<TSK; k++) {
            for (int w=0; w<WPTN; w++) {
                acc[w] += Asub[k][row] * Bsub[col + w*RTSN][k];
            }
        }

        // Synchronise before loading the next tile
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store the final results in C
    for (int w=0; w<WPTN; w++)
    {
        if (ActFN == 1)
        {
          if (acc[w] < 0.0f) { acc[w] = 0.0f; }
        }

        C[(globalCol + w*RTSN)*M + globalRow] = acc[w];
    }
}

#define LPTA ((TSK*TSM)/(RTSM*RTSN)) // Loads-per-thread for A
#define LPTB ((TSK*TSN)/(RTSM*RTSN)) // Loads-per-thread for B

// myGEMM6 adapted from https://cnugteren.github.io/tutorial/pages/page8.html
// Use 2D register blocking (further increase in work per thread)
__kernel void myGEMM6(
  const int FThreadCount,
  const int M, const int N, const int K,
  int ActFN,
  __global float* A,
  __global float* B,
  __global float* C) {
    // Thread identifiers
    const int tidm = get_local_id(0); // Local row ID (max: TSM/WPTM)
    const int tidn = get_local_id(1); // Local col ID (max: TSN/WPTN)
    const int offsetM = TSM*get_group_id(0); // Work-group offset
    const int offsetN = TSN*get_group_id(1); // Work-group offset

    // Local memory to fit a tile of A and B
    __local float Asub[TSK][TSM];
    __local float Bsub[TSN][TSK+2];

    // Allocate register space
    float Areg;
    float Breg[WPTN];
    float acc[WPTM][WPTN];

    // Initialise the accumulation registers
    for (int wm=0; wm<WPTM; wm++) {
        for (int wn=0; wn<WPTN; wn++) {
            acc[wm][wn] = 0.0f;
        }
    }

    // Loop over all tiles
    int numTiles = K/TSK;
    for (int t=0; t<numTiles; t++) {

        // Load one tile of A and B into local memory
        for (int la=0; la<LPTA; la++) {
            int tid = tidn*RTSM + tidm;
            int id = la*RTSN*RTSM + tid;
            int row = id % TSM;
            int col = id / TSM;
            int tiledIndex = TSK*t + col;
            Asub[col][row] = A[tiledIndex*M + offsetM + row];
            Bsub[row][col] = B[tiledIndex*N + offsetN + row];
        }

        // Synchronise to make sure the tile is loaded
        barrier(CLK_LOCAL_MEM_FENCE);

        // Loop over the values of a single tile
        for (int k=0; k<TSK; k++) {

            // Cache the values of Bsub in registers
            for (int wn=0; wn<WPTN; wn++) {
                int col = tidn + wn*RTSN;
                Breg[wn] = Bsub[col][k];
            }

            // Perform the computation
            for (int wm=0; wm<WPTM; wm++) {
                int row = tidm + wm*RTSM;
                Areg = Asub[k][row];
                for (int wn=0; wn<WPTN; wn++) {
                    acc[wm][wn] += Areg * Breg[wn];
                }
            }
        }

        // Synchronise before loading the next tile
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store the final results in C
    for (int wm=0; wm<WPTM; wm++) {
        int globalRow = offsetM + tidm + wm*RTSM;
        for (int wn=0; wn<WPTN; wn++) {
            int globalCol = offsetN + tidn + wn*RTSN;
            if (ActFN == 1)
            {
               if (acc[wm][wn] < 0.0f) { acc[wm][wn] = 0.0f; }
            }

            C[globalCol*M + globalRow] = acc[wm][wn];
        }
    }
}

// this function is under development - do not use it.
__kernel void volume_operations
(
  const int OpID,
  const int FSize,
  __global float* FAs,
  __global float* FBs,
  __global float* FCs,
  const float FA,
  const float FB,
  const float FC
)
{
  const int g_id = get_global_id(0);

  // MulAdd
  if (OpID == 1)
  {
     FAs[g_id] = FAs[g_id] + FBs[g_id] * FB;
  }

  // MulMulAdd
  if (OpID == 2)
  {
     FAs[g_id] = FAs[g_id] * FA + FBs[g_id] * FB;
  }
}

// CAI Bilinear Gather
// Embarrassingly-parallel depth-blend resampler shared by the bilinear-gather
// sampler layers (TNNetFlowWarp / TNNetBackwardWarp / TNNetAffineGridSample /
// TNNetBilinearUpsample). The 4 source corner indices and the 4 bilinear blend
// weights for every output pixel are precomputed ON THE CPU (exact floor /
// border-clamp / zero-pad logic, byte-identical to the scalar forward) and
// uploaded; this kernel only does the heavy memory-bound blend of the four
// Depth-long source columns into the output column.
//   FSrc      : source feature map, raw [(y*W + x)*Depth + d]    (Depth = FDepth)
//   FCorners  : 4 source linear pixel offsets per output pixel (stored as float,
//               exact for any realistic pixel count), [outpix*4 + corner], each =
//               (y*W + x) for an in-bounds corner or -1 for a masked (zero-pad /
//               out-of-range) corner.
//   FWeights  : 4 blend weights per output pixel, [outpix*4 + corner].
//   FDst      : output feature map, raw [outpix*Depth + d].
// One work-item per (outpix, d): global size = FNumOut * FDepth (dim 0).
__kernel void cai_bilinear_gather
(
  const int FNumOut,
  const int FDepth,
  __global const float* FCorners,
  __global const float* FWeights,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumOut * FDepth) return;
  const int outpix = g_id / FDepth;
  const int d      = g_id - outpix * FDepth;
  const int cbase  = outpix * 4;
  float acc = 0.0f;
  for (int c = 0; c < 4; c++)
  {
    const int corner = (int)FCorners[cbase + c];
    if (corner >= 0)
      acc += FWeights[cbase + c] * FSrc[corner * FDepth + d];
  }
  FDst[g_id] = acc;
}

// CAI gather copy: the forward of the layers whose output elements each copy
// one source element or read zero (crop, padding, transposes, space/depth,
// nearest upsample, pixel shuffle and MobileViT reshuffles, token and channel
// gathers; TNNetGatherCopyCL). The tables are per axis (sum of the extents,
// not one entry per element), so they stay cached and add no memory traffic.
// FPlan = [AxisCount, Extent[AxisCount], TableStart[AxisCount], tables]. The
// output index splits into one coordinate per axis, outermost first, and each
// coordinate's table entry is a source offset; the offsets add up, and a
// negative entry makes the element zero. One work-item per OUTPUT element.
__kernel void cai_gather_copy
(
  const int FNumOut,
  __global const int* FPlan,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumOut) return;
  const int AxisCount = FPlan[0];
  int Rest = g_id;
  int SrcPos = 0;
  int IsZero = 0;
  for (int Axis = AxisCount - 1; Axis >= 0; Axis--)
  {
    const int Extent = FPlan[1 + Axis];
    const int Next = Rest / Extent;
    const int Offset = FPlan[FPlan[1 + AxisCount + Axis] + Rest - Next * Extent];
    Rest = Next;
    if (Offset < 0) IsZero = 1; else SrcPos += Offset;
  }
  FDst[g_id] = IsZero ? 0.0f : FSrc[SrcPos];
}

// TNNetTopKGatherTokens selection, step 1: FTokenMax[t] := the maximum of the
// FDepth scores of token t. One work-item per token. Coded by Claude (AI).
__kernel void cai_token_max_score
(
  const int FTokenCnt,
  const int FDepth,
  __global const float* FScores,
  __global float* FTokenMax
)
{
  const int t = get_global_id(0);
  if (t >= FTokenCnt) return;
  const int base = t * FDepth;
  float best = FScores[base];
  for (int d = 1; d < FDepth; d++)
  {
    const float val = FScores[base + d];
    if (val > best) best = val;
  }
  FTokenMax[t] = best;
}

// TNNetTopKGatherTokens selection, step 2: token t's rank in the order
// (score DESCENDING, index ASCENDING) of the host NeuralMarkTopK is the count of
// earlier tokens scoring >= and later tokens scoring >; a rank below FTopK
// writes t * FTokenStride into the cai_gather_copy token table at
// FPlan[FTableOffset + rank]. Counting stops at FTopK, so the cost is O(N^2)
// at worst. Scores must be finite (a NaN breaks the total order). One
// work-item per token. Coded by Claude (AI).
__kernel void cai_topk_token_rank
(
  const int FTokenCnt,
  const int FTopK,
  const int FTokenStride,
  const int FTableOffset,
  __global const float* FTokenMax,
  __global int* FPlan
)
{
  const int t = get_global_id(0);
  if (t >= FTokenCnt) return;
  const float score = FTokenMax[t];
  int rank = 0;
  for (int j = 0; (j < t) && (rank < FTopK); j++)
    if (FTokenMax[j] >= score) rank++;
  for (int j = t + 1; (j < FTokenCnt) && (rank < FTopK); j++)
    if (FTokenMax[j] > score) rank++;
  if (rank < FTopK) FPlan[FTableOffset + rank] = t * FTokenStride;
}

// rfft2 / irfft2 (TNNetRealFFT2D / TNNetInverseRealFFT2D, TNNetRealFFT2DCL) as
// direct DFTs, one work-item per output element, channel index fastest. Any
// W and H: O(N) per element, O(N^2) per line. A real volume is (W, H, C) at
// ((y*W + x)*C + c); a half spectrum is (HalfW, H, 2C) with Re at
// 2*((y*HalfW + kw)*C + c) and Im right after it. FTwid holds cos|sin of
// 2*pi*k/N for k < N, interleaved; the angle index (k*n) mod N is stepped
// exactly, so no float phase accumulates.

// Along W, real -> half spectrum: Dst[y, kw] = sum_x Src[y, x] * exp(-i*2*pi*kw*x/W).
__kernel void cai_rfft2_rows_r2c
(
  const int FNumOut,
  const int FW,
  const int FHalfW,
  const int FC,
  __global const float* FTwid,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumOut) return;
  const int t = g_id / FC;
  const int c = g_id - t * FC;
  const int y = t / FHalfW;
  const int kw = t - y * FHalfW;
  int SrcPos = y * FW * FC + c;
  int Idx = 0;
  float Re = 0.0f;
  float Im = 0.0f;
  for (int x = 0; x < FW; x++)
  {
    const float v = FSrc[SrcPos];
    Re = mad(v, FTwid[2 * Idx], Re);
    Im = mad(-v, FTwid[2 * Idx + 1], Im);
    SrcPos += FC;
    Idx += kw;
    if (Idx >= FW) Idx -= FW;
  }
  FDst[2 * g_id] = Re;
  FDst[2 * g_id + 1] = Im;
}

// Along H, half spectrum -> half spectrum:
//   Dst[ky, kw] = s[kw] * sum_{y < FInRows} Src[y, kw] * exp(i*FSign*2*pi*ky*y/H),
// FSign = -1 (forward) or +1 (unnormalised inverse); s = FBinScale when
// FApplyBinScale != 0, else 1. FInRows < FH skips source rows known to be zero.
// Output rows >= FOutGapRow and source rows >= FInGapRow sit FOutGap and FInGap
// rows further along H, so ky and y above are those shifted positions.
__kernel void cai_rfft2_cols_c2c
(
  const int FNumOut,
  const int FH,
  const int FInRows,
  const int FHalfW,
  const int FC,
  const float FSign,
  const int FApplyBinScale,
  __global const float* FTwid,
  __global const float* FBinScale,
  __global const float* FSrc,
  __global float* FDst,
  const int FOutGapRow,
  const int FOutGap,
  const int FInGapRow,
  const int FInGap
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumOut) return;
  const int RowLen = FHalfW * FC;
  const int OutRow = g_id / RowLen;
  const int Col = g_id - OutRow * RowLen;
  const int ky = (OutRow >= FOutGapRow) ? OutRow + FOutGap : OutRow;
  const int GapStep = (int)(((long)FInGap * ky) % FH);
  int SrcPos = 2 * Col;
  const int SrcStride = 2 * RowLen;
  int Idx = 0;
  float Re = 0.0f;
  float Im = 0.0f;
  for (int y = 0; y < FInRows; y++)
  {
    if (y == FInGapRow)
    {
      Idx += GapStep;
      if (Idx >= FH) Idx -= FH;
    }
    const float a = FSrc[SrcPos];
    const float b = FSrc[SrcPos + 1];
    const float co = FTwid[2 * Idx];
    const float si = FSign * FTwid[2 * Idx + 1];
    Re = mad(a, co, mad(-b, si, Re));
    Im = mad(b, co, mad(a, si, Im));
    SrcPos += SrcStride;
    Idx += ky;
    if (Idx >= FH) Idx -= FH;
  }
  if (FApplyBinScale != 0)
  {
    const float s = FBinScale[Col / FC];
    Re *= s;
    Im *= s;
  }
  FDst[2 * g_id] = Re;
  FDst[2 * g_id + 1] = Im;
}

// Along W, half spectrum -> real (c2r): Dst[y, x] = sum_kw FBinScale[kw] *
// Re(Src[y, kw] * exp(i*2*pi*kw*x/W)). FBinScale carries the Hermitian count
// (1 for DC and an even W's Nyquist bin, 2 for the others) times the norm.
__kernel void cai_irfft2_rows_c2r
(
  const int FNumOut,
  const int FW,
  const int FHalfW,
  const int FC,
  __global const float* FTwid,
  __global const float* FBinScale,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumOut) return;
  const int t = g_id / FC;
  const int c = g_id - t * FC;
  const int y = t / FW;
  const int x = t - y * FW;
  int SrcPos = 2 * (y * FHalfW * FC + c);
  const int SrcStride = 2 * FC;
  int Idx = 0;
  float Sum = 0.0f;
  for (int kw = 0; kw < FHalfW; kw++)
  {
    const float Term = mad(FSrc[SrcPos], FTwid[2 * Idx],
      -FSrc[SrcPos + 1] * FTwid[2 * Idx + 1]);
    Sum = mad(FBinScale[kw], Term, Sum);
    SrcPos += SrcStride;
    Idx += x;
    if (Idx >= FW) Idx -= FW;
  }
  FDst[g_id] = Sum;
}

// TNNetSpectralConv2D per-mode channel mixing between the rfft2 kernels above:
//   Dst[ky, mx, co] = sum_ci W[mx, ky, ci, co] * Src[ky, mx, ci]   (complex),
// W at 2*(((mx*FModesY + ky)*FInDepth + ci)*FOutDepth + co), Re then Im. Src is
// (FModesY, FModesX, FInDepth) and Dst (FModesY, FModesX, FOutDepth) complex.
__kernel void cai_spectral_mode_mix
(
  const int FNumOut,
  const int FModesX,
  const int FModesY,
  const int FInDepth,
  const int FOutDepth,
  __global const float* FWeights,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumOut) return;
  const int Mode = g_id / FOutDepth;
  const int co = g_id - Mode * FOutDepth;
  const int ky = Mode / FModesX;
  const int mx = Mode - ky * FModesX;
  float Re = 0.0f;
  float Im = 0.0f;
  int SrcPos = 2 * Mode * FInDepth;
  int WPos = 2 * ((mx * FModesY + ky) * FInDepth * FOutDepth + co);
  const int WStride = 2 * FOutDepth;
  for (int ci = 0; ci < FInDepth; ci++)
  {
    const float xr = FSrc[SrcPos];
    const float xi = FSrc[SrcPos + 1];
    const float wr = FWeights[WPos];
    const float wi = FWeights[WPos + 1];
    Re = mad(wr, xr, mad(-wi, xi, Re));
    Im = mad(wr, xi, mad(wi, xr, Im));
    SrcPos += 2;
    WPos += WStride;
  }
  FDst[2 * g_id] = Re;
  FDst[2 * g_id + 1] = Im;
}

// CAI Bicubic Gather (separable 4x4 weighted gather forward)
// Coded by Claude (AI).
// Device forward for TNNetBicubicUpsample, the 16-corner sibling of
// cai_bilinear_gather. The caller precomputes, per output pixel, the 16 source
// linear pixel offsets (the 4x4 clamped neighbourhood) and the 16 separable
// cubic weights (wy[r]*wx[c]) ON THE CPU (byte-identical to the scalar forward)
// and uploads them; this kernel only does the memory-bound blend of the 16
// Depth-long source columns into the output column.
//   FCorners : 16 source linear pixel offsets per output pixel (stored as float,
//              exact), [outpix*16 + corner], each = (y*W + x) (all in-bounds:
//              bicubic clamps replicate the edge, so there is no masking).
//   FWeights : 16 blend weights per output pixel, [outpix*16 + corner].
//   FSrc     : source feature map, raw [(y*W + x)*Depth + d].
//   FDst     : output feature map, raw [outpix*Depth + d].
// One work-item per (outpix, d): global size = FNumOut * FDepth (dim 0).
__kernel void cai_bicubic_gather
(
  const int FNumOut,
  const int FDepth,
  __global const float* FCorners,
  __global const float* FWeights,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumOut * FDepth) return;
  const int outpix = g_id / FDepth;
  const int d      = g_id - outpix * FDepth;
  const int cbase  = outpix * 16;
  float acc = 0.0f;
  for (int c = 0; c < 16; c++)
  {
    const int corner = (int)FCorners[cbase + c];
    acc = mad(FWeights[cbase + c], FSrc[corner * FDepth + d], acc);
  }
  FDst[g_id] = acc;
}

// CAI Pixel Shuffle Scatter (depth-to-space backward)
// Coded by Claude (AI).
// Device backward for TNNetPixelShuffle. The forward shuffle is a bijection
// (a pure permutation: each output element copies exactly one source element),
// so the backward gradient scatter is collision-free: every source element
// receives exactly one output gradient. The host index map (output element ->
// source linear offset) is read in the OTHER direction. One work-item per
// OUTPUT element, no atomics needed.
//   FSrcIdx : source linear element offset per output element, [g_id], built
//             on the host by TNNetPixelShuffle.BackpropagateOpenCL.
//   FSrc    : output gradient, raw, [g_id].
//   FDst    : scattered source gradient, raw (zero-init by the host; this
//             permutation fully covers it with one write per element).
// One work-item per OUTPUT element: global size = FNumOut (dim 0).
__kernel void cai_pixel_shuffle_scatter
(
  const int FNumOut,
  __global const float* FSrcIdx,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumOut) return;
  FDst[(int)FSrcIdx[g_id]] = FSrc[g_id];
}

// CAI Bicubic Scatter (separable 4x4 weighted backward)
// Coded by Claude (AI).
// Device backward for TNNetBicubicUpsample, the transpose of cai_bicubic_gather.
// The forward reads a 4x4 clamped source neighbourhood per output pixel; the
// backward scatters each output pixel's gradient into those same 16 corners
// with the same wy[r]*wx[c] weights. Because border clamping makes several
// output pixels write the SAME source pixel, a naive per-output scatter would
// race; to match the codebase's atomic-free gather style we instead run ONE
// work-item per (SOURCE pixel, depth) and gather every output contribution that
// lands on it from a CPU-built CSR contribution table (offsets + flat
// (outpix,weight) entries, byte-identical weights to the scalar backward).
//   FRowOff  : CSR row offsets per source pixel, [srcpix] and [srcpix+1],
//              stored as float (exact). Length FNumSrc+1.
//   FOutIdx  : flat output-pixel index per CSR entry, [entry] (stored float).
//   FWeights : flat blend weight per CSR entry, [entry].
//   FSrc     : output gradient, raw [outpix*FDepth + d].
//   FDst     : scattered source gradient, raw [srcpix*FDepth + d].
// One work-item per (srcpix, d): global size = FNumSrc * FDepth (dim 0).
__kernel void cai_bicubic_scatter
(
  const int FNumSrc,
  const int FDepth,
  __global const float* FRowOff,
  __global const float* FOutIdx,
  __global const float* FWeights,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumSrc * FDepth) return;
  const int srcpix = g_id / FDepth;
  const int d      = g_id - srcpix * FDepth;
  const int e0     = (int)FRowOff[srcpix];
  const int e1     = (int)FRowOff[srcpix + 1];
  float acc = 0.0f;
  for (int e = e0; e < e1; e++)
  {
    const int outpix = (int)FOutIdx[e];
    acc = mad(FWeights[e], FSrc[outpix * FDepth + d], acc);
  }
  FDst[g_id] = acc;
}

// CAI Segment Norm (RMSNorm / LayerNorm forward)
// Coded by Claude (AI).
// Forward for every depth-axis norm layer: TNNetTokenRMSNorm / TNNetHeadRMSNorm
// / TNNetTokenLayerNorm (one segment per token or per token x head) and
// TNNetRMSNorm / TNNetLayerNorm (one segment = the whole sample). Segment g
// occupies FX[g*FSize .. g*FSize + FSize-1] and is normalized INDEPENDENTLY by
// work-group g, which reduces it cooperatively through local memory:
//   FUseMean == 0 (RMSNorm, no mean subtraction):
//     ms      = mean(x^2)
//     invStd  = 1/sqrt(ms + FEps)
//     y[i]    = FGain[i] * (x[i] * invStd)
//   FUseMean == 1 (LayerNorm, biased variance as in the CPU Compute()):
//     mean    = mean(x)
//     var     = mean((x-mean)^2)
//     invStd  = 1/sqrt(var + FEps)
//     y[i]    = FGain[i] * ((x[i]-mean) * invStd) + FBias[i]
// FGain/FBias are FSize long and shared by every segment (per channel for the
// token layers, per element for the whole-volume ones); FBias is not read when
// FUseMean == 0. FUseMean == 2 centers the variance but not the output:
// y[i] = FGain[i] * (x[i] * invStd) + FBias[i] (Restormer BiasFree).
// Launch one work-group per segment (global size = segments x
// local size) with a power-of-two local size, and pass FScratch as
// get_local_size(0) floats of __local memory. The tree reduction differs from
// the CPU's 8-wide AVX accumulation order only by float rounding (parity well
// under 1e-4).
__kernel void cai_volume_norm
(
  const int FSize,
  const int FUseMean,
  const float FEps,
  __global const float* FGain,
  __global const float* FBias,
  __global const float* FX,
  __global float* FY,
  __local float* FScratch
)
{
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  const size_t base = (size_t)get_group_id(0) * (size_t)FSize;
  __global const float* X = FX + base;
  __global float* Y = FY + base;
  int s;

  // ---- mean (LayerNorm only); RMSNorm leaves mean = 0 ----
  float mean = 0.0f;
  if (FUseMean != 0)
  {
    float partial = 0.0f;
    for (int i = lid; i < FSize; i += lsize) partial += X[i];
    FScratch[lid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (s = lsize >> 1; s > 0; s >>= 1)
    {
      if (lid < s) FScratch[lid] += FScratch[lid + s];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    mean = FScratch[0] / (float)FSize;
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // ---- sum of (centered) squares ----
  float ss = 0.0f;
  for (int i = lid; i < FSize; i += lsize)
  {
    const float v = X[i] - mean;
    ss = mad(v, v, ss);
  }
  FScratch[lid] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s) FScratch[lid] += FScratch[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float invStd = 1.0f / sqrt(FScratch[0] / (float)FSize + FEps);
  const float outCenter = (FUseMean == 2) ? 0.0f : mean;

  // ---- apply gain/bias in parallel ----
  for (int i = lid; i < FSize; i += lsize)
  {
    const float xhat = (X[i] - outCenter) * invStd;
    if (FUseMean != 0)
      Y[i] = mad(FGain[i], xhat, FBias[i]);
    else
      Y[i] = FGain[i] * xhat;
  }
}

// Per-depth-column L2 normalization forward (TNNetL2Normalize axis-0 / PixelNorm
// per-position mode, and TNNetPixelNorm). For each position p of FNumPositions
// (= SizeX*SizeY), the FDepth contiguous channels at base = p*FDepth are scaled
// to unit (or 1/sqrt(mean)) L2 norm over the depth axis -- NO mean subtraction,
// NO gain/bias:
//   ss     = sum_c x[c]^2
//   invN   = 1 / sqrt(ss * FInvScale + FEps)
//   y[c]   = x[c] * invN
// FInvScale selects the variant: 1.0 = plain L2 (TNNetL2Normalize, invN =
// rsqrt(sum + eps)); 1/FDepth = RMS-style (TNNetPixelNorm, invN =
// rsqrt(mean(x^2) + eps)). One work-item per POSITION: global size =
// FNumPositions (dim 0). Keeping the whole per-position reduction in one
// work-item matches the scalar/AVX depth-sum order (parity well under 1e-4).
// Forward-only; training stays on the CPU.
__kernel void cai_l2norm_perdepth
(
  const int FNumPositions,
  const int FDepth,
  const float FInvScale,
  const float FEps,
  __global const float* FX,
  __global float* FY
)
{
  const int p = get_global_id(0);
  if (p >= FNumPositions) return;
  const int base = p * FDepth;
  float ss = 0.0f;
  for (int c = 0; c < FDepth; c++)
  {
    const float v = FX[base + c];
    ss = mad(v, v, ss);
  }
  const float invN = 1.0f / sqrt(ss * FInvScale + FEps);
  for (int c = 0; c < FDepth; c++)
    FY[base + c] = FX[base + c] * invN;
}

// Shared GLU-family gated feed-forward activation. The input tensor is laid out
// as FNumTokens rows of (2*FHalfDepth) contiguous channels; each row splits into
// two contiguous depth-halves A = [0 .. FHalfDepth) and B = [FHalfDepth ..
// 2*FHalfDepth). The output is A * act(B) where act is selected by FActFlag:
//   0 = sigmoid     -> GLU       (A * sigmoid(B))
//   1 = swish       -> SwiGLU    (A * B * sigmoid(B))
//   2 = gelu-tanh   -> GEGLU     (A * B * 0.5*(1+tanh(sqrt(2/pi)*(B+0.044715*B^3))))
//   3 = gelu-erf    -> GEGLUErf  (A * B * 0.5*(1+erf(B/sqrt(2))))
//   4 = relu on A   -> ReGLU     (ReLU(A) * B - the one flag that gates A)
//   5 = relu^2      -> ReGLUSquared (A * ReLU(B)^2)
//   6 = tanh        -> TanhGLU   (A * tanh(B))
// One work-item per (token, output-channel). Forward-only; the formulas are the
// exact analytic forms used by the scalar CPU Compute() so parity is < 1e-4.
// The sigmoid and tanh here are cai_activation's stable forms, not the direct
// ones: PoCL runs kernels on the host CPU, where the host process leaves
// floating-point exceptions unmasked, so an exp that overflows inside the
// library kills the process instead of saturating. Coded by Claude (AI).
__kernel void cai_glu_gate
(
  const int FNumTokens,
  const int FHalfDepth,
  const int FActFlag,
  __global const float* FX,
  __global float* FY
)
{
  const int gid = get_global_id(0);
  const int total = FNumTokens * FHalfDepth;
  if (gid >= total) return;
  const int t = gid / FHalfDepth;
  const int d = gid - t * FHalfDepth;
  const int inBase = t * (2 * FHalfDepth);
  const float a = FX[inBase + d];
  const float b = FX[inBase + FHalfDepth + d];
  float gated;
  if (FActFlag <= 1)            // GLU: sigmoid(B) / SwiGLU: swish(B) = B*sigmoid(B)
  {
    const float sig = cai_fused_act(b, 2);
    if (FActFlag == 0) gated = sig; else gated = b * sig;
  }
  else if (FActFlag == 2)       // GEGLU: gelu_tanh(B)
    gated = cai_fused_act(b, 5);
  else if (FActFlag == 3)       // GEGLUErf: gelu_erf(B)
  {
    const float INV_SQRT_2 = 0.7071067811865476f;
    gated = b * 0.5f * (1.0f + cai_erf(b * INV_SQRT_2));
  }
  else if (FActFlag == 4)       // ReGLU: the gate is on A, so ReLU(A) * B
  {
    FY[gid] = ((a > 0.0f) ? a : 0.0f) * b;
    return;
  }
  else if (FActFlag == 5)       // ReGLUSquared: ReLU(B)^2
  {
    const float r = clamp(b, 0.0f, CAI_SQRT_FLT_MAX);
    gated = r * r;
  }
  else                          // TanhGLU: tanh(B), cai_tanh's clamped form
    gated = cai_tanh(b);
  FY[gid] = a * gated;
}

// Group / Instance normalization forward (TNNetGroupNorm, and its Groups=Depth
// limit TNNetInstanceNorm). A single sample's volume is laid out depth-axis
// contiguous: position p = x*FSizeY + y holds its FDepth channels at
// FX[p*FDepth ..]. The Depth channels are partitioned into FGroups contiguous
// groups of FChannelsPerGroup = FDepth/FGroups channels; group g owns channels
// [g*FChannelsPerGroup .. +FChannelsPerGroup). Each group is normalized to zero
// mean / unit variance over its (FSizeX * FSizeY * FChannelsPerGroup) elements
// (biased variance), then an affine gamma/beta is applied. FAffineMode selects
// the gamma/beta layout:
//   0 = per-channel : FGain/FBias are FDepth long, indexed by absolute channel c
//   1 = per-element : FGain/FBias are FSizeX*FSizeY*FDepth long, indexed by the
//                     full element offset (legacy affine)
// One work-group per GROUP (global size = FGroups x local size) with a
// power-of-two local size; it reduces the group cooperatively through FScratch
// (get_local_size(0) floats of __local memory), as cai_volume_norm does. For
// instance norm the group is one channel strided by FDepth over the positions.
// Forward-only; training stays on CPU.
__kernel void cai_group_norm
(
  const int FSizeX,
  const int FSizeY,
  const int FDepth,
  const int FGroups,
  const int FChannelsPerGroup,
  const int FAffineMode,
  const float FEps,
  __global const float* FGain,
  __global const float* FBias,
  __global const float* FX,
  __global float* FY,
  __local float* FScratch
)
{
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  const int dStart = get_group_id(0) * FChannelsPerGroup;
  const int groupSize = FSizeX * FSizeY * FChannelsPerGroup;
  int s;
  // ---- mean ----
  float partial = 0.0f;
  for (int j = lid; j < groupSize; j += lsize)
  {
    const int p = j / FChannelsPerGroup;
    partial += FX[p * FDepth + dStart + (j - p * FChannelsPerGroup)];
  }
  FScratch[lid] = partial;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s) FScratch[lid] += FScratch[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float mean = FScratch[0] / (float)groupSize;
  barrier(CLK_LOCAL_MEM_FENCE);
  // ---- variance = mean( (x-mean)^2 ) ----
  float ss = 0.0f;
  for (int j = lid; j < groupSize; j += lsize)
  {
    const int p = j / FChannelsPerGroup;
    const float v = FX[p * FDepth + dStart + (j - p * FChannelsPerGroup)] - mean;
    ss = mad(v, v, ss);
  }
  FScratch[lid] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s) FScratch[lid] += FScratch[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float invStd = 1.0f / sqrt(FScratch[0] / (float)groupSize + FEps);
  // ---- normalize, then the learnable scale (gamma) and bias (beta) ----
  for (int j = lid; j < groupSize; j += lsize)
  {
    const int p = j / FChannelsPerGroup;
    const int c = dStart + (j - p * FChannelsPerGroup);
    const int idx = p * FDepth + c;
    const float xhat = (FX[idx] - mean) * invStd;
    const int wIdx = (FAffineMode == 0) ? c : idx;
    FY[idx] = mad(FGain[wIdx], xhat, FBias[wIdx]);
  }
}

// Per-slice channel sums of one depth-contiguous volume: work-item (c, slice)
// writes FPartial[slice * FDepth + c] = sum of x[p,c] (FSquare = 0) or of
// x[p,c]^2 (FSquare = 1) over the positions [slice * FPositionsPerSlice,
// +FPositionsPerSlice) clipped to FNumPositions. Launch (FDepth, slice count);
// adjacent c read adjacent floats.
__kernel void cai_channel_sums_partial
(
  const int FNumPositions,
  const int FDepth,
  const int FPositionsPerSlice,
  const int FSquare,
  __global const float* FX,
  __global float* FPartial
)
{
  const int c = get_global_id(0);
  const int slice = get_global_id(1);
  if (c >= FDepth) return;
  const int firstPos = slice * FPositionsPerSlice;
  const int lastPos = min(firstPos + FPositionsPerSlice, FNumPositions);
  float ss = 0.0f;
  for (int p = firstPos; p < lastPos; p++)
  {
    const float v = FX[p * FDepth + c];
    ss = mad(v, FSquare ? v : 1.0f, ss);
  }
  FPartial[slice * FDepth + c] = ss;
}

// Global Response Normalization table (TNNetGRN forward, ConvNeXt-V2). From the
// FNumSlices x FDepth partial sums of squares of cai_channel_sums_partial
// it writes the cai_activation ChannelAffine table (opcode 46), 2*FDepth long:
//   Gx[c]          = sqrt(sum_p x[p,c]^2 + FEps)
//   FTable[c]      = 1 + gamma[c] * Gx[c] / mean_c(Gx)
//   FTable[D + c]  = beta[c]
// so cai_activation then computes y = x * FTable[c] + FTable[D + c]. FWeights is
// gamma|beta packed (2*FDepth). ONE work-group (a power-of-two local size, with
// FScratch = get_local_size(0) floats of __local memory): lane l owns channels
// l, l+lsize, ..., so adjacent lanes read adjacent addresses. Gx >= sqrt(FEps) >
// 0, so the channel mean is never zero. Forward-only.
__kernel void cai_grn_table
(
  const int FNumSlices,
  const int FDepth,
  const float FEps,
  __global const float* FWeights,
  __global const float* FPartial,
  __global float* FTable,
  __local float* FScratch
)
{
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  int s;
  float gxSum = 0.0f;
  for (int c = lid; c < FDepth; c += lsize)
  {
    float ss = 0.0f;
    for (int slice = 0; slice < FNumSlices; slice++)
      ss += FPartial[slice * FDepth + c];
    const float gx = sqrt(ss + FEps);
    FTable[c] = gx;
    gxSum += gx;
  }
  FScratch[lid] = gxSum;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s) FScratch[lid] += FScratch[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float invMean = (float)FDepth / FScratch[0];
  // Each lane rewrites only the Gx entries it wrote above.
  for (int c = lid; c < FDepth; c += lsize)
  {
    FTable[c] = mad(FWeights[c], FTable[c] * invMean, 1.0f);
    FTable[FDepth + c] = FWeights[FDepth + c];
  }
}

// Meta-ACON beta table (TNNetMetaAconC forward). FWeights is p1|p2|gamma|delta
// packed (4*FDepth); FTable gets p1|p2|beta (3*FDepth) for cai_activation's
// AconC opcode 52, with
//   beta[c] = sigmoid(gamma[c] * mean_p(x[p,c]) + delta[c])
// with the channel sums from the FNumSlices x FDepth partials of
// cai_channel_sums_partial. One work-item per channel. Forward-only.
__kernel void cai_meta_acon_table
(
  const int FNumSlices,
  const int FDepth,
  const float FInvNumPositions,
  __global const float* FWeights,
  __global const float* FPartial,
  __global float* FTable
)
{
  const int c = get_global_id(0);
  if (c >= FDepth) return;
  float ChannelSum = 0.0f;
  for (int slice = 0; slice < FNumSlices; slice++)
    ChannelSum += FPartial[slice * FDepth + c];
  const float BetaInput = mad(FWeights[2 * FDepth + c],
    ChannelSum * FInvNumPositions, FWeights[3 * FDepth + c]);
  FTable[c] = FWeights[c];
  FTable[FDepth + c] = FWeights[FDepth + c];
  FTable[2 * FDepth + c] = cai_fused_act(BetaInput, 2);
}

// Attentive statistics pooling (TNNetAttentiveStatsPooling forward, ECAPA-TDNN).
// FH (features) and FE (attention logits) are (FSeqLen, 1, FChannels) volumes,
// element [t, c] at t*FChannels + c. Per channel c, with a = softmax_t(FE[., c]):
//   FY[c]             = mu    = sum_t a[t] * h[t]
//   FY[FChannels + c] = sigma = sqrt(max(sum_t a[t] * h[t]^2 - mu^2, 0) + FEps)
// One work-group per channel (a power-of-two local size, FScratch = 3 *
// get_local_size(0) floats of __local memory): lanes stride over time, then a
// tree reduction combines the max, the exp sum and the two weighted sums.
// Forward-only. Coded by Claude (AI).
__kernel void cai_attentive_stats_pooling
(
  const int FSeqLen,
  const int FChannels,
  const float FEps,
  __global const float* FH,
  __global const float* FE,
  __global float* FY,
  __local float* FScratch
)
{
  const int c = get_group_id(0);
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  __local float* SumH = FScratch + lsize;
  __local float* SumHH = SumH + lsize;
  int s;
  float maxe = -1e30f;
  for (int t = lid; t < FSeqLen; t += lsize) maxe = fmax(maxe, FE[t * FChannels + c]);
  FScratch[lid] = maxe;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s) FScratch[lid] = fmax(FScratch[lid], FScratch[lid + s]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  maxe = FScratch[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  float sumExp = 0.0f;
  float sumH = 0.0f;
  float sumHH = 0.0f;
  for (int t = lid; t < FSeqLen; t += lsize)
  {
    const int idx = t * FChannels + c;
    // The max shift keeps the argument <= 0; the floor keeps PoCL's exp from trapping.
    const float e = cai_exp_floored(fmin(FE[idx] - maxe, 0.0f));
    const float h = FH[idx];
    const float eh = e * h;
    sumExp += e;
    sumH += eh;
    sumHH = mad(eh, h, sumHH);
  }
  FScratch[lid] = sumExp;
  SumH[lid] = sumH;
  SumHH[lid] = sumHH;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s)
    {
      FScratch[lid] += FScratch[lid + s];
      SumH[lid] += SumH[lid + s];
      SumHH[lid] += SumHH[lid + s];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0)
  {
    // No fused multiply-add: m2 - mu^2 rounds both terms like the host, so a
    // single frame gives a variance of exactly 0.
    #pragma OPENCL FP_CONTRACT OFF
    // The max element contributes exp(0) = 1, so the fallback mirrors a host guard only.
    const float inv = 1.0f / ((FScratch[0] > 0.0f) ? FScratch[0] : 1.0f);
    const float mu = SumH[0] * inv;
    const float variance = fmax(SumHH[0] * inv - mu * mu, 0.0f);
    FY[c] = mu;
    FY[FChannels + c] = sqrt(variance + FEps);
  }
}

// RoIAlign forward (TNNetRoIAlign, torchvision aligned=True). One work-item per
// output (px,py,d) cell: the mean of FRatioX*FRatioY bilinear samples at the bin
// sub-centers; out-of-bounds corners add 0. Raw layouts [(y*W + x)*Depth + d].
// The host passes the box geometry (TNNetRoIAlign.SamplingGeometry).
// Coded by Claude (AI).
__kernel void cai_roi_align
(
  const int FInW,
  const int FInH,
  const int FDepth,
  const int FPooledW,
  const int FPooledH,
  const int FRatioX,
  const int FRatioY,
  const float FRoiStartX,
  const float FRoiStartY,
  const float FBinW,
  const float FBinH,
  const float FCountInv,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FPooledW * FPooledH * FDepth) return;
  const int cell = g_id / FDepth;
  const int d = g_id - cell * FDepth;
  const int py = cell / FPooledW;
  const int px = cell - py * FPooledW;
  float acc = 0.0f;
  for (int iy = 0; iy < FRatioY; iy++)
  {
    const float sy = FRoiStartY + py * FBinH + (iy + 0.5f) * FBinH / FRatioY;
    const int y0 = cai_lower_pixel(sy);
    const int y1 = y0 + 1;
    const float fy = sy - (float)y0;
    // As unsigned, a negative pixel is past every size.
    const int InY0 = (uint)y0 < (uint)FInH;
    const int InY1 = (uint)y1 < (uint)FInH;
    for (int ix = 0; ix < FRatioX; ix++)
    {
      const float sx = FRoiStartX + px * FBinW + (ix + 0.5f) * FBinW / FRatioX;
      const int x0 = cai_lower_pixel(sx);
      const int x1 = x0 + 1;
      const float fx = sx - (float)x0;
      const int InX0 = (uint)x0 < (uint)FInW;
      const int InX1 = (uint)x1 < (uint)FInW;
      float v = 0.0f;
      if (InX0 && InY0) v += (1.0f - fx) * (1.0f - fy) * FSrc[(y0 * FInW + x0) * FDepth + d];
      if (InX1 && InY0) v += fx * (1.0f - fy) * FSrc[(y0 * FInW + x1) * FDepth + d];
      if (InX0 && InY1) v += (1.0f - fx) * fy * FSrc[(y1 * FInW + x0) * FDepth + d];
      if (InX1 && InY1) v += fx * fy * FSrc[(y1 * FInW + x1) * FDepth + d];
      acc += v;
    }
  }
  FDst[g_id] = acc * FCountInv;
}

// Transposed channel attention (TNNetTransposedChannelAttention, Restormer MDTA).
// X is FNumPositions x 3*FC, [q|k|v] head-major. One work-group per dot product
// over the positions: group g < FC*FCh is q[r].k[FC + h*FCh + j] with
// g = r*FCh + j, h = r / FCh; group FC*FCh + s is the sum of squares of q|k
// channel s (s < 2*FC). FScratch holds get_local_size(0) floats (a power of two).
// Coded by Claude (AI).
__kernel void cai_transposed_attn_dots
(
  const int FNumPositions,
  const int FC,
  const int FCh,
  __global const float* FX,
  __global float* FDots,
  __local float* FScratch
)
{
  const int g = get_group_id(0);
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  const int GramCount = FC * FCh;
  const int IsGram = g < GramCount;
  const int Row = g / FCh;
  const int Col = g - Row * FCh;
  const int Head = Row / FCh;
  const int SquareChannel = g - GramCount;
  const int ChannelA = IsGram ? Row : SquareChannel;
  const int ChannelB = IsGram ? (FC + Head * FCh + Col) : SquareChannel;
  const int Stride = 3 * FC;
  int s;
  float acc = 0.0f;
  for (int p = lid; p < FNumPositions; p += lsize)
    acc = mad(FX[p * Stride + ChannelA], FX[p * Stride + ChannelB], acc);
  FScratch[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s) FScratch[lid] += FScratch[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0) FDots[g] = FScratch[0];
}

// One work-item per q row r (head h = r / FCh): FAttn[r*FCh + j] =
// softmax_j(t[h] * G[r,j] / (max(|q_r|, eps) * max(|k_j|, eps))), G and the
// squared norms read from cai_transposed_attn_dots. The sums of squares are
// >= 0 and the exp arguments <= 0, so no branch can trap. Coded by Claude (AI).
__kernel void cai_transposed_attn_softmax
(
  const int FC,
  const int FCh,
  const float FEps,
  __global const float* FTemperature,
  __global const float* FDots,
  __global float* FAttn
)
{
  const int Row = get_global_id(0);
  if (Row >= FC) return;
  const int Head = Row / FCh;
  const int SquareBase = FC * FCh;
  const int KeySquareBase = SquareBase + FC + Head * FCh;
  const int RowBase = Row * FCh;
  const float RowScale = FTemperature[Head] / fmax(sqrt(FDots[SquareBase + Row]), FEps);
  float MaxLogit = -FLT_MAX;
  float SumExp = 0.0f;
  int j;
  for (j = 0; j < FCh; j++)
  {
    const float Logit = FDots[RowBase + j] * RowScale /
      fmax(sqrt(FDots[KeySquareBase + j]), FEps);
    FAttn[RowBase + j] = Logit;
    MaxLogit = fmax(MaxLogit, Logit);
  }
  for (j = 0; j < FCh; j++)
  {
    const float E = exp(FAttn[RowBase + j] - MaxLogit);
    FAttn[RowBase + j] = E;
    SumExp += E;
  }
  const float InvSum = 1.0f / SumExp;
  for (j = 0; j < FCh; j++) FAttn[RowBase + j] *= InvSum;
}

// One work-item per output (p, c), h = c / FCh:
// FY[p*FC + c] = sum_j FAttn[c*FCh + j] * v[p, h*FCh + j], v at depth 2*FC of X.
// Coded by Claude (AI).
__kernel void cai_transposed_attn_apply
(
  const int FNumPositions,
  const int FC,
  const int FCh,
  __global const float* FAttn,
  __global const float* FX,
  __global float* FY
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumPositions * FC) return;
  const int p = g_id / FC;
  const int c = g_id - p * FC;
  const int Head = c / FCh;
  const int ValueBase = p * 3 * FC + 2 * FC + Head * FCh;
  const int RowBase = c * FCh;
  float acc = 0.0f;
  for (int j = 0; j < FCh; j++)
    acc = mad(FAttn[RowBase + j], FX[ValueBase + j], acc);
  FY[g_id] = acc;
}

// Local response normalization forward (TNNetLocalResponseNorm2D / Depth). One
// work-item per (x,y,d): Dst = Src / (1 + FScale * sum Src^2)^FBeta, the sum over
// the clamped box of half-widths FHalfX/FHalfY/FHalfD. The base is >= 1, so pow
// sees no negative or zero argument. Raw layout [(y*W + x)*Depth + d].
// Coded by Claude (AI).
__kernel void cai_local_response_norm
(
  const int FSizeX,
  const int FSizeY,
  const int FDepth,
  const int FHalfX,
  const int FHalfY,
  const int FHalfD,
  const float FScale,
  const float FBeta,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FSizeX * FSizeY * FDepth) return;
  const int cell = g_id / FDepth;
  const int d = g_id - cell * FDepth;
  const int y = cell / FSizeX;
  const int x = cell - y * FSizeX;
  const int MinX = max(x - FHalfX, 0);
  const int MaxX = min(x + FHalfX, FSizeX - 1);
  const int MinY = max(y - FHalfY, 0);
  const int MaxY = min(y + FHalfY, FSizeY - 1);
  const int MinD = max(d - FHalfD, 0);
  const int MaxD = min(d + FHalfD, FDepth - 1);
  float SumSq = 0.0f;
  for (int iy = MinY; iy <= MaxY; iy++)
  {
    for (int ix = MinX; ix <= MaxX; ix++)
    {
      const int Base = (iy * FSizeX + ix) * FDepth;
      for (int id = MinD; id <= MaxD; id++)
      {
        const float v = FSrc[Base + id];
        SumSq += v * v;
      }
    }
  }
  FDst[g_id] = FSrc[g_id] / pow(1.0f + FScale * SumSq, FBeta);
}

// FreeU skip filter forward (TNNetFreeUFourierFilter, diffusers fourier_filter
// with threshold 1). One work-item per channel d: the cosine/sine sums of the
// DC, (-1,0), (0,-1) and (-1,-1) bins, times FGain = (s - 1) / (H * W), are
// added back on the same basis. A side of 1 has no -1 bin (mask, no branch).
// Raw layout [(y*W + x)*Depth + d]. Coded by Claude (AI).
__kernel void cai_freeu_fourier_filter
(
  const int FSizeX,
  const int FSizeY,
  const int FDepth,
  const float FGain,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int d = get_global_id(0);
  if (d >= FDepth) return;
  const float RowMask = (FSizeY >= 2) ? 1.0f : 0.0f;
  const float ColMask = (FSizeX >= 2) ? 1.0f : 0.0f;
  const float RowStep = 6.283185307179586f / (float)FSizeY;
  const float ColStep = 6.283185307179586f / (float)FSizeX;
  float SumDC = 0.0f;
  float SumRowCos = 0.0f, SumRowSin = 0.0f;
  float SumColCos = 0.0f, SumColSin = 0.0f;
  float SumDiagCos = 0.0f, SumDiagSin = 0.0f;
  int Offset = d;
  for (int y = 0; y < FSizeY; y++)
  {
    float RowCos;
    const float RowSin = sincos(RowStep * (float)y, &RowCos);
    for (int x = 0; x < FSizeX; x++)
    {
      float ColCos;
      const float ColSin = sincos(ColStep * (float)x, &ColCos);
      const float v = FSrc[Offset];
      SumDC += v;
      SumRowCos = mad(v, RowCos, SumRowCos);
      SumRowSin = mad(v, RowSin, SumRowSin);
      SumColCos = mad(v, ColCos, SumColCos);
      SumColSin = mad(v, ColSin, SumColSin);
      SumDiagCos = mad(v, RowCos * ColCos - RowSin * ColSin, SumDiagCos);
      SumDiagSin = mad(v, RowSin * ColCos + RowCos * ColSin, SumDiagSin);
      Offset += FDepth;
    }
  }
  const float RowGain = FGain * RowMask;
  const float ColGain = FGain * ColMask;
  const float DiagGain = RowGain * ColMask;
  SumDC *= FGain;
  SumRowCos *= RowGain;
  SumRowSin *= RowGain;
  SumColCos *= ColGain;
  SumColSin *= ColGain;
  SumDiagCos *= DiagGain;
  SumDiagSin *= DiagGain;
  Offset = d;
  for (int y = 0; y < FSizeY; y++)
  {
    float RowCos;
    const float RowSin = sincos(RowStep * (float)y, &RowCos);
    for (int x = 0; x < FSizeX; x++)
    {
      float ColCos;
      const float ColSin = sincos(ColStep * (float)x, &ColCos);
      float Low = SumDC;
      Low = mad(SumRowCos, RowCos, Low);
      Low = mad(SumRowSin, RowSin, Low);
      Low = mad(SumColCos, ColCos, Low);
      Low = mad(SumColSin, ColSin, Low);
      Low = mad(SumDiagCos, RowCos * ColCos - RowSin * ColSin, Low);
      Low = mad(SumDiagSin, RowSin * ColCos + RowCos * ColSin, Low);
      FDst[Offset] = FSrc[Offset] + Low;
      Offset += FDepth;
    }
  }
}

// TNNetConvGRUCell reset step: FDst = [r*h ; x] per pixel, where h|x is the cell
// input FSrc (FHiddenC + FInputC channels) and r is the second half of the fused
// z|r gate map FGates (2*FHiddenC channels per pixel). One work-item per output float.
// Coded by Claude (AI).
__kernel void cai_conv_gru_reset_input
(
  const int FPixelCount,
  const int FHiddenC,
  const int FInputC,
  __global const float* FGates,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  const int InDepth = FHiddenC + FInputC;
  if (g_id >= FPixelCount * InDepth) return;
  const int pixel = g_id / InDepth;
  const int c = g_id - pixel * InDepth;
  float v = FSrc[g_id];
  if (c < FHiddenC) v = FGates[pixel * 2 * FHiddenC + FHiddenC + c] * v;
  FDst[g_id] = v;
}

// TNNetConvGRUCell blend: FDst = (1 - z) * h + z * q, with z the first half of the
// fused z|r gate map FGates, h the first FHiddenC channels of FSrc and q the
// candidate map FCandidate (already tanh'd). One work-item per output float.
// Coded by Claude (AI).
__kernel void cai_conv_gru_blend
(
  const int FPixelCount,
  const int FHiddenC,
  const int FInputC,
  __global const float* FGates,
  __global const float* FSrc,
  __global const float* FCandidate,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FPixelCount * FHiddenC) return;
  const int pixel = g_id / FHiddenC;
  const int c = g_id - pixel * FHiddenC;
  const float z = FGates[pixel * 2 * FHiddenC + c];
  const float h = FSrc[pixel * (FHiddenC + FInputC) + c];
  FDst[g_id] = (1.0f - z) * h + z * FCandidate[g_id];
}

// Windowed 2-D pooling forward (TNNetMaxPool / TNNetMaxPoolPortable / TNNetAvgPool).
// The input volume is laid out depth-axis contiguous in the TVolume convention:
// element (x,y,d) lives at FX[((FInW * y) + x) * FDepth + d], with row stride
// FInW*FDepth and x stride FDepth. FInW/FInH are the UNPADDED input sizes; the
// input is read as if surrounded by FPadding zero cells, the host CopyPadding
// convention. One work-item per OUTPUT (x,y,d) cell: in padded coordinates it
// reduces the window
//   px in [ox*FStride .. min(ox*FStride + FPoolSize - 1, FInW + 2*FPadding - 1)]
//   py in [oy*FStride .. min(oy*FStride + FPoolSize - 1, FInH + 2*FPadding - 1)]
// (window edges are clipped to the padded input, exactly like the scalar loops).
// FReduce selects the reduction:
//   0 = MAX  : maximum over the (clipped) window cells; a window that reaches
//              into the padding also sees its zero cells.
//   1 = AVG  : sum over the window divided by FDivisor (TNNetAvgPool divides by
//              the FULL FPoolSize*FPoolSize, NOT the clipped cell count; the host
//              passes FStride = FPoolSize and FDivisor = FPoolSize*FPoolSize).
// Global size = FOutW * FOutH * FDepth (dim 0). Forward-only; training stays on CPU.
__kernel void cai_pool2d
(
  const int FInW,
  const int FInH,
  const int FDepth,
  const int FOutW,
  const int FOutH,
  const int FPoolSize,
  const int FStride,
  const int FReduce,
  const float FDivisor,
  __global const float* FX,
  __global float* FY,
  const int FPadding
)
{
  const int gid = get_global_id(0);
  const int total = FOutW * FOutH * FDepth;
  if (gid >= total) return;
  // Decode the output (ox, oy, d) from the flat work-item id (depth-contiguous).
  const int d  = gid % FDepth;
  const int t  = gid / FDepth;
  const int ox = t % FOutW;
  const int oy = t / FOutW;

  // Window bounds in unpadded coordinates, clipped to the padded extent first.
  int ix0 = ox * FStride - FPadding;
  int iy0 = oy * FStride - FPadding;
  int ixMax = ix0 + FPoolSize - 1; if (ixMax > FInW - 1 + FPadding) ixMax = FInW - 1 + FPadding;
  int iyMax = iy0 + FPoolSize - 1; if (iyMax > FInH - 1 + FPadding) iyMax = FInH - 1 + FPadding;
  // The padding cells are zeros: they join the reduction once, through its
  // starting value, and the loops below visit only the real cells.
  const int touchesPadding = (ix0 < 0) || (iy0 < 0) || (ixMax > FInW - 1) || (iyMax > FInH - 1);
  if (ix0 < 0) ix0 = 0;
  if (iy0 < 0) iy0 = 0;
  if (ixMax > FInW - 1) ixMax = FInW - 1;
  if (iyMax > FInH - 1) iyMax = FInH - 1;

  const int rowStride = FInW * FDepth;
  if (FReduce == 0)
  {
    float m = touchesPadding ? 0.0f : -1e30f;
    for (int iy = iy0; iy <= iyMax; iy++)
    {
      const int rowBase = iy * rowStride + d;
      for (int ix = ix0; ix <= ixMax; ix++)
      {
        const float v = FX[rowBase + ix * FDepth];
        if (v > m) m = v;
      }
    }
    FY[gid] = m;
  }
  else
  {
    float s = 0.0f;
    for (int iy = iy0; iy <= iyMax; iy++)
    {
      const int rowBase = iy * rowStride + d;
      for (int ix = ix0; ix <= ixMax; ix++)
        s += FX[rowBase + ix * FDepth];
    }
    FY[gid] = s / FDivisor;
  }
}

// One pass of the separable TNNetBoxFilter (zero padding, fixed divisor): each
// output cell sums its clipped (2r+1)-tap window along ONE axis and scales it.
// The axis is given by its element stride and length in the depth-contiguous
// volume: rows FAxisStride = Depth, FAxisLength = SizeX; columns FAxisStride =
// SizeX*Depth, FAxisLength = SizeY. A direct sum (not a running sum) keeps every
// work-item independent and free of float drift: 2(2r+1) taps per output for
// the two passes against (2r+1)^2 for one 2-D window. Global size = FTotal.
__kernel void cai_box_filter_pass
(
  const int FTotal,
  const int FAxisStride,
  const int FAxisLength,
  const int FRadius,
  const float FScale,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int gid = get_global_id(0);
  if (gid >= FTotal) return;
  const int pos = (gid / FAxisStride) % FAxisLength;
  int firstTap = pos - FRadius;
  if (firstTap < 0) firstTap = 0;
  int lastTap = pos + FRadius;
  if (lastTap > FAxisLength - 1) lastTap = FAxisLength - 1;
  const int lineBase = gid - pos * FAxisStride;
  float s = 0.0f;
  for (int tap = firstTap; tap <= lastTap; tap++)
    s += FSrc[lineBase + tap * FAxisStride];
  FDst[gid] = s * FScale;
}

// Token-gather embedding forward (TNNetEmbedding). The weight table FW is laid out
// row-per-token, depth-contiguous (row t, embedding index e at FW[t*FEmbeddingSize + e]),
// exactly FNeurons[0].Weights in the TVolume convention. FTokenRows holds one resolved
// source row per output token: FTokenRows[c] = the vocab row to copy into output token c,
// or -1 to leave that output token zero (the scalar path's zero-padding case -- token 0
// when EncodeZero is false). One work-item per (output token, depth) pair copies a single
// scalar:
//   FY[c*FEmbeddingSize + e] = (FTokenRows[c] < 0) ? 0 : FW[FTokenRows[c]*FEmbeddingSize + e]
// Global size = FNumTokens * FEmbeddingSize (dim 0). Forward-only; training stays on CPU.
__kernel void cai_embedding_gather
(
  const int FNumTokens,
  const int FEmbeddingSize,
  __global const int* FTokenRows,
  __global const float* FW,
  __global float* FY
)
{
  const int gid = get_global_id(0);
  const int total = FNumTokens * FEmbeddingSize;
  if (gid >= total) return;
  const int e = gid % FEmbeddingSize;
  const int c = gid / FEmbeddingSize;
  const int row = FTokenRows[c];
  if (row < 0)
    FY[gid] = 0.0f;
  else
    FY[gid] = FW[row * FEmbeddingSize + e];
}

// Int8 twin of cai_embedding_gather (TNNetEmbedding under --int8). FCodes holds
// the same row-major table as FW above with one symmetric int8 code per element,
// and FScales one FP32 scale per vocab row: the dequantized value of element e of
// row t is FCodes[t*FEmbeddingSize + e] * FScales[t], exactly what the host
// TNNetVolumeQuant8.DequantizeRowTo computes. Argument order keeps the FP32
// prefix (FScales last, as cai_moe_expert_down_int8 does) so one host call site
// serves both entry points. Coded by Claude (AI).
__kernel void cai_embedding_gather_int8
(
  const int FNumTokens,
  const int FEmbeddingSize,
  __global const int* FTokenRows,
  __global const char* FCodes,
  __global float* FY,
  __global const float* FScales
)
{
  const int gid = get_global_id(0);
  const int total = FNumTokens * FEmbeddingSize;
  if (gid >= total) return;
  const int e = gid % FEmbeddingSize;
  const int c = gid / FEmbeddingSize;
  const int row = FTokenRows[c];
  if (row < 0)
    FY[gid] = 0.0f;
  else
    FY[gid] = convert_float(FCodes[row * FEmbeddingSize + e]) * FScales[row];
}

// cai_embedding_gather plus the positional table FPos (TNNetTokenAndPositional-
// Embedding), shaped like FY: a zero-padding token (row < 0) gets neither table.
// Coded by Claude (AI).
__kernel void cai_embedding_gather_pos
(
  const int FNumTokens,
  const int FEmbeddingSize,
  __global const int* FTokenRows,
  __global const float* FW,
  __global float* FY,
  __global const float* FPos
)
{
  const int gid = get_global_id(0);
  const int total = FNumTokens * FEmbeddingSize;
  if (gid >= total) return;
  const int e = gid % FEmbeddingSize;
  const int c = gid / FEmbeddingSize;
  const int row = FTokenRows[c];
  if (row < 0)
    FY[gid] = 0.0f;
  else
    FY[gid] = FW[row * FEmbeddingSize + e] + FPos[gid];
}

// Int8 twin of cai_embedding_gather_pos; FScales then FPos close the argument
// list. Coded by Claude (AI).
__kernel void cai_embedding_gather_int8_pos
(
  const int FNumTokens,
  const int FEmbeddingSize,
  __global const int* FTokenRows,
  __global const char* FCodes,
  __global float* FY,
  __global const float* FScales,
  __global const float* FPos
)
{
  const int gid = get_global_id(0);
  const int total = FNumTokens * FEmbeddingSize;
  if (gid >= total) return;
  const int e = gid % FEmbeddingSize;
  const int c = gid / FEmbeddingSize;
  const int row = FTokenRows[c];
  if (row < 0)
    FY[gid] = 0.0f;
  else
    FY[gid] = convert_float(FCodes[row * FEmbeddingSize + e]) * FScales[row]
      + FPos[gid];
}

/* Device-side im2col, shared by cai_im2col and cai_im2col_h. One work-item per
   element of the convolution's FInputPrepared column matrix: a copy of one
   FInput element, or 0 for a tap in the zero padding, in the layout of the CPU
   PrepareInputForConvolutionFast ((SizeX*y)+x)*Depth+d, so the GEMM reads the
   same B operand. FInput is either unpadded (a bound resident source; the
   padding is applied here) or the host-padded FInputCopy with both paddings 0.
   Kernel taps sit DilationX columns and DilationY rows apart. Indices are
   int: N < 2^31.
   Coded by Claude (AI). */
// Index of the FInput element read by column element gid; -1 for a tap in the
// zero padding.
static inline int cai_im2col_src_index(const int gid, const int OutSizeX,
  const int ColDepth, const int RowSpan, const int InSizeX, const int InSizeY,
  const int InDepth, const int Stride, const int PaddingX, const int PaddingY,
  const int DilationX, const int DilationY)
{
  const int col_elem = gid % ColDepth;
  const int pos      = gid / ColDepth;
  const int ox       = pos % OutSizeX;
  const int oy       = pos / OutSizeX;
  const int yCount   = col_elem / RowSpan;
  const int rem      = col_elem % RowSpan;
  const int kx       = rem / InDepth;
  const int y        = oy * Stride + yCount * DilationY - PaddingY;
  const int x        = ox * Stride - PaddingX + kx * DilationX;
  if ((y < 0) || (y >= InSizeY) || (x < 0) || (x >= InSizeX)) return -1;
  return ((InSizeX * y) + x) * InDepth + (rem - kx * InDepth);
}

// FP32 gather into the GEMM B operand. Coded by Claude (AI).
__kernel void cai_im2col
(
  const int N,          // total elements = OutSizeX*OutSizeY*ColDepth
  const int OutSizeX,   // FOutput.SizeX
  const int ColDepth,   // FInputPrepared depth = InDepth*FeatX*FeatY
  const int RowSpan,    // one feature-row width = InDepth*FeatX
  const int InSizeX,    // FInput.SizeX
  const int InSizeY,    // FInput.SizeY
  const int InDepth,    // FInput.Depth
  const int Stride,
  const int PaddingX,   // zero columns added left and right of FInput
  const int PaddingY,   // zero rows added above and below FInput
  const int DilationX,  // spacing of the kernel taps along X
  const int DilationY,  // spacing of the kernel taps along Y
  __global const float* FInput,
  __global float* FCols
)
{
  const int gid = get_global_id(0);
  if (gid >= N) return;
  const int src = cai_im2col_src_index(gid, OutSizeX, ColDepth, RowSpan,
    InSizeX, InSizeY, InDepth, Stride, PaddingX, PaddingY, DilationX,
    DilationY);
  FCols[gid] = (src < 0) ? 0.0f : FInput[src];
}

// Half twin of cai_im2col: the same gather, written as half via vstore_half
// (round to nearest even) for cai_dot_product_int8_h. Coded by Claude (AI).
__kernel void cai_im2col_h
(
  const int N,
  const int OutSizeX,
  const int ColDepth,
  const int RowSpan,
  const int InSizeX,
  const int InSizeY,
  const int InDepth,
  const int Stride,
  const int PaddingX,
  const int PaddingY,
  const int DilationX,
  const int DilationY,
  __global const float* FInput,
  __global half* FCols
)
{
  const int gid = get_global_id(0);
  if (gid >= N) return;
  const int src = cai_im2col_src_index(gid, OutSizeX, ColDepth, RowSpan,
    InSizeX, InSizeY, InDepth, Stride, PaddingX, PaddingY, DilationX,
    DilationY);
  vstore_half((src < 0) ? 0.0f : FInput[src], gid, FCols);
}

// Narrows an FP32 device buffer to half, element for element. This is the
// fallback B-operand producer for the half path: a pointwise convolution has no
// im2col to fold the conversion into (cai_im2col_h), and a B operand bound from
// a producing layer's resident output is FP32 because every other consumer of
// that buffer reads it as FP32. One work-item per element. Coded by Claude (AI).
__kernel void cai_f32_to_half
(
  const int N,
  __global const float* FSrc,
  __global half* FDst
)
{
  const int gid = get_global_id(0);
  if (gid >= N) return;
  vstore_half(FSrc[gid], gid, FDst);
}

// Rotary positional embedding (RoPE) forward. The input is FSeqLen tokens of
// FDepth depth-contiguous channels [t*FDepth + c]; FDepth is even and the
// rotation operates on the interleaved channel-pairs (2k, 2k+1). FTheta holds
// the FHalfDepth (= FDepth/2) precomputed per-pair effective frequencies (with
// any NTK/YaRN/Llama3/PI/LongRoPE scaling ALREADY folded in on the host, so the
// device only does the plain rotation). The rotation angle for pair k of token t
// is (t + FPositionOffset) * FTheta[k]; FOutScale is the YaRN/LongRoPE output
// multiplier (1.0 on the default path). One work-item per (token, channel-pair).
// Bit-faithful to the scalar CPU Compute() so parity is < 1e-4.
__kernel void cai_rope
(
  const int FSeqLen,
  const int FDepth,
  const int FHalfDepth,
  const int FPositionOffset,
  const float FOutScale,
  __global const float* FTheta,
  __global const float* FX,
  __global float* FY
)
{
  const int gid = get_global_id(0);
  const int total = FSeqLen * FHalfDepth;
  if (gid >= total) return;
  const int k = gid % FHalfDepth;
  const int pos = gid / FHalfDepth;
  const float angle = (float)(pos + FPositionOffset) * FTheta[k];
  const float s = cai_sin(angle);
  const float c = cai_cos(angle);
  const int base = pos * FDepth + 2 * k;
  const float x0 = FX[base];
  const float x1 = FX[base + 1];
  FY[base]     = FOutScale * (c * x0 - s * x1);
  FY[base + 1] = FOutScale * (s * x0 + c * x1);
}

// Multimodal rotary forward (M-RoPE, TNNetMRotaryEmbedding). Same interleaved
// (2k, 2k+1) pair rotation as cai_rope, but the per-(token, pair) ANGLE is
// resolved on the HOST (which 3-D section position each pair uses, plus the
// FTheta frequency and any RoPE scaling) and uploaded verbatim as the
// FAngle[token*FHalfTile + j] table for ONE head of FHalfTile pairs; every
// head (FHalfDepth/FHalfTile of them) rotates pair k by the angle of
// j = k % FHalfTile.
// FOutScale is the YaRN/LongRoPE output multiplier (1.0 default).
// One work-item per (token, channel-pair). Bit-faithful to the scalar
// TNNetMRotaryEmbedding.Compute() so parity is < 1e-4.
// Coded by Claude (AI).
__kernel void cai_mrope
(
  const int FSeqLen,
  const int FDepth,
  const int FHalfDepth,
  const int FHalfTile,
  const float FOutScale,
  __global const float* FAngle,
  __global const float* FX,
  __global float* FY
)
{
  const int gid = get_global_id(0);
  const int total = FSeqLen * FHalfDepth;
  if (gid >= total) return;
  const int k = gid % FHalfDepth;
  const int pos = gid / FHalfDepth;
  const float angle = FAngle[pos * FHalfTile + k % FHalfTile];
  const float s = cai_sin(angle);
  const float c = cai_cos(angle);
  const int base = pos * FDepth + 2 * k;
  const float x0 = FX[base];
  const float x1 = FX[base + 1];
  FY[base]     = FOutScale * (c * x0 - s * x1);
  FY[base + 1] = FOutScale * (s * x0 + c * x1);
}

// Numerically-stable softmax forward for the softmax head layers
// (TNNetPointwiseSoftMax, TNNetSoftMax). The volume is tiled into contiguous
// normalization groups of FGroupLen elements; group g owns FX[g*FGroupLen ..
// +FGroupLen). One work-item per group does the standard max-subtract -> exp ->
// sum -> divide:
//   m = max(x);  e_i = exp(max(x_i - m, -87));  y_i = e_i / sum(e)
// FApplyMinScale selects the variant:
//   0 = TNNetPointwiseSoftMax (FOutput.PointwiseSoftMax, GroupLen = Depth): no
//       low-end rescaling.
//   1 = TNNetSoftMax (TVolume.SoftMax, GroupLen = FOutput.Size): mirrors the
//       scalar path which, after the max-subtract, multiplies the whole group by
//       (-1000 / minValue) when minValue < -1000.
// The per-group reduction stays inside one work-item to match the scalar
// accumulation order (parity < 1e-4). Forward-only; training stays on the CPU.
__kernel void cai_softmax
(
  const int FNumGroups,
  const int FGroupLen,
  const int FApplyMinScale,
  __global const float* FX,
  __global float* FY
)
{
  const int g = get_global_id(0);
  if (g >= FNumGroups) return;
  const int base = g * FGroupLen;
  // Per-group max (for the stable shift) and min (for the whole-volume rescale).
  float maxv = FX[base];
  float minv = FX[base];
  for (int c = 1; c < FGroupLen; c++)
  {
    const float v = FX[base + c];
    if (v > maxv) maxv = v;
    if (v < minv) minv = v;
  }
  // Shift by the max (skipped when max == 0, matching the scalar Sub guard).
  const float shift = (maxv != 0.0f) ? maxv : 0.0f;
  // Whole-volume variant: after the shift, minValue := min - shift. When that
  // shifted minimum is < -1000 the scalar path rescales the whole group by
  // (-1000 / shiftedMin). An all-equal group needs no special case: it shifts
  // to all zeros and normalizes to the uniform 1/FGroupLen, as on the CPU.
  float scale = 1.0f;
  if (FApplyMinScale != 0)
  {
    const float shiftedMin = minv - shift;
    if (shiftedMin < -1000.0f) scale = -1000.0f / shiftedMin;
  }
  float total = 0.0f;
  for (int c = 0; c < FGroupLen; c++)
  {
    // The max shift keeps the argument <= 0; the floor keeps PoCL's exp from trapping.
    const float e = cai_exp_floored(fmin((FX[base + c] - shift) * scale, 0.0f));
    FY[base + c] = e;
    total += e;
  }
  if (total > 0.0f)
  {
    const float inv = 1.0f / total;
    for (int c = 0; c < FGroupLen; c++) FY[base + c] *= inv;
  }
}

// CAI shared elementwise activation forward. One work-item per element applies
// the function selected by FOpcode (kept in sync with the csAct* constants in
// neuralnetwork.pas): 1 = ReLU, 2 = Sigmoid, 3 = HyperbolicTangent, 4 = Swish,
// 5 = GELU, 6 = GELUErf, 7 = HardSwish, 8 = HardSigmoid, 9 = ELU, 10 = SELU,
// 11..23 = the branch-and-arithmetic activations (Abs through BentIdentity),
// 24 = ReLUL, 25 = AddConstant, 26 = MulConstant, 27/28 = Snake,
// 29..43 = the transcendental activations (Erf through ISRU),
// 44..46 = the per-channel affine glue (AddChannel, MulChannel, ChannelAffine),
// 47 = SubMulConstant (TNNetMovingStdNormalization),
// 48/49 = SwishBeta/MishAlpha, 50..55 = the per-channel learnable activations,
// 56..73 = the remaining TNNetReLUBase activations (ArcSinh through InverseSigmoid).
// This single kernel backs every opting-in TNNetIdentity activation descendant,
// so new elementwise activations only add a case here plus an opcode. FParamA,
// FParamB and FParamC carry the per-layer constants of the parameterized
// activations (a slope, a lambda, a pair of limits and their leak); cases that
// take none ignore them. FChannelParam holds one constant per channel (element
// i is channel i % FChannels, depth-contiguous); only the per-channel cases read it.
// Forward-only: the host keeps the backward pass (and, for ReLU, the
// derivative gate mask). The sigmoid/tanh math mirrors the scalar CPU forms -
// the two-branch stable sigmoid and the [-10,10]-clamped tanh - so the device
// result tracks the host to ~1e-6 (exp here is more accurate than the CPU
// polynomial pcr_expf, not less). PoCL may evaluate a case's math for every
// opcode, with FP traps on, so no case may overflow or convert out of range.
// Coded by Claude (AI).
__kernel void cai_activation
(
  const int FSize,
  const int FOpcode,
  const float FParamA,
  const float FParamB,
  const float FParamC,
  __global const float* FX,
  __global float* FY,
  const int FChannels,
  __global const float* FChannelParam
)
{
  const int i = get_global_id(0);
  if (i >= FSize) return;
  const float x = FX[i];
  float y;
  switch (FOpcode)
  {
    // Opcodes 1-8 take no parameter, so the GEMM kernels fuse them too and
    // cai_fused_act is where their math lives: 1 = ReLU, 2 = Sigmoid,
    // 3 = HyperbolicTangent, 4 = Swish/SiLU, 5 = GELU (tanh approximation),
    // 6 = GELUErf, 7 = HardSwish, 8 = HardSigmoid.
    case 1:
    case 2:
    case 3:
    case 4:
    case 5:
    case 6:
    case 7:
    case 8:
      y = cai_fused_act(x, FOpcode);
      break;
    case 9: // ELU: x for x > 0, else alpha*(exp(x)-1). FParamA = alpha.
      // Both branches run, so exp's argument is capped at the branch point.
      y = (x > 0.0f) ? x : FParamA * (cai_exp_floored(fmin(x, 0.0f)) - 1.0f);
      break;
    case 10: // SELU: scale*x for x > 0, else scale*alpha*exp(x) - scale*alpha.
      // FParamA = scale*alpha and FParamB = scale, both passed in from the layer
      // so the device uses the very floats the host multiplied.
      y = (x > 0.0f) ? FParamB * x : FParamA * cai_exp_floored(fmin(x, 0.0f)) - FParamA;
      break;
    case 11: // Abs
      y = fabs(x);
      break;
    case 12: // Sign: +1 above zero, -1 below, 0 at exactly zero
      if (x > 0.0f) y = 1.0f; else if (x < 0.0f) y = -1.0f; else y = 0.0f;
      break;
    case 13: // Square
    {
      const float a = fmin(fabs(x), CAI_SQRT_FLT_MAX);
      y = a * a;
      break;
    }
    case 14: // SquaredReLU: x*x for x > 0, else 0
    {
      const float r = clamp(x, 0.0f, CAI_SQRT_FLT_MAX);
      y = r * r;
      break;
    }
    case 15: // LeakyReLU: x for x > 0, else slope*x. FParamA = slope.
      y = (x > 0.0f) ? x : FParamA * x;
      break;
    case 16: // ShiftedReLU: max(x, -1)
      y = (x > -1.0f) ? x : -1.0f;
      break;
    case 17: // HardTanh: clamp to [-1,1]
      if (x > 1.0f) y = 1.0f; else if (x < -1.0f) y = -1.0f; else y = x;
      break;
    case 18: // HardShrink: x outside [-lambda,lambda], else 0. FParamA = lambda.
      y = ((x > FParamA) || (x < -FParamA)) ? x : 0.0f;
      break;
    case 19: // SoftShrink: shrink towards zero by lambda. FParamA = lambda.
      if (x > FParamA) y = x - FParamA;
      else if (x < -FParamA) y = x + FParamA;
      else y = 0.0f;
      break;
    case 20: // Threshold: x above theta, else a fixed value.
      y = (x > FParamA) ? x : FParamB;   // FParamA = theta, FParamB = value
      break;
    case 21: // Clamp to [FParamA, FParamB]
      if (x <= FParamA) y = FParamA;
      else if (x >= FParamB) y = FParamB;
      else y = x;
      break;
    case 22: // SoftSign: x / (1 + |x|)
      y = x / (1.0f + fabs(x));
      break;
    case 23: // BentIdentity: (sqrt(x^2 + 1) - 1)/2 + x
      y = (cai_sqrt_square_plus1(x) - 1.0f) * 0.5f + x;
      break;
    case 24: // ReLUL: leaky clamp into [FParamA, FParamB]. FParamC = slope.
      if (x > FParamB) y = FParamB + (x - FParamB) * FParamC;
      else if (x > FParamA) y = x;
      else y = FParamA + (x - FParamA) * FParamC;
      break;
    case 25: // AddConstant: x + c. FParamA = c.
      y = x + FParamA;
      break;
    case 26: // MulConstant: x * c. FParamA = c.
      y = x * FParamA;
      break;
    case 27: // Snake: x + sin(alpha*x)^2 / alpha. FParamA = alpha, FParamB = 1/alpha.
    {
      const float s = cai_sin(FParamA * x);
      y = mad(FParamB * s, s, x);
      break;
    }
    case 28: // Snake with alpha = FChannelParam[channel].
    {
      const float a = FChannelParam[i % FChannels];
      const float s = cai_sin(a * x);
      y = mad(s / a, s, x);
      break;
    }
    // 29..43 mirror the host Compute forms, including their input clamps and
    // saturation thresholds. tanh is cai_tanh's clamped form throughout.
    case 29: // Erf
      y = cai_erf(x);
      break;
    case 30: // Exp: exp(min(x, 30))
      y = cai_exp_floored(fmin(x, 30.0f));
      break;
    case 31: // Log: ln(max(x, 1e-8))
      y = cai_log(fmax(x, 1e-8f));
      break;
    case 32: // Sqrt: sqrt(max(x, 1e-6))
      y = sqrt((x < 1e-6f) ? 1e-6f : x);
      break;
    case 33: // Sin
      y = cai_sin(x);
      break;
    case 34: // Cos
      y = cai_cos(x);
      break;
    case 35: // Mish: x * tanh(softplus(x)), softplus saturated beyond +-20
    {
      const float e = cai_exp_floored(fmin(x, 20.0f));
      float sp;
      if (x > 20.0f) sp = x;
      else if (x < -20.0f) sp = e;
      else sp = log1p(e);
      y = x * cai_tanh(sp);
      break;
    }
    case 36: // SoftPlus: ln(1 + exp(x)), x itself beyond 30
      y = (x > 30.0f) ? x : log1p(cai_exp_floored(fmin(x, 30.0f)));
      break;
    case 37: // LogSigmoid: -softplus(-x), the exp argument kept non-positive
    {
      const float e = cai_exp_floored(-fabs(x));
      y = (x >= 0.0f) ? -log1p(e) : x - log1p(e);
      break;
    }
    case 38: // TanhShrink: x - tanh(x)
      y = x - cai_tanh(x);
      break;
    case 39: // LiSHT: x * tanh(x)
      y = x * cai_tanh(x);
      break;
    case 40: // SoftPlusBeta: ln(1 + exp(beta*x))/beta, x beyond beta*x > 30.
    {        // FParamA = beta, FParamB = 1/beta.
      const float bx = FParamA * x;
      y = (bx > 30.0f) ? x : FParamB * log(1.0f + cai_exp_floored(fmin(bx, 30.0f)));
      break;
    }
    case 41: // CELU: x for x > 0, else alpha*(exp(x/alpha)-1).
      // FParamA = alpha, FParamB = 1/alpha.
      y = (x > 0.0f) ? x : FParamA * (cai_exp_floored(fmin(x * FParamB, 0.0f)) - 1.0f);
      break;
    case 42: // GaussianActivation: exp(-x^2)
    {
      const float a = fmin(fabs(x), CAI_SQUARE_CAP);
      y = cai_exp_floored(-a * a);
      break;
    }
    case 43: // ISRU: x / sqrt(1 + alpha*x^2). FParamA = alpha.
      y = cai_isru(x, FParamA);
      break;
    // 44..46 read FChannelParam as a table of FChannels entries: one per
    // channel, or one per element when FChannels = FSize (TNNetCellBias).
    case 44: // AddChannel: x + c
      y = x + FChannelParam[i % FChannels];
      break;
    case 45: // MulChannel: x * c
      y = x * FChannelParam[i % FChannels];
      break;
    case 46: // ChannelAffine (FiLM): x * gamma + beta, gamma|beta packed 2*FChannels long.
    {        // -cl-mad-enable may fuse this, so it can differ from the host by 1 ulp.
      const int c = i % FChannels;
      y = x * FChannelParam[c] + FChannelParam[FChannels + c];
      break;
    }
    case 47: // SubMulConstant: (x - FParamA) * FParamB, the host Sub then Mul
      y = (x - FParamA) * FParamB;
      break;
    case 48: // SwishBeta: x * sigmoid(beta*x). FParamA = beta.
      y = x * cai_fused_act(FParamA * x, 2);
      break;
    case 49: // MishAlpha: x * tanh(softplus(alpha*x)), saturated beyond +-30. FParamA = alpha.
    {
      const float ax = FParamA * x;
      const float ExpAx = cai_exp_floored(fmin(ax, 30.0f)); // capped: never overflows if speculated
      float sp;
      if (ax > 30.0f) sp = ax;
      else if (ax < -30.0f) sp = ExpAx;
      else sp = log(1.0f + ExpAx);
      y = x * cai_tanh(sp);
      break;
    }
    // 50..55 read FChannelParam as packed per-channel tables, table k at k*FChannels.
    case 50: // PReLUChannel: x >= 0 ? x : alpha[c]*x
      y = (x >= 0.0f) ? x : FChannelParam[i % FChannels] * x;
      break;
    case 51: // SReLU, tables t_r|a_r|t_l|a_l
    {
      const int c = i % FChannels;
      const float tr = FChannelParam[c];
      const float tl = FChannelParam[2 * FChannels + c];
      if (x >= tr) y = tr + FChannelParam[FChannels + c] * (x - tr);
      else if (x <= tl) y = tl + FChannelParam[3 * FChannels + c] * (x - tl);
      else y = x;
      break;
    }
    case 52: // AconC, tables p1|p2|beta: d*sigmoid(beta*d) + p2*x, d = (p1-p2)*x
    {
      const int c = i % FChannels;
      const float p2 = FChannelParam[FChannels + c];
      const float gain = FChannelParam[c] - p2;
      const float BetaGain = FChannelParam[2 * FChannels + c] * gain;
      y = gain * x * cai_fused_act(BetaGain * x, 2) + p2 * x;
      break;
    }
    case 53: // Polynomial, tables a|b|c0: (a*x + b)*x + c0
    {
      const int c = i % FChannels;
      const float xc = clamp(x, -CAI_SQUARE_CAP, CAI_SQUARE_CAP); // saturates past 1e15
      y = (FChannelParam[c] * xc + FChannelParam[FChannels + c]) * xc +
        FChannelParam[2 * FChannels + c];
      break;
    }
    // The float-to-int conversions below are clamped first: PoCL may evaluate
    // them speculatively for other opcodes, where an out-of-range one traps.
    case 54: // APL, tables a[0..S-1]|b[0..S-1]: max(0,x) + sum a*max(0, b-x). FParamA = S.
    {
      const int HingeCount = (int)clamp(FParamA, 0.0f, 65536.0f);
      const int c = i % FChannels;
      float acc = (x > 0.0f) ? x : 0.0f;
      for (int s = 0; s < HingeCount; s++)
      {
        const float b = FChannelParam[(HingeCount + s) * FChannels + c];
        if (x < b) acc += FChannelParam[s * FChannels + c] * (b - x);
      }
      y = acc;
      break;
    }
    case 55: // Spline, tables y[0..K] at knots -R + dt*k, boundary segments extrapolate.
    {        // FParamA = R, FParamB = 1/dt, FParamC = K.
      const int c = i % FChannels;
      const float SegmentPos = (x + FParamA) * FParamB;
      const int seg = (int)clamp(SegmentPos, 0.0f, fmax(FParamC - 1.0f, 0.0f));
      const float y0 = FChannelParam[seg * FChannels + c];
      const float y1 = FChannelParam[(seg + 1) * FChannels + c];
      y = y0 + (SegmentPos - (float)seg) * (y1 - y0);
      break;
    }
    // 56..73 mirror the host Compute forms, thresholds included.
    case 56: // ArcSinh: sign(x) * ln(|x| + sqrt(x^2 + 1)), |x| saturating at 2^125
    {
      const float a = fmin(fabs(x), 0x1p125f);
      y = copysign(cai_log(a + cai_sqrt_square_plus1(a)), x);
      break;
    }
    case 57: // SinhAct: sinh(clamp(x, -88, 88)), from e = exp(|x|) >= 1 so 1/e is finite
    {
      const float xc = clamp(x, -88.0f, 88.0f);
      const float e = exp(fabs(xc));
      y = copysign((e - 1.0f / e) * 0.5f, xc);
      break;
    }
    case 58: // Reciprocal: 1 / (sign(x) * max(|x|, 1e-6)), sign(0) = +1
    {
      const float a = fmax(fabs(x), 1e-6f);
      y = 1.0f / ((x < 0.0f) ? -a : a);
      break;
    }
    case 59: // Power: x^n by squaring, n = FParamA. |x| is capped (n > 0) or floored
    {        // (n < 0) at 2^(126/|n|), which keeps every product finite.
      const int n = (int)clamp(FParamA, -65536.0f, 65536.0f);
      int RemainingExponent = abs(n);
      const float bound = exp2(126.0f / (float)max(RemainingExponent, 1));
      const float magnitude = (n >= 0) ? fmin(fabs(x), bound) :
        1.0f / fmax(fabs(x), 1.0f / bound);
      float base = copysign(magnitude, x);
      float result = 1.0f;
      while (RemainingExponent > 0)
      {
        if ((RemainingExponent & 1) != 0) result *= base;
        RemainingExponent >>= 1;
        if (RemainingExponent > 0) base *= base;
      }
      y = result;
      break;
    }
    case 60: // Serf: x * erf(softplus(x)), softplus saturated beyond +-30
    {
      const float e = cai_exp_floored(fmin(x, 30.0f));
      float sp;
      if (x > 30.0f) sp = x;
      else if (x < -30.0f) sp = e;
      else sp = log1p(e);
      y = x * cai_erf(sp);
      break;
    }
    case 61: // Smish: x * tanh(ln(1 + sigmoid(x)))
      y = x * cai_tanh(log(1.0f + cai_fused_act(x, 2)));
      break;
    case 62: // Phish: x * tanh(GELU(x))
      y = x * cai_tanh(cai_fused_act(x, 5));
      break;
    case 63: // Sinc: sin(x)/x, and 1 for |x| < 1e-6
    {
      const bool IsNearZero = (fabs(x) < 1e-6f);
      y = IsNearZero ? 1.0f : cai_sin(x) / (IsNearZero ? 1.0f : x);
      break;
    }
    case 64: // LogCoshActivation: |x| + ln(1 + exp(-2|x|)) - ln 2, and |x| - ln 2 beyond 15
    {
      const float LN2 = 0.6931471805599453f;
      const float a = fabs(x);
      const float e = exp(-2.0f * fmin(a, 15.0f));
      y = (a > 15.0f) ? a - LN2 : a + log1p(e) - LN2;
      break;
    }
    case 65: // TanhExp: x * tanh(exp(x)), x beyond 20 and 0 below -20
    {
      const float e = cai_exp_floored(fmin(x, 20.0f));
      if (x > 20.0f) y = x;
      else if (x < -20.0f) y = 0.0f;
      else y = x * cai_tanh(e);
      break;
    }
    case 66: // LeCunTanh: 1.7159 * tanh(2x/3)
      y = 1.7159f * cai_tanh(x * (2.0f / 3.0f));
      break;
    case 67: // PenalizedTanh: tanh(x) above zero, 0.25 * tanh(x) otherwise
    {
      const float t = cai_tanh(x);
      y = (x > 0.0f) ? t : 0.25f * t;
      break;
    }
    case 68: // SoftExponential, FParamA = alpha, FParamB = 1/alpha: x when alpha = 0,
    {        // (exp(alpha*x) - 1)/alpha + alpha above, -ln(1 - alpha*(x + alpha))/alpha below.
      // The exponent cap keeps (e - 1)/alpha finite for alpha < 1.
      const float MaxExponent = 88.0f + fmin(0.0f, cai_log(fmax(FParamA, 1e-30f)));
      const float e = cai_exp_floored(fmin(FParamA * x, MaxExponent));
      const float LogArg = fmax(1.0f - FParamA * (x + FParamA), FLT_MIN);
      if (FParamA == 0.0f) y = x;
      else if (FParamA > 0.0f) y = (e - 1.0f) * FParamB + FParamA;
      else y = -cai_log(LogArg) * FParamB;
      break;
    }
    case 69: // ISRLU: x at or above zero, else x / sqrt(1 + alpha*x^2). FParamA = alpha.
      y = (x >= 0.0f) ? x : cai_isru(x, FParamA);
      break;
    case 70: // ESwish: beta * x * sigmoid(beta*x). FParamA = beta.
      y = FParamA * x * cai_fused_act(FParamA * x, 2);
      break;
    case 71: // Swish6: min(x * sigmoid(x), 6)
      y = fmin(x * cai_fused_act(x, 2), 6.0f);
      break;
    case 72: // ReLUSqrt: sqrt(max(x, 0))
      y = sqrt(fmax(x, 0.0f));
      break;
    case 73: // InverseSigmoid: ln(max(c, eps) / max(1 - c, eps)), c = clamp(x, 0, 1).
    {        // FParamA = eps; FLT_MIN keeps the divide finite when eps = 0 is speculated.
      const float c = clamp(x, 0.0f, 1.0f);
      const float EpsFloor = fmax(FParamA, FLT_MIN);
      y = cai_log(fmax(c, EpsFloor) / fmax(1.0f - c, EpsFloor));
      break;
    }
    default: // csActNone / unknown: pass through
      y = x;
  }
  FY[i] = y;
}

// CAI multi-source elementwise sum (TNNetSum forward). One work-item per element
// adds FCount (1..4) same-sized sources into FDst; with FAccumulate the sources
// are added to what FDst already holds, so more than 4 sources finish in
// ceil(sources/4) launches. TNNetSum only dispatches this when EVERY source
// output is ALREADY resident on the device, so nothing is uploaded here and the
// result stays on the device until a host reader asks for it. Slots the launch
// does not use repeat the first source (never a NULL argument) and are kept out
// of the sum by FCount. Coded by Claude (AI).
__kernel void cai_volume_sum
(
  const int FSize,
  const int FCount,
  const int FAccumulate,
  __global const float* FA,
  __global const float* FB,
  __global const float* FC,
  __global const float* FD,
  __global float* FDst
)
{
  const int i = get_global_id(0);
  if (i >= FSize) return;
  float total = (FAccumulate != 0) ? FDst[i] : 0.0f;
  total += FA[i];
  if (FCount > 1) total += FB[i];
  if (FCount > 2) total += FC[i];
  if (FCount > 3) total += FD[i];
  FDst[i] = total;
}

// CAI two-source elementwise product, one work-item per element. FB is either
// the same length as FA (FBSize = FSize: TNNetCellMulByCell, a plain cellwise
// product) or one value per channel (FBSize = Depth: TNNetChannelMulByLayer,
// broadcast over the (X,Y) positions - a volume is depth-contiguous, so channel
// i % FBSize). The comparison below is uniform across the work-items, so the
// cellwise case never evaluates the modulo. Both layers only dispatch this when
// BOTH source outputs are ALREADY resident on the device, so nothing is uploaded
// here and the product stays on the device until a host reader asks for it.
// Coded by Claude (AI).
__kernel void cai_cell_mul
(
  const int FSize,
  const int FBSize,
  __global const float* FA,
  __global const float* FB,
  __global float* FDst
)
{
  const int i = get_global_id(0);
  if (i >= FSize) return;
  const int j = (FBSize == FSize) ? i : (i % FBSize);
  FDst[i] = FA[i] * FB[j];
}

// CAI row dot products (TNNetDotProducts forward): FDst[b*FNumAs + a] is row a
// of FA dotted with row b of FB, both row-major with FVectorSize floats per row.
// FNoForward != 0 writes 0 where a > b (the causal mask). One work-item per
// output element; consecutive work-items share the B row. Coded by Claude (AI).
__kernel void cai_row_dot_products
(
  const int FNumAs,
  const int FNumBs,
  const int FVectorSize,
  const int FNoForward,
  __global const float* FA,
  __global const float* FB,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FNumAs * FNumBs) return;
  const int b = g_id / FNumAs;
  const int a = g_id - b * FNumAs;
  const int Length = ((FNoForward != 0) && (a > b)) ? 0 : FVectorSize;
  __global const float* RowA = FA + a * FVectorSize;
  __global const float* RowB = FB + b * FVectorSize;
  float acc = 0.0f;
  for (int i = 0; i < Length; i++) acc = mad(RowA[i], RowB[i], acc);
  FDst[g_id] = acc;
}

// CAI multi-scale deformable attention (TNNetMultiScaleDeformableAttention
// forward). One work-item per (query, head, group of 4 channels): the softmax of
// the head's FSampleCount = sum_l P_l logits, then grid_sample (align_corners=False,
// zero padding) of each sampling location, weighted by its probability. FOffsets is
// (Queries, Heads*FSampleCount*3) offsets|logits, FValue (Tokens, Heads*FHeadDim),
// FRef (Queries, FRefDepth = 2 or 4), FLevelTable (H, W, first token, P_l) per level.
// A box reference scales an offset by (w, h) * FOffsetScale / P_l.
// FIsDiscrete != 0 reads the one cell trunc(loc * (W, H) + 0.5) clamped to the map
// (transformers decoder_method "discrete") instead of the bilinear sample.
// Coded by Claude (AI).
#define CAI_DEFORM_GROUP 4
__kernel void cai_ms_deformable_attn
(
  const int FQueryCount,
  const int FHeads,
  const int FLevels,
  const int FSampleCount,
  const int FHeadDim,
  const int FRefDepth,
  const float FOffsetScale,
  __global const int* FLevelTable,
  __global const float* FOffsets,
  __global const float* FValue,
  __global const float* FRef,
  __global float* FDst,
  const int FIsDiscrete
)
{
  const int g_id = get_global_id(0);
  const int GroupCount = (FHeadDim + CAI_DEFORM_GROUP - 1) / CAI_DEFORM_GROUP;
  const int ItemsPerQuery = FHeads * GroupCount;
  if (g_id >= FQueryCount * ItemsPerQuery) return;
  const int q = g_id / ItemsPerQuery;
  const int HeadGroup = g_id - q * ItemsPerQuery;
  const int h = HeadGroup / GroupCount;
  const int c0 = (HeadGroup - h * GroupCount) * CAI_DEFORM_GROUP;
  const int ChannelCount = min(CAI_DEFORM_GROUP, FHeadDim - c0);
  const int SampleCount = FSampleCount;
  const int ValueDepth = FHeads * FHeadDim;
  __global const float* Row = FOffsets + q * FHeads * SampleCount * 3;
  __global const float* Offs = Row + h * SampleCount * 2;
  __global const float* Logits = Row + FHeads * SampleCount * 2 + h * SampleCount;
  __global const float* Ref = FRef + q * FRefDepth;
  float MaxLogit = Logits[0];
  for (int s = 1; s < SampleCount; s++) MaxLogit = fmax(MaxLogit, Logits[s]);
  float ProbSum = 0.0f;
  // The max shift keeps the argument <= 0; the floor keeps PoCL's exp from trapping.
  for (int s = 0; s < SampleCount; s++) ProbSum += cai_exp_floored(Logits[s] - MaxLogit);
  const float InvProbSum = 1.0f / ProbSum;
  const int HeadOffset = h * FHeadDim + c0;
  float acc[CAI_DEFORM_GROUP];
  for (int c = 0; c < CAI_DEFORM_GROUP; c++) acc[c] = 0.0f;
  int s = 0;
  for (int l = 0; l < FLevels; l++)
  {
    const int H = FLevelTable[4 * l];
    const int W = FLevelTable[4 * l + 1];
    const int Start = FLevelTable[4 * l + 2];
    const int Points = FLevelTable[4 * l + 3];
    const float LevelOffsetScale = FOffsetScale / (float)Points;
    const float dLocX = (FRefDepth == 4) ? Ref[2] * LevelOffsetScale : 1.0f / W;
    const float dLocY = (FRefDepth == 4) ? Ref[3] * LevelOffsetScale : 1.0f / H;
    for (int p = 0; p < Points; p++, s++)
    {
      if (FIsDiscrete)
      {
        const float sx = (Ref[0] + Offs[2 * s] * dLocX) * W + 0.5f;
        const float sy = (Ref[1] + Offs[2 * s + 1] * dLocY) * H + 0.5f;
        // !(v >= 1) also maps NaN to cell 0; the float tests bound the int conversion.
        const int cx = !(sx >= 1.0f) ? 0 : ((sx >= (float)W) ? W - 1 : (int)sx);
        const int cy = !(sy >= 1.0f) ? 0 : ((sy >= (float)H) ? H - 1 : (int)sy);
        const float Prob = cai_exp_floored(Logits[s] - MaxLogit) * InvProbSum;
        const int Cell = (Start + cy * W + cx) * ValueDepth + HeadOffset;
        for (int c = 0; c < ChannelCount; c++) acc[c] = mad(Prob, FValue[Cell + c], acc[c]);
        continue;
      }
      const float px = (Ref[0] + Offs[2 * s] * dLocX) * W - 0.5f;
      const float py = (Ref[1] + Offs[2 * s + 1] * dLocY) * H - 0.5f;
      // Every corner outside (also NaN): the sample is zero. Inside, the int
      // conversions below are bounded.
      if (!((px > -1.0f) && (px < (float)W) && (py > -1.0f) && (py < (float)H))) continue;
      const float Prob = cai_exp_floored(Logits[s] - MaxLogit) * InvProbSum;
      const float x0f = floor(px);
      const float y0f = floor(py);
      const int x0 = (int)x0f;
      const int y0 = (int)y0f;
      const float fx = px - x0f;
      const float fy = py - y0f;
      const int InX0 = x0 >= 0;
      const int InX1 = x0 + 1 < W;
      const int InY0 = y0 >= 0;
      const int InY1 = y0 + 1 < H;
      const int Base = (Start + y0 * W + x0) * ValueDepth + HeadOffset;
      const float Wx0 = Prob * (1.0f - fx);
      const float Wx1 = Prob * fx;
      if (InY0)
      {
        if (InX0) for (int c = 0; c < ChannelCount; c++) acc[c] = mad(Wx0 * (1.0f - fy), FValue[Base + c], acc[c]);
        if (InX1) for (int c = 0; c < ChannelCount; c++) acc[c] = mad(Wx1 * (1.0f - fy), FValue[Base + ValueDepth + c], acc[c]);
      }
      if (InY1)
      {
        const int RowBelow = Base + W * ValueDepth;
        if (InX0) for (int c = 0; c < ChannelCount; c++) acc[c] = mad(Wx0 * fy, FValue[RowBelow + c], acc[c]);
        if (InX1) for (int c = 0; c < ChannelCount; c++) acc[c] = mad(Wx1 * fy, FValue[RowBelow + ValueDepth + c], acc[c]);
      }
    }
  }
  __global float* Out = FDst + q * ValueDepth + HeadOffset;
  for (int c = 0; c < ChannelCount; c++) Out[c] = acc[c];
}

// torch grid_sampler_compute_source_index: normalized c in [-1, 1] -> pixel
// coordinate along Dim pixels; BorderPad clips it to [0, Dim-1].
static inline float cai_grid_source_index(const float c, const int Dim,
  const int AlignCorners, const int BorderPad)
{
  float p = AlignCorners ? (c + 1.0f) * 0.5f * (float)(Dim - 1)
                         : ((c + 1.0f) * (float)Dim - 1.0f) * 0.5f;
  if (BorderPad) p = (p < 0.0f) ? 0.0f : ((p > (float)(Dim - 1)) ? (float)(Dim - 1) : p);
  return p;
}

// CAI triplane sample (TNNetTriplaneSample forward, TripoSR query_triplane):
// FDst[(point*3 + plane)*FChannels + c] = torch grid_sample (bilinear) of channel
// c of plane `plane` at the point's (x, y), (x, z) or (y, z) times FInvRadius.
// FPlanes is (FWidth, 3*FHeight, FChannels), plane k on rows [k*FHeight,
// (k+1)*FHeight); FPoints is (FPointCount, 3). FBorderPad != 0 clips the pixel
// coordinate (padding_mode='border'), else zero padding. One work-item per
// output float. Coded by Claude (AI).
__kernel void cai_triplane_sample
(
  const int FPointCount,
  const int FWidth,
  const int FHeight,
  const int FChannels,
  const float FInvRadius,
  const int FAlignCorners,
  const int FBorderPad,
  __global const float* FPlanes,
  __global const float* FPoints,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  const int FeatureDepth = 3 * FChannels;
  if (g_id >= FPointCount * FeatureDepth) return;
  const int Point = g_id / FeatureDepth;
  const int Feature = g_id - Point * FeatureDepth;
  const int Plane = Feature / FChannels;
  const int Channel = Feature - Plane * FChannels;
  __global const float* P = FPoints + Point * 3;
  const float px = cai_grid_source_index(P[(Plane == 2) ? 1 : 0] * FInvRadius,
    FWidth, FAlignCorners, FBorderPad);
  const float py = cai_grid_source_index(P[(Plane == 0) ? 1 : 2] * FInvRadius,
    FHeight, FAlignCorners, FBorderPad);
  float acc = 0.0f;
  // Every corner outside (also NaN): the sample is zero. Inside, the int
  // conversions below are bounded.
  if ((px > -1.0f) && (px < (float)FWidth) && (py > -1.0f) && (py < (float)FHeight))
  {
    const float x0f = floor(px);
    const float y0f = floor(py);
    const int x0 = (int)x0f;
    const int y0 = (int)y0f;
    const float fx = px - x0f;
    const float fy = py - y0f;
    const int InX0 = x0 >= 0;
    const int InX1 = x0 + 1 < FWidth;
    const int InY0 = y0 >= 0;
    const int InY1 = y0 + 1 < FHeight;
    const int Base = ((Plane * FHeight + y0) * FWidth + x0) * FChannels + Channel;
    const int RowBelow = Base + FWidth * FChannels;
    if (InX0 && InY0) acc += ((1.0f - fx) * (1.0f - fy)) * FPlanes[Base];
    if (InX1 && InY0) acc += (fx * (1.0f - fy)) * FPlanes[Base + FChannels];
    if (InX0 && InY1) acc += ((1.0f - fx) * fy) * FPlanes[RowBelow];
    if (InX1 && InY1) acc += (fx * fy) * FPlanes[RowBelow + FChannels];
  }
  FDst[g_id] = acc;
}

// The pixel nearest to x in (-1, 2^22), a half going to the even one: adding
// 1.5 * 2^23 leaves the integer in the low mantissa bits (rint() may trap, see
// cai_lower_pixel). The fmax changes no value: it keeps relaxed math from
// merging that constant into the arithmetic that formed x.
static inline int cai_nearest_pixel(const float x)
{
  return as_int(fmax(x, -1.0f) + 12582912.0f) - 0x4B400000;
}

// CAI 3-D grid sample (TNNetGridSample3D forward, torch F.grid_sample on 5-D
// input): FDst[point*FChannels + c] = the trilinear (FNearest: nearest, a half
// rounds to even like torch nearbyint) sample of channel c at the point's
// normalized (x, y, z) in FGrid[point*3..]. FFeatures is (FWidth, FHeight,
// FFrames*FChannels), frame z on depth [z*FChannels, (z+1)*FChannels).
// FBorderPad != 0 clips the coordinate, else zero padding. One work-item per
// output float. Coded by Claude (AI).
__kernel void cai_grid_sample_3d
(
  const int FPointCount,
  const int FWidth,
  const int FHeight,
  const int FFrames,
  const int FChannels,
  const int FNearest,
  const int FAlignCorners,
  const int FBorderPad,
  __global const float* FFeatures,
  __global const float* FGrid,
  __global float* FDst
)
{
  const int g_id = get_global_id(0);
  if (g_id >= FPointCount * FChannels) return;
  const int Point = g_id / FChannels;
  const int Channel = g_id - Point * FChannels;
  __global const float* G = FGrid + Point * 3;
  const float px = cai_grid_source_index(G[0], FWidth, FAlignCorners, FBorderPad);
  const float py = cai_grid_source_index(G[1], FHeight, FAlignCorners, FBorderPad);
  const float pz = cai_grid_source_index(G[2], FFrames, FAlignCorners, FBorderPad);
  const int FrameStride = FChannels;
  const int ColumnStride = FFrames * FChannels;
  const int RowStride = FWidth * ColumnStride;
  float acc = 0.0f;
  // Every corner outside (also NaN): the sample is zero. Inside, the int
  // conversions below are bounded.
  if ((px > -1.0f) && (px < (float)FWidth) && (py > -1.0f) && (py < (float)FHeight) &&
      (pz > -1.0f) && (pz < (float)FFrames))
  {
    if (FNearest)
    {
      const int nx = cai_nearest_pixel(px);
      const int ny = cai_nearest_pixel(py);
      const int nz = cai_nearest_pixel(pz);
      // As unsigned, a negative pixel is past every size.
      if (((uint)nx < (uint)FWidth) && ((uint)ny < (uint)FHeight) &&
          ((uint)nz < (uint)FFrames))
        acc = FFeatures[ny * RowStride + nx * ColumnStride + nz * FrameStride + Channel];
    }
    else
    {
      const int x0 = cai_lower_pixel(px);
      const int y0 = cai_lower_pixel(py);
      const int z0 = cai_lower_pixel(pz);
      const float fx = px - (float)x0;
      const float fy = py - (float)y0;
      const float fz = pz - (float)z0;
      const int InX0 = x0 >= 0;
      const int InX1 = x0 + 1 < FWidth;
      const int InY0 = y0 >= 0;
      const int InY1 = y0 + 1 < FHeight;
      const int InZ0 = z0 >= 0;
      const int InZ1 = z0 + 1 < FFrames;
      const int Base = y0 * RowStride + x0 * ColumnStride + z0 * FrameStride + Channel;
      for (int k = 0; k < 2; k++)
      {
        if (!(k ? InZ1 : InZ0)) continue;
        const float wz = k ? fz : 1.0f - fz;
        const int B = Base + k * FrameStride;
        const int BelowB = B + RowStride;
        if (InX0 && InY0) acc += (wz * (1.0f - fx) * (1.0f - fy)) * FFeatures[B];
        if (InX1 && InY0) acc += (wz * fx * (1.0f - fy)) * FFeatures[B + ColumnStride];
        if (InX0 && InY1) acc += (wz * (1.0f - fx) * fy) * FFeatures[BelowB];
        if (InX1 && InY1) acc += (wz * fx * fy) * FFeatures[BelowB + ColumnStride];
      }
    }
  }
  FDst[g_id] = acc;
}

// TNNetDeformableConv forward im2col: FPatch[((pos * FWeightGroups + wg) *
// FTapCount + tap) * FWeightGroupDepth + cl] = the zero-padded bilinear sample
// of input channel ci = wg * FWeightGroupDepth + cl for tap (fx, fy) of output
// position pos (weight-group-major, so each weight group's slice of a patch
// row is contiguous), shifted by its offset group's (dx, dy) and
// scaled by its mask. Offsets of group g sit at pos * FOffsetDepth + g *
// FOffsetGroupStride + 2 * tap, (dx, dy) when FOffsetDxFirst != 0, else (dy, dx).
// FMaskMode: 0 none, 1 FMask as given, 2 sigmoid(FMask), read at pos *
// FMaskDepth + FMaskFirst + g * FMaskGroupStride + tap. One work-item per
// patch element. Coded by Claude (AI).
__kernel void cai_deformable_im2col
(
  const int FPatchCount,
  const int FOutSizeX,
  const int FInSizeX,
  const int FInSizeY,
  const int FInDepth,
  const int FFeatureSizeX,
  const int FTapCount,
  const int FStride,
  const int FPadding,
  const int FDilationX,
  const int FDilationY,
  const int FGroupDepth,
  const int FWeightGroups,
  const int FWeightGroupDepth,
  const int FOffsetDepth,
  const int FOffsetGroupStride,
  const int FOffsetDxFirst,
  const int FMaskMode,
  const int FMaskDepth,
  const int FMaskFirst,
  const int FMaskGroupStride,
  __global const float* FSrc,
  __global const float* FOffsets,
  __global const float* FMask,
  __global float* FPatch
)
{
  const int id = get_global_id(0);
  if (id >= FPatchCount) return;
  const int cell = id / FWeightGroupDepth;
  const int GroupTap = cell / FTapCount;
  const int tap = cell - GroupTap * FTapCount;
  const int pos = GroupTap / FWeightGroups;
  const int ci = (GroupTap - pos * FWeightGroups) * FWeightGroupDepth +
    (id - cell * FWeightGroupDepth);
  const int oy = pos / FOutSizeX;
  const int ox = pos - oy * FOutSizeX;
  const int fy = tap / FFeatureSizeX;
  const int fx = tap - fy * FFeatureSizeX;
  const int group = ci / FGroupDepth;
  const int offPos = pos * FOffsetDepth + group * FOffsetGroupStride + 2 * tap;
  const float first = FOffsets[offPos];
  const float second = FOffsets[offPos + 1];
  const float dx = FOffsetDxFirst ? first : second;
  const float dy = FOffsetDxFirst ? second : first;
  const float px = (float)(ox * FStride + fx * FDilationX - FPadding) + dx;
  const float py = (float)(oy * FStride + fy * FDilationY - FPadding) + dy;
  const float x0f = floor(px);
  const float y0f = floor(py);
  const int x0 = (int)x0f;
  const int y0 = (int)y0f;
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  const float wx = px - x0f;
  const float wy = py - y0f;
  const int inX0 = (x0 >= 0) && (x0 < FInSizeX);
  const int inX1 = (x1 >= 0) && (x1 < FInSizeX);
  const int inY0 = (y0 >= 0) && (y0 < FInSizeY);
  const int inY1 = (y1 >= 0) && (y1 < FInSizeY);
  float v = 0.0f;
  // Same corner order as NeuralBilinearGatherColumn.
  if (inX0 && inY0) v += (1.0f - wx) * (1.0f - wy) * FSrc[(y0 * FInSizeX + x0) * FInDepth + ci];
  if (inX1 && inY0) v += wx * (1.0f - wy) * FSrc[(y0 * FInSizeX + x1) * FInDepth + ci];
  if (inX0 && inY1) v += (1.0f - wx) * wy * FSrc[(y1 * FInSizeX + x0) * FInDepth + ci];
  if (inX1 && inY1) v += wx * wy * FSrc[(y1 * FInSizeX + x1) * FInDepth + ci];
  if (FMaskMode != 0)
  {
    float m = FMask[pos * FMaskDepth + FMaskFirst + group * FMaskGroupStride + tap];
    if (FMaskMode == 2) m = 1.0f / (1.0f + exp(-m));
    v *= m;
  }
  FPatch[id] = v;
} // end of kernel

// CAI channel gather (TNNetSplitChannels forward). Output element (pos, d) is
// source element (pos, FChannelIdx[d]), so one kernel covers both a contiguous
// channel run and the arbitrary channel list of TNNetSplitChannelEvery. A
// position is an (X,Y) site: both volumes share SizeX/SizeY, so pos indexes the
// same site in each and only the depth stride differs. TNNetSplitChannels only
// dispatches this when the source output is ALREADY resident on the device, so
// nothing is uploaded here and the slice stays on the device until a host reader
// asks for it. Launched 2-D: dim 0 = position, dim 1 = output channel.
// Coded by Claude (AI).
__kernel void cai_split_channels
(
  const int FPositionCount,
  const int FOutDepth,
  const int FInDepth,
  __global const int* FChannelIdx,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int pos = get_global_id(0);
  const int d = get_global_id(1);
  if ((pos >= FPositionCount) || (d >= FOutDepth)) return;
  FDst[pos * FOutDepth + d] = FSrc[pos * FInDepth + FChannelIdx[d]];
}

// CAI depth-axis scatter (TNNetDeepConcat forward). Writes one source into the
// output channels [FDestChannel .. FDestChannel+get_global_size(1)-1], reading
// source channel (d % FInDepth). Two ways to launch it: dim 1 = FInDepth per
// source scatters that source's own contiguous block (the modulo is then an
// identity), and dim 1 = FOutDepth with FDestChannel = 0 tiles ONE source across
// the whole output depth - the broadcast a same-layer source list asks for, in a
// single launch instead of one per replica. TNNetDeepConcat only dispatches this
// when EVERY source output is ALREADY resident on the device, so nothing is
// uploaded here and the result stays on the device until a host reader asks for
// it. Dim 0 is the (X,Y) position: all sources share the output's SizeX/SizeY,
// so pos indexes the same site in each. Coded by Claude (AI).
__kernel void cai_deep_concat
(
  const int FPositionCount,
  const int FOutDepth,
  const int FInDepth,
  const int FDestChannel,
  __global const float* FSrc,
  __global float* FDst
)
{
  const int pos = get_global_id(0);
  const int d = get_global_id(1);
  if (pos >= FPositionCount) return;
  const int outChannel = FDestChannel + d;
  if (outChannel >= FOutDepth) return;
  FDst[pos * FOutDepth + outChannel] = FSrc[pos * FInDepth + (d % FInDepth)];
}

// CAI depth-axis concat fused over ALL sources (TNNetDeepConcat forward with 2,
// 3 or 4 sources). One launch writes every output channel exactly once: the
// source is chosen per channel from the FDepth* split points, which replaces
// cai_deep_concat's one-launch-per-source loop. The source depths sum to
// FOutDepth, so the last source's depth is derived and needs no argument.
// Grid is (FOutDepth, FPositionCount) -- dim 0 is the CHANNEL here, not the
// position as in cai_deep_concat. Dim 0 varies fastest across work-items and
// the channel axis is the contiguous one, so both the read and the write
// coalesce. The nested ?: chains compile to selects, so every work-item follows
// one instruction stream and no wavefront diverges at a split point. A source
// list whose entries are all the same layer needs no special case: the same
// buffer simply binds to every FSrc slot. TNNetDeepConcat only dispatches these
// when EVERY source output is ALREADY resident on the device, so nothing is
// uploaded here and the result stays on the device until a host reader asks for
// it. Coded by Claude (AI).
__kernel void cai_deep_concat2
(
  const int FPositionCount,
  const int FOutDepth,
  const int FDepth0,
  __global const float* FSrc0,
  __global const float* FSrc1,
  __global float* FDst
)
{
  const int d = get_global_id(0);
  const int pos = get_global_id(1);
  if ((d >= FOutDepth) || (pos >= FPositionCount)) return;
  const bool inFirst = (d < FDepth0);
  __global const float* src = inFirst ? FSrc0 : FSrc1;
  const int base = inFirst ? 0 : FDepth0;
  const int inDepth = inFirst ? FDepth0 : (FOutDepth - FDepth0);
  FDst[pos * FOutDepth + d] = src[pos * inDepth + (d - base)];
}

// Three-source form of cai_deep_concat2.
__kernel void cai_deep_concat3
(
  const int FPositionCount,
  const int FOutDepth,
  const int FDepth0,
  const int FDepth1,
  __global const float* FSrc0,
  __global const float* FSrc1,
  __global const float* FSrc2,
  __global float* FDst
)
{
  const int d = get_global_id(0);
  const int pos = get_global_id(1);
  if ((d >= FOutDepth) || (pos >= FPositionCount)) return;
  const int split1 = FDepth0 + FDepth1;
  const bool inFirst = (d < FDepth0);
  const bool inSecond = (d < split1);
  __global const float* src = inFirst ? FSrc0 : (inSecond ? FSrc1 : FSrc2);
  const int base = inFirst ? 0 : (inSecond ? FDepth0 : split1);
  const int inDepth =
    inFirst ? FDepth0 : (inSecond ? FDepth1 : (FOutDepth - split1));
  FDst[pos * FOutDepth + d] = src[pos * inDepth + (d - base)];
}

// Four-source form of cai_deep_concat2.
__kernel void cai_deep_concat4
(
  const int FPositionCount,
  const int FOutDepth,
  const int FDepth0,
  const int FDepth1,
  const int FDepth2,
  __global const float* FSrc0,
  __global const float* FSrc1,
  __global const float* FSrc2,
  __global const float* FSrc3,
  __global float* FDst
)
{
  const int d = get_global_id(0);
  const int pos = get_global_id(1);
  if ((d >= FOutDepth) || (pos >= FPositionCount)) return;
  const int split1 = FDepth0 + FDepth1;
  const int split2 = split1 + FDepth2;
  const bool inFirst = (d < FDepth0);
  const bool inSecond = (d < split1);
  const bool inThird = (d < split2);
  __global const float* src =
    inFirst ? FSrc0 : (inSecond ? FSrc1 : (inThird ? FSrc2 : FSrc3));
  const int base =
    inFirst ? 0 : (inSecond ? FDepth0 : (inThird ? split1 : split2));
  const int inDepth =
    inFirst ? FDepth0 :
      (inSecond ? FDepth1 : (inThird ? FDepth2 : (FOutDepth - split2)));
  FDst[pos * FOutDepth + d] = src[pos * inDepth + (d - base)];
}

// CAI Depthwise Convolution 2-D forward (TNNetDepthwiseConv).
// Coded by Claude (AI).
// A TRUE per-channel convolution: output channel (n*FInDepth + d) reduces ONLY
// over input channel d's FFx*FFy spatial taps (depthwise -- NO cross-channel
// mixing). This replaces the earlier dense-GEMV mapping that computed the full
// (Mult*InDepth) x (NumPos*InDepth) product and read back only the depth-diagonal
// -- an InDepth-fold compute overspend that made the device path far slower than
// the CPU. Here each work-item does exactly its own FFx*FFy MACs, zero waste.
//   Raw[ox,oy, n*InDepth + d] =
//       sum_{cy,cx} FW[n][cy,cx,d] * FX[ox*S+cx*Dil, oy*S+cy*Dil, d]
// FX is the host-padded input copy (SizeX = FInW, depth = FInDepth), so no bounds
// checks are needed (output extents were sized to fit). FW is the Mult neurons'
// weight volumes concatenated, each in its native depth-contiguous raw layout
// (tap (cx,cy), depth d at [(FFx*cy + cx)*FInDepth + d]); neuron n starts at
// n*FFx*FFy*FInDepth. The result is written PRE-activation into FY (the raw
// output); the host applies the activation function afterwards (the depthwise
// conv adds no bias), exactly matching the scalar path. One work-item per output
// element: global size = FOutW * FOutH * (FMult * FInDepth) (dim 0).
__kernel void cai_depthwise_conv2d
(
  const int FOutW,
  const int FOutH,
  const int FInW,
  const int FInDepth,
  const int FMult,
  const int FFx,
  const int FFy,
  const int FStride,
  const int FDilation,
  __global const float* FW,
  __global const float* FX,
  __global float* FY
)
{
  const int gid = get_global_id(0);
  const int FOutDepth = FMult * FInDepth;
  const int total = FOutW * FOutH * FOutDepth;
  if (gid >= total) return;
  const int outd = gid % FOutDepth;
  const int t    = gid / FOutDepth;
  const int ox   = t % FOutW;
  const int oy   = t / FOutW;
  const int n = outd / FInDepth;
  const int d = outd - n * FInDepth;
  const int ix0 = ox * FStride;
  const int iy0 = oy * FStride;
  const int wBase = n * (FFx * FFy) * FInDepth + d; // + tap*FInDepth below
  const int xTapStep = FDilation * FInDepth;
  float acc = 0.0f;
  for (int cy = 0; cy < FFy; cy++)
  {
    const int iy = iy0 + cy * FDilation;
    const int xRow = ((FInW * iy) + ix0) * FInDepth + d;
    const int wRow = wBase + (FFx * cy) * FInDepth;
    for (int cx = 0; cx < FFx; cx++)
      acc = mad(FW[wRow + cx * FInDepth], FX[xRow + cx * xTapStep], acc);
  }
  FY[gid] = acc;
}

// CAI Depthwise Convolution 1-D forward (TNNetDepthwiseConv1D).
// Coded by Claude (AI).
// The 1-D sibling of cai_depthwise_conv2d: a per-channel causal/SAME temporal
// convolution along the sequence (SizeX = time, depth = channel; SizeY = 1).
// Output (t, c) reduces ONLY over channel c's own length-FKsize kernel -- again
// replacing the dense-GEMV-and-discard mapping with one work-item doing exactly
// its FKsize MACs.
//   out[t,c] = (FSuppressBias ? 0 : FBias[c])
//              + sum_kk FW[c*FKsize + kk] * x[t - FOff + kk, c]   (OOB tap -> 0)
// FOff = FKsize-1 for causal, FKsize/2 for centred SAME (resolved on the host).
// FX is the previous layer's output, raw [t*FChannels + c]; OOB taps are skipped
// here (zero-pad) so -- unlike the 2-D path -- NO host pre-padding is needed.
// FW is the C neurons' length-K kernels concatenated [c*FKsize + kk]; FBias holds
// the C per-channel biases. Linear, no activation, matching the scalar path. One
// work-item per output element: global size = FSeqLen * FChannels (dim 0).
__kernel void cai_depthwise_conv1d
(
  const int FSeqLen,
  const int FChannels,
  const int FKsize,
  const int FOff,
  const int FSuppressBias,
  __global const float* FW,
  __global const float* FBias,
  __global const float* FX,
  __global float* FY
)
{
  const int gid = get_global_id(0);
  const int total = FSeqLen * FChannels;
  if (gid >= total) return;
  const int c = gid % FChannels;
  const int t = gid / FChannels;
  float acc = (FSuppressBias == 0) ? FBias[c] : 0.0f;
  const int wBase = c * FKsize;
  for (int kk = 0; kk < FKsize; kk++)
  {
    const int srcT = t - FOff + kk;
    if (srcT < 0 || srcT >= FSeqLen) continue; // zero pad
    acc = mad(FW[wBase + kk], FX[srcT * FChannels + c], acc);
  }
  FY[gid] = acc;
}

// CAI DEPTHWISE 1-D CONVOLUTION, INCREMENTAL DECODE (TNNetDepthwiseConv1D
// inside a decode session). The same causal per-channel sweep as
// cai_depthwise_conv1d, except that the K-1 rows preceding the window are read
// from FHistIn instead of being zero-padded, and this kernel ALSO writes the
// K-1 rows that follow the window into FHistOut -- so the history never travels
// back to the host between tokens.
// Concatenated rows: 0..K-2 are FHistIn, K-1..K-2+FSeqLen are FX. Then
//   out[t,c] = (FSuppressBias ? 0 : FBias[c])
//              + sum_kk FW[c*FKsize + kk] * row(t + kk)[c]
// which is the causal read [t-(K-1) .. t] with FHistIn filling srcT < 0 --
// matching TNNetDepthwiseConv1D.ComputeDecodeCPURange tap for tap.
// FHistOut MUST be a different buffer from FHistIn (the host ping-pongs the
// two): work-items write it while others are still reading FHistIn.
// One work-item per (row, channel) over max(FSeqLen, K-1) rows; a work-item
// past both row counts writes nothing, so no explicit total guard is needed.
__kernel void cai_depthwise_conv1d_decode
(
  const int FSeqLen,
  const int FChannels,
  const int FKsize,
  const int FSuppressBias,
  __global const float* FW,
  __global const float* FBias,
  __global const float* FHistIn,
  __global const float* FX,
  __global float* FY,
  __global float* FHistOut
)
{
  const int gid = get_global_id(0);
  const int c = gid % FChannels;
  const int t = gid / FChannels;
  const int HistLen = FKsize - 1;
  if (t < FSeqLen)
  {
    float acc = (FSuppressBias == 0) ? FBias[c] : 0.0f;
    const int wBase = c * FKsize;
    for (int kk = 0; kk < FKsize; kk++)
    {
      const int srcT = t - HistLen + kk;
      const float xv = (srcT >= 0) ? FX[srcT * FChannels + c]
                                   : FHistIn[(HistLen + srcT) * FChannels + c];
      acc = mad(FW[wBase + kk], xv, acc);
    }
    FY[t * FChannels + c] = acc;
  }
  if (t < HistLen)
  {
    // New history row t is concatenated row FSeqLen + t.
    const int r = FSeqLen + t;
    FHistOut[gid] = (r < HistLen) ? FHistIn[r * FChannels + c]
                                  : FX[(r - HistLen) * FChannels + c];
  }
}

// GATED DELTA-RULE RECURRENCE (TNNetGatedDeltaNet), the token mixer of the
// Qwen3.5 / Qwen3-Next "linear_attention" blocks. ONE WORK-GROUP PER VALUE
// HEAD: the left-to-right scan is sequential in t but strictly per head, so a
// head runs its WHOLE sequence inside one work-group and no cross-work-group
// synchronization is ever needed. Launch 2-D with global (LocalSize,
// FNumVHeads) and local (LocalSize, 1); LocalSize must be a power of two (the
// tree reductions halve it). FScratch is LocalSize + 2*FHeadDimK + FHeadDimV
// floats of __local memory.
//
// Input row t is [ q (Hk*Dk) | k (Hk*Dk) | v (Hv*Dv) | z (Hv*Dv) | b (Hv) |
// a (Hv) ]; the six channel offsets arrive as arguments so this kernel never
// restates the layout. Per t, value head h (key head h / FRep):
//   qn = q * rsqrt(sum(q^2) + eps) * FScale;  kn = k * rsqrt(sum(k^2) + eps)
//   beta  = sigmoid(b);  decay = exp(-exp(min(A_log,30)) * softplus(a+dt_bias))
//   err   = v - decay * (S^T kn)
//   S     = decay * S + kn (x) beta*err
//   o     = S^T qn
//   out   = o * rsqrt(mean(o^2) + eps) * w * silu(z)
// err is folded with the decay so the state is decayed and rewritten in ONE
// pass, and the read-out accumulates from the value just written, so a token
// touches each state element exactly twice: once to read, once to rewrite.
// Lane e owns column e of the (Dk,Dv) state for the whole token, which keeps
// err and o private and makes adjacent lanes read adjacent floats.
//
// FResetState = 1 starts the scan from S = 0 (the full-sequence forward);
// FResetState = 0 carries the resident state bank in, which is what lets an
// incremental decode session step without touching RAM. Forward-only: no per-t
// cache is written, so Backpropagate has nothing to read after this kernel.
// Coded by Claude (AI).
__kernel void cai_gated_delta_net
(
  const int FSeqLen,
  const int FNumVHeads,
  const int FHeadDimK,
  const int FHeadDimV,
  const int FRep,
  const int FInDepth,
  const int FQOff,
  const int FKOff,
  const int FVOff,
  const int FZOff,
  const int FBOff,
  const int FAOff,
  const int FResetState,
  const float FEps,
  const float FScale,
  __global const float* FALog,
  __global const float* FDtBias,
  __global const float* FNormW,
  __global const float* FX,
  __global float* FS,
  __global float* FY,
  __local float* FScratch
)
{
  const int h = get_group_id(1);
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  const int Dk = FHeadDimK;
  const int Dv = FHeadDimV;
  const int kh = h / FRep;
  int s, d, e, i, t;

  __local float* kn = FScratch + lsize;
  __local float* qn = kn + Dk;
  __local float* oloc = qn + Dk;

  __global float* S = FS + (h * Dk) * Dv;
  // ea is invariant across t.
  const float ea = cai_exp_floored(fmin(FALog[h], 30.0f));
  const int qBase = FQOff + kh * Dk;
  const int kBase = FKOff + kh * Dk;
  const int vBase = FVOff + h * Dv;
  const int zBase = FZOff + h * Dv;
  const int yHead = h * Dv;
  const int yStride = FNumVHeads * Dv;

  for (t = 0; t < FSeqLen; t++)
  {
    const int xRow = t * FInDepth;
    float partial;

    // ---- q/k per-head L2 norm; eps INSIDE the squared sum, as HF does it ----
    partial = 0.0f;
    for (i = lid; i < Dk; i += lsize)
    {
      const float qv = FX[xRow + qBase + i];
      partial = mad(qv, qv, partial);
    }
    FScratch[lid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (s = lsize >> 1; s > 0; s >>= 1)
    {
      if (lid < s) FScratch[lid] += FScratch[lid + s];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float qinv = 1.0f / sqrt(FScratch[0] + FEps);
    barrier(CLK_LOCAL_MEM_FENCE);

    partial = 0.0f;
    for (i = lid; i < Dk; i += lsize)
    {
      const float kv = FX[xRow + kBase + i];
      partial = mad(kv, kv, partial);
    }
    FScratch[lid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (s = lsize >> 1; s > 0; s >>= 1)
    {
      if (lid < s) FScratch[lid] += FScratch[lid + s];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float kinv = 1.0f / sqrt(FScratch[0] + FEps);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (i = lid; i < Dk; i += lsize)
    {
      qn[i] = FX[xRow + qBase + i] * qinv * FScale;
      kn[i] = FX[xRow + kBase + i] * kinv;
    }

    // ---- per-head scalar gates: every lane computes them, so no reduction ----
    // Both sides of each select run, so every exp is floored and capped. One
    // exp serves both softplus branches; sp is capped so ea * sp stays finite.
    const float beta = cai_fused_act(FX[xRow + FBOff + h], 2);
    const float pre = FX[xRow + FAOff + h] + FDtBias[h];
    const float ep = cai_exp_floored(fmin(pre, 30.0f));
    const float sp = (pre > 30.0f) ? pre : ((pre < -30.0f) ? ep : log(1.0f + ep));
    const float decay = cai_exp_floored(-ea * fmin(sp, 1e20f));
    // S_{-1} = 0 only at the very first step of a scan that starts from zero.
    const int hasPrev = (t > 0) || (FResetState == 0);
    barrier(CLK_LOCAL_MEM_FENCE);

    // ---- the delta rule, one state column per lane ----
    for (e = lid; e < Dv; e += lsize)
    {
      float acc = 0.0f;
      if (hasPrev)
        for (d = 0; d < Dk; d++) acc = mad(S[d * Dv + e], kn[d], acc);
      const float bk = beta * (FX[xRow + vBase + e] - decay * acc);
      float o = 0.0f;
      for (d = 0; d < Dk; d++)
      {
        const int idx = d * Dv + e;
        const float sn = hasPrev ? mad(decay, S[idx], kn[d] * bk) : (kn[d] * bk);
        S[idx] = sn;
        o = mad(qn[d], sn, o);
      }
      oloc[e] = o;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // ---- gated RMSNorm read-out over the head's Dv columns ----
    partial = 0.0f;
    for (e = lid; e < Dv; e += lsize) partial = mad(oloc[e], oloc[e], partial);
    FScratch[lid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (s = lsize >> 1; s > 0; s >>= 1)
    {
      if (lid < s) FScratch[lid] += FScratch[lid + s];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float rinv = 1.0f / sqrt(FScratch[0] / (float)Dv + FEps);
    const int yRow = t * yStride + yHead;
    for (e = lid; e < Dv; e += lsize)
    {
      const float zv = FX[xRow + zBase + e];
      FY[yRow + e] = oloc[e] * rinv * FNormW[e] * cai_fused_act(zv, 4);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// cai_gated_delta_net in the slab shape: same arguments and results. Launch
// with global (L0, T*FNumVHeads), local (L0, T), L0 a power of two >= Dv, T a
// power of two. Lane (e, s) keeps rows [s*R, s*R+R) of state column e in
// registers for the whole scan, R = ceil(Dk/T) <= CAI_GDN_MAX_SLAB_ROWS, so S
// is read and written once per launch instead of twice per token; the T
// partials of S^T kn and of the read-out are added in local memory. FScratch
// is L0*T + 2*FHeadDimK + T*FHeadDimV floats. A separate kernel because one
// body shared with cai_gated_delta_net made that kernel 2.4x slower on an L4.
// Coded by Claude (AI).
#define CAI_GDN_MAX_SLAB_ROWS 64
__kernel void cai_gated_delta_net_slabs
(
  const int FSeqLen,
  const int FNumVHeads,
  const int FHeadDimK,
  const int FHeadDimV,
  const int FRep,
  const int FInDepth,
  const int FQOff,
  const int FKOff,
  const int FVOff,
  const int FZOff,
  const int FBOff,
  const int FAOff,
  const int FResetState,
  const float FEps,
  const float FScale,
  __global const float* FALog,
  __global const float* FDtBias,
  __global const float* FNormW,
  __global const float* FX,
  __global float* FS,
  __global float* FY,
  __local float* FScratch
)
{
  const int h = get_group_id(1);
  const int e = get_local_id(0);
  const int slab = get_local_id(1);
  const int columnLanes = get_local_size(0);
  const int slabCount = get_local_size(1);
  const int lid = slab * columnLanes + e;
  const int lsize = columnLanes * slabCount;
  const int Dk = FHeadDimK;
  const int Dv = FHeadDimV;
  const int kh = h / FRep;
  const int slabRows = (Dk + slabCount - 1) / slabCount;
  const int slabStart = slab * slabRows;
  const int ownsColumn = (e < Dv);
  int s, d, i, t;
  float kept[CAI_GDN_MAX_SLAB_ROWS];

  __local float* kn = FScratch + lsize;
  __local float* qn = kn + Dk;
  __local float* oloc = qn + Dk;

  __global float* S = FS + (h * Dk) * Dv;
  const float ea = cai_exp_floored(fmin(FALog[h], 30.0f));
  const int qBase = FQOff + kh * Dk;
  const int kBase = FKOff + kh * Dk;
  const int vBase = FVOff + h * Dv;
  const int zBase = FZOff + h * Dv;
  const int yHead = h * Dv;
  const int yStride = FNumVHeads * Dv;

  #pragma unroll
  for (i = 0; i < CAI_GDN_MAX_SLAB_ROWS; i++)
  {
    d = slabStart + i;
    kept[i] = 0.0f;
    if (ownsColumn && (i < slabRows) && (d < Dk) && (FResetState == 0))
      kept[i] = S[d * Dv + e];
  }

  for (t = 0; t < FSeqLen; t++)
  {
    const int xRow = t * FInDepth;
    float partial;

    // ---- q/k per-head L2 norm, as in cai_gated_delta_net ----
    partial = 0.0f;
    for (i = lid; i < Dk; i += lsize)
    {
      const float qv = FX[xRow + qBase + i];
      partial = mad(qv, qv, partial);
    }
    FScratch[lid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (s = lsize >> 1; s > 0; s >>= 1)
    {
      if (lid < s) FScratch[lid] += FScratch[lid + s];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float qinv = 1.0f / sqrt(FScratch[0] + FEps);
    barrier(CLK_LOCAL_MEM_FENCE);

    partial = 0.0f;
    for (i = lid; i < Dk; i += lsize)
    {
      const float kv = FX[xRow + kBase + i];
      partial = mad(kv, kv, partial);
    }
    FScratch[lid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (s = lsize >> 1; s > 0; s >>= 1)
    {
      if (lid < s) FScratch[lid] += FScratch[lid + s];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float kinv = 1.0f / sqrt(FScratch[0] + FEps);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (i = lid; i < Dk; i += lsize)
    {
      qn[i] = FX[xRow + qBase + i] * qinv * FScale;
      kn[i] = FX[xRow + kBase + i] * kinv;
    }

    const float beta = cai_fused_act(FX[xRow + FBOff + h], 2);
    const float pre = FX[xRow + FAOff + h] + FDtBias[h];
    const float ep = cai_exp_floored(fmin(pre, 30.0f));
    const float sp = (pre > 30.0f) ? pre : ((pre < -30.0f) ? ep : log(1.0f + ep));
    const float decay = cai_exp_floored(-ea * fmin(sp, 1e20f));
    const int hasPrev = (t > 0) || (FResetState == 0);
    barrier(CLK_LOCAL_MEM_FENCE);

    // ---- the delta rule: slab partials of S^T kn, then the column total ----
    if (ownsColumn)
    {
      float acc = 0.0f;
      #pragma unroll
      for (i = 0; i < CAI_GDN_MAX_SLAB_ROWS; i++)
      {
        d = slabStart + i;
        if ((i < slabRows) && (d < Dk)) acc = mad(kept[i], kn[d], acc);
      }
      FScratch[slab * Dv + e] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ownsColumn)
    {
      float acc = 0.0f;
      for (i = 0; i < slabCount; i++) acc += FScratch[i * Dv + e];
      const float bk = beta * (FX[xRow + vBase + e] - decay * acc);
      float o = 0.0f;
      #pragma unroll
      for (i = 0; i < CAI_GDN_MAX_SLAB_ROWS; i++)
      {
        d = slabStart + i;
        if ((i < slabRows) && (d < Dk))
        {
          kept[i] = hasPrev ? mad(decay, kept[i], kn[d] * bk) : (kn[d] * bk);
          o = mad(qn[d], kept[i], o);
        }
      }
      oloc[slab * Dv + e] = o;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ownsColumn && (slab == 0))
    {
      float o = oloc[e];
      for (i = 1; i < slabCount; i++) o += oloc[i * Dv + e];
      oloc[e] = o;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // ---- gated RMSNorm read-out over the head's Dv columns ----
    partial = 0.0f;
    for (i = lid; i < Dv; i += lsize) partial = mad(oloc[i], oloc[i], partial);
    FScratch[lid] = partial;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (s = lsize >> 1; s > 0; s >>= 1)
    {
      if (lid < s) FScratch[lid] += FScratch[lid + s];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float rinv = 1.0f / sqrt(FScratch[0] / (float)Dv + FEps);
    const int yRow = t * yStride + yHead;
    for (i = lid; i < Dv; i += lsize)
    {
      const float zv = FX[xRow + zBase + i];
      FY[yRow + i] = oloc[i] * rinv * FNormW[i] * cai_fused_act(zv, 4);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (FSeqLen > 0)
  {
    #pragma unroll
    for (i = 0; i < CAI_GDN_MAX_SLAB_ROWS; i++)
    {
      d = slabStart + i;
      if (ownsColumn && (i < slabRows) && (d < Dk)) S[d * Dv + e] = kept[i];
    }
  }
}

// SELECTIVE-SCAN PROJECTIONS (TNNetSelectiveSSM). ONE WORK-GROUP PER (ROW,
// TOKEN): group (r, t) reduces row r of the stacked [FW0 | FW1 | FW2] matrices
// (FRows0, FRows1, then the rest of dimension 0) against token row t of FX, the
// lanes striding over the FK-long row so a work-group reads its weight row
// contiguously. FScratch is one float per lane; the local size must be a power
// of two. With FSoftplus = 1 the FRows0 rows of FW0 add FBias[r] and return
// softplus(.) - the per-channel step delta. Out row t starts at t*FOutStride.
// Coded by Claude (AI).
__kernel void cai_selective_ssm_project
(
  const int FK,
  const int FRows0,
  const int FRows1,
  const int FInStride,
  const int FOutStride,
  const int FSoftplus,
  __global const float* FW0,
  __global const float* FW1,
  __global const float* FW2,
  __global const float* FBias,
  __global const float* FX,
  __global float* FOut,
  __local float* FScratch
)
{
  const int r = get_group_id(0);
  const int t = get_group_id(1);
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  __global const float* W;
  if (r < FRows0) W = FW0 + r * FK;
  else if (r < FRows0 + FRows1) W = FW1 + (r - FRows0) * FK;
  else W = FW2 + (r - FRows0 - FRows1) * FK;
  __global const float* X = FX + t * FInStride;
  float partial = 0.0f;
  for (int i = lid; i < FK; i += lsize) partial = mad(W[i], X[i], partial);
  FScratch[lid] = partial;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s) FScratch[lid] += FScratch[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0)
  {
    float acc = FScratch[0];
    if ((FSoftplus != 0) && (r < FRows0))
    {
      // Both sides of each select run, so the exp is capped and floored.
      const float pre = acc + FBias[r];
      const float ep = cai_exp_floored(fmin(pre, 30.0f));
      acc = (pre > 30.0f) ? pre : ((pre < -30.0f) ? ep : log(1.0f + ep));
    }
    FOut[t * FOutStride + r] = acc;
  }
}

// JAMBA INNER RMSNORMS (TNNetSelectiveSSM Jamba / falcon_mamba mode). Row t of
// FRaw is [ ts (FDtRank) | B (FNS) | C (FNS) ], FStride floats apart; work-item
// (seg, t) of a (3, SeqLen) launch rewrites segment seg in place as
// v * rsqrt(mean(v^2) + eps) * gain, gain = FGDt / FGB / FGC.
// Coded by Claude (AI).
__kernel void cai_selective_ssm_inner_norm
(
  const int FDtRank,
  const int FNS,
  const int FStride,
  const float FEps,
  __global const float* FGDt,
  __global const float* FGB,
  __global const float* FGC,
  __global float* FRaw
)
{
  const int seg = get_global_id(0);
  const int t = get_global_id(1);
  if (seg > 2) return;
  int n = FNS;
  __global const float* gain = FGB;
  __global float* v = FRaw + t * FStride;
  if (seg == 0) { n = FDtRank; gain = FGDt; }
  else if (seg == 1) v += FDtRank;
  else { v += FDtRank + FNS; gain = FGC; }
  float ss = 0.0f;
  for (int i = 0; i < n; i++) ss = mad(v[i], v[i], ss);
  const float inv = 1.0f / sqrt(ss / (float)n + FEps);
  for (int i = 0; i < n; i++) v[i] = (v[i] * inv) * gain[i];
}

// SELECTIVE SCAN (TNNetSelectiveSSM, Mamba-1 / S6). ONE WORK-ITEM PER CHANNEL
// d: the recurrence is independent across channels and the read-out sums only
// over the channel's own FNS states, so a work-item carries its channel through
// the whole sequence with no barrier and no cross-item reduction. Per t, s:
//   h[d,s] = exp(-delta[t,d]*FExpA[d,s]) * h[d,s] + delta[t,d]*B[t,s']*x[t,d]
//   y[t,d] = sum_s C[t,s']*h[d,s] + FE[d]*x[t,d]
// with s' = d + s when FBCPerChannel (the DState = 1 per-channel gains) and
// s' = s otherwise (B/C shared across channels). delta row t starts at
// t*FDeltaStride, B and C at t*FBCStride + FBOff / FCOff. FH is the (Depth, NS)
// state, read and rewritten in place; FResetState = 1 starts it from zero.
// Coded by Claude (AI).
__kernel void cai_selective_ssm_scan
(
  const int FSeqLen,
  const int FDepth,
  const int FNS,
  const int FBCPerChannel,
  const int FDeltaStride,
  const int FBCStride,
  const int FBOff,
  const int FCOff,
  const int FResetState,
  __global const float* FExpA,
  __global const float* FE,
  __global const float* FDelta,
  __global const float* FBC,
  __global const float* FX,
  __global float* FH,
  __global float* FY
)
{
  const int d = get_global_id(0);
  if (d >= FDepth) return;
  __global float* h = FH + d * FNS;
  __global const float* ea = FExpA + d * FNS;
  const int bcChannel = (FBCPerChannel != 0) ? d : 0;
  const float e = FE[d];
  int s, t;
  if (FResetState != 0)
    for (s = 0; s < FNS; s++) h[s] = 0.0f;
  for (t = 0; t < FSeqLen; t++)
  {
    // sp is capped so sp * ea stays finite (ea <= exp(10)).
    const float sp = fmin(FDelta[t * FDeltaStride + d], 1e20f);
    const float xd = FX[t * FDepth + d];
    const float spxd = sp * xd;
    __global const float* b = FBC + t * FBCStride + FBOff + bcChannel;
    __global const float* c = FBC + t * FBCStride + FCOff + bcChannel;
    float acc = 0.0f;
    for (s = 0; s < FNS; s++)
    {
      const float a = cai_exp_floored(-sp * ea[s]);
      const float hn = mad(a, h[s], spxd * b[s]);
      h[s] = hn;
      acc = mad(c[s], hn, acc);
    }
    FY[t * FDepth + d] = mad(e, xd, acc);
  }
}

// MAMBA-2 SSD SCAN (TNNetMamba2). ONE WORK-ITEM PER d_inner CHANNEL ch for the
// whole sequence: head h = ch / FHeadDim, group g = h / FHeadsPerGroup. Row t of
// FX is [ x (FDInner) | B | C | dt (heads) | gate ], FInDepth floats apart. Per t:
//   dt = softplus(dt_in[h] + dt_bias[h]);  a = exp(-dt * exp(min(A_log[h],30)))
//   h[ch,s] = a * h[ch,s] + dt * B[g,s] * x[ch];  y = sum_s C[g,s]*h[ch,s] + D[h]*x[ch]
// FH is the (FDInner, FNS) state, read and rewritten in place; FResetState = 1
// starts it from zero. y lands in FY (FDInner per token) for the gated norm.
// Coded by Claude (AI).
__kernel void cai_mamba2_scan
(
  const int FSeqLen,
  const int FDInner,
  const int FHeadDim,
  const int FNS,
  const int FHeadsPerGroup,
  const int FInDepth,
  const int FBOff,
  const int FCOff,
  const int FDtOff,
  const int FResetState,
  __global const float* FALog,
  __global const float* FD,
  __global const float* FDtBias,
  __global const float* FX,
  __global float* FH,
  __global float* FY
)
{
  const int ch = get_global_id(0);
  if (ch >= FDInner) return;
  const int h = ch / FHeadDim;
  const int gOff = (h / FHeadsPerGroup) * FNS;
  __global float* st = FH + ch * FNS;
  // A = -exp(A_log) is at most exp(30) in magnitude and dt is capped at 1e20,
  // so dt * A stays finite; PoCL evaluates both sides of every select.
  const float ar = -cai_exp_floored(fmin(FALog[h], 30.0f));
  const float dtBias = FDtBias[h];
  const float dd = FD[h];
  int s, t;
  if (FResetState != 0)
    for (s = 0; s < FNS; s++) st[s] = 0.0f;
  for (t = 0; t < FSeqLen; t++)
  {
    __global const float* row = FX + t * FInDepth;
    const float pre = row[FDtOff + h] + dtBias;
    const float ep = cai_exp_floored(fmin(pre, 30.0f));
    const float dt = fmin((pre > 30.0f) ? pre : ((pre < -30.0f) ? ep : log(1.0f + ep)), 1e20f);
    const float a = cai_exp_floored(dt * ar);
    const float xv = row[ch];
    const float dtxv = dt * xv;
    __global const float* b = row + FBOff + gOff;
    __global const float* c = row + FCOff + gOff;
    float acc = 0.0f;
    for (s = 0; s < FNS; s++)
    {
      const float hn = mad(a, st[s], dtxv * b[s]);
      st[s] = hn;
      acc = mad(c[s], hn, acc);
    }
    FY[t * FDInner + ch] = mad(dd, xv, acc);
  }
}

// MAMBA-2 GATED RMSNORM READ-OUT (TNNetMamba2), in place over FY. ONE
// WORK-GROUP PER (TOKEN t, NORM GROUP g) (group id 1 = t * FNormGroups + g),
// lanes striding over the FDInner / FNormGroups channels of that norm group:
//   z = y * silu(gate);  y = (z * rsqrt(mean(z^2) + eps)) * FNormW
// A lane rewrites the same channels in both passes, so in place is safe.
// FScratch is one float per lane; the local size must be a power of two.
// Coded by Claude (AI).
__kernel void cai_mamba2_gated_norm
(
  const int FDInner,
  const int FNormGroups,
  const int FInDepth,
  const int FGateOff,
  const float FEps,
  __global const float* FNormW,
  __global const float* FX,
  __global float* FY,
  __local float* FScratch
)
{
  const int id = get_group_id(1);
  const int t = id / FNormGroups;
  const int groupLen = FDInner / FNormGroups;
  const int groupOff = (id % FNormGroups) * groupLen;
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  __global const float* gate = FX + t * FInDepth + FGateOff + groupOff;
  __global const float* normW = FNormW + groupOff;
  __global float* y = FY + t * FDInner + groupOff;
  float partial = 0.0f;
  int i;
  for (i = lid; i < groupLen; i += lsize)
  {
    const float z = y[i] * cai_fused_act(gate[i], 4);
    y[i] = z;
    partial = mad(z, z, partial);
  }
  FScratch[lid] = partial;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s) FScratch[lid] += FScratch[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float rstd = 1.0f / sqrt(FScratch[0] / (float)groupLen + FEps);
  for (i = lid; i < groupLen; i += lsize) y[i] = (y[i] * rstd) * normW[i];
}

// PER-CHANNEL SCANS (TNNetTokenShift, TNNetDiagonalSSM, TNNetWKV, driven by
// TNNetChannelScanCL). ONE WORK-ITEM PER CHANNEL c for the whole sequence: the
// recurrence never mixes channels. FY row t starts at t*FChannels. FState is the
// channel's carried decode state, read and rewritten in place; FResetState = 1
// starts it from the fresh-sequence value instead. Coded by Claude (AI).

// y[t] = mix*x[t] + (1-mix)*x[t-1]; the state is x[t-1] (0 for a fresh sequence).
__kernel void cai_token_shift_scan
(
  const int FSeqLen,
  const int FChannels,
  const int FResetState,
  __global const float* FMix,
  __global const float* FX,
  __global float* FState,
  __global float* FY
)
{
  const int c = get_global_id(0);
  if (c >= FChannels) return;
  const float mix = FMix[c];
  const float oneMinusMix = 1.0f - mix;
  float prev = (FResetState != 0) ? 0.0f : FState[c];
  for (int t = 0; t < FSeqLen; t++)
  {
    const float x = FX[t * FChannels + c];
    FY[t * FChannels + c] = mix * x + oneMinusMix * prev;
    prev = x;
  }
  FState[c] = prev;
}

// h = a*h + b*x;  y = c*h + e*x, with a = sigmoid(a_raw) built on the host.
__kernel void cai_diagonal_ssm_scan
(
  const int FSeqLen,
  const int FChannels,
  const int FResetState,
  __global const float* FA,
  __global const float* FB,
  __global const float* FC,
  __global const float* FE,
  __global const float* FX,
  __global float* FState,
  __global float* FY
)
{
  const int c = get_global_id(0);
  if (c >= FChannels) return;
  const float a = FA[c];
  const float b = FB[c];
  const float cc = FC[c];
  const float e = FE[c];
  float h = (FResetState != 0) ? 0.0f : FState[c];
  for (int t = 0; t < FSeqLen; t++)
  {
    const float x = FX[t * FChannels + c];
    h = a * h + b * x;
    FY[t * FChannels + c] = cc * h + e * x;
  }
  FState[c] = h;
}

// RWKV-4 WKV with the running-max stabiliser (TNNetWKV / TNNetCrossWKV). Row t
// of FX is [ k | v ], FChannels each; w = softplus(w_raw) is built on the host.
// FState is [ A | B | Q ], FChannels each; a fresh sequence is A = B = 0,
// Q = -1e30. One of each exp pair is exp(0) = 1, so no denominator reaches 0.
// FGateMode: 0 = FY is wkv_t (FR unread); 1 = FY is sigmoid(r_t) * wkv_t;
// 2 = after the scan, query row i of FY (FQueryLen rows) is sigmoid(r_i) * A/B.
__kernel void cai_wkv_scan
(
  const int FSeqLen,
  const int FChannels,
  const int FResetState,
  __global const float* FW,
  __global const float* FU,
  __global const float* FX,
  __global float* FState,
  __global float* FY,
  __global const float* FR,
  const int FGateMode,
  const int FQueryLen
)
{
  const int c = get_global_id(0);
  if (c >= FChannels) return;
  const float w = FW[c];
  const float u = FU[c];
  const int inDepth = 2 * FChannels;
  float aa = 0.0f;
  float bb = 0.0f;
  float pp = -1e30f;
  if (FResetState == 0)
  {
    aa = FState[c];
    bb = FState[FChannels + c];
    pp = FState[2 * FChannels + c];
  }
  for (int t = 0; t < FSeqLen; t++)
  {
    const float k = FX[t * inDepth + c];
    const float v = FX[t * inDepth + FChannels + c];
    const int outPos = t * FChannels + c;
    const float ww1 = u + k;
    const float q1 = fmax(pp, ww1);
    const float e1 = cai_exp_floored(pp - q1);
    const float e2 = cai_exp_floored(ww1 - q1);
    const float wkv = (e1 * aa + e2 * v) / (e1 * bb + e2);
    if (FGateMode == 0) FY[outPos] = wkv;
    else if (FGateMode == 1) FY[outPos] = cai_fused_act(FR[outPos], 2) * wkv;
    const float ww2 = pp - w;
    const float q2 = fmax(ww2, k);
    const float e3 = cai_exp_floored(ww2 - q2);
    const float e4 = cai_exp_floored(k - q2);
    aa = e3 * aa + e4 * v;
    bb = e3 * bb + e4;
    pp = q2;
  }
  FState[c] = aa;
  FState[FChannels + c] = bb;
  FState[2 * FChannels + c] = pp;
  if (FGateMode == 2)
  {
    // bb > 0 once a key row went in: the scan's last e4 or e3 * bb is positive.
    const float summary = aa / bb;
    for (int i = 0; i < FQueryLen; i++)
    {
      const int outPos = i * FChannels + c;
      FY[outPos] = cai_fused_act(FR[outPos], 2) * summary;
    }
  }
}

// KV-CACHE APPEND FOR THE FUSED MULTI-HEAD ATTENTION DECODE (TNNetFusedSDPA).
// Writes the step's K and V rows - FTokenCnt token rows, one row per KV head
// each - into the cache slots FCacheSlot .. FCacheSlot+FTokenCnt-1. ONE
// WORK-GROUP PER (KV HEAD, TOKEN ROW): dimension 1 of the launch carries
// g*FTokenCnt + t, so the work-groups of one KV head are adjacent and write
// one cache plane; the lanes split the head dimension.
//
// The cache is HEAD-MAJOR: head g's rows are the contiguous block starting at
// g*FCacheMax*FDk, so slot (g*FCacheMax + position) addresses one row and the
// decode kernel below reads each head's key stream contiguously. This is the
// layout TNNetFusedSDPA.AppendRow already writes on the host side.
//
// Token row t starts at t*FXStride in FX and is [ Q (FQW) | K (FKW) | V (FKW) ],
// so head g's key slice starts at t*FXStride + FQW + g*FDk and its value slice
// FKW further on.
// FKW is only that distance, so a source holding every K row and then every V
// row appends with FQW = 0, FXStride = the K width and FKW = rows * K width.
// This kernel and cai_sdpa_decode_split share one command queue and are
// enqueued in that order, so the in-order queue makes the appended rows visible -
// there is no cross-work-group synchronization and none is needed.
// Coded by Claude (AI).
__kernel void cai_sdpa_append_kv
(
  const int FKVHeads,
  const int FTokenCnt,
  const int FDk,
  const int FCacheMax,
  const int FCacheSlot,
  const int FQW,
  const int FKW,
  const int FXStride,
  __global const float* FX,
  __global float* FKCache,
  __global float* FVCache
)
{
  const int gid = get_group_id(1);
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  const int g = gid / FTokenCnt;
  const int t = gid - g * FTokenCnt;
  if (g >= FKVHeads) return;
  const int dst = (g * FCacheMax + FCacheSlot + t) * FDk;
  const int kSrc = t * FXStride + FQW + g * FDk;
  const int vSrc = kSrc + FKW;
  for (int d = lid; d < FDk; d += lsize)
  {
    FKCache[dst + d] = FX[kSrc + d];
    FVCache[dst + d] = FX[vSrc + d];
  }
}

// Cosine-attention pre-pass for TNNetSwinV2WindowAttention: copies the packed
// [ Q | K | V ] rows of FX into FY with the Q and K slices scaled to unit L2
// norm, qn = q / sqrt(sum(q^2) + FEps), and V unchanged. One work-item per
// (token row, slice): global id p carries t*3 + slice. FEps > 0 keeps the
// reciprocal finite on an all-zero row. Shares the flash kernels' queue.
// Coded by Claude (AI).
__kernel void cai_sdpa_qk_l2norm_packed
(
  const int FTokenCnt,
  const int FDk,
  const float FEps,
  __global const float* FX,
  __global float* FY
)
{
  const int p = get_global_id(0);
  if (p >= FTokenCnt * 3) return;
  const int slice = p % 3;
  const int base = p * FDk;
  float invN = 1.0f;
  if (slice < 2)
  {
    float ss = 0.0f;
    for (int d = 0; d < FDk; d++)
    {
      const float v = FX[base + d];
      ss = mad(v, v, ss);
    }
    invN = 1.0f / sqrt(ss + FEps);
  }
  for (int d = 0; d < FDk; d++)
    FY[base + d] = FX[base + d] * invN;
}

// Query pre-pass for TNNetDifferentialAttention: row t of FY is the two query
// heads [Q1, 0 | 0, Q2] (2*FDk floats) built from the [Q | K | V] row of FX,
// so one flash launch with two heads per KV head scores Q1.K1 and Q2.K2.
// Coded by Claude (AI).
__kernel void cai_sdpa_diff_pack_q
(
  const int FTokenCnt,
  const int FDk,
  const int FXStride,
  __global const float* FX,
  __global float* FY
)
{
  const int p = get_global_id(0);
  const int TwoDk = 2 * FDk;
  if (p >= FTokenCnt * TwoDk) return;
  const int t = p / TwoDk;
  const int c = p - t * TwoDk;
  const int HalfDk = FDk >> 1;
  // Column c of head 0 keeps Q[c] below HalfDk; head 1 keeps Q[c - FDk] from HalfDk on.
  const int d = (c < FDk) ? c : (c - FDk);
  const int Keep = (c < FDk) ? (d < HalfDk) : (d >= HalfDk);
  FY[p] = Keep ? FX[t * FXStride + d] : 0.0f;
}

// Differential attention epilogue: FY[t, d] = FPair[t, d] - FLambda *
// FPair[t, FDk + d] over the two-head flash result. Coded by Claude (AI).
__kernel void cai_sdpa_diff_combine
(
  const int FTokenCnt,
  const int FDk,
  const float FLambda,
  __global const float* FPair,
  __global float* FY
)
{
  const int p = get_global_id(0);
  if (p >= FTokenCnt * FDk) return;
  const int t = p / FDk;
  const int PairPos = p + t * FDk;
  FY[p] = FPair[PairPos] - FLambda * FPair[PairPos + FDk];
}

// Query heads a lane scores against one K row at a time in the split-row
// decode kernels: a fixed slab so the accumulators stay in registers. A head
// group wider than this re-reads the K row once per slab. The slab loops clamp
// the head index of every load, so an if-converted lane past the slab's last
// head reads a real row (and discards it) instead of computing on garbage.
#define CAI_SDPA_QSLAB 16

// Per-head reduction over the live rows of the split-row score tile (one row
// of FChunkRows floats per query head, ChunkLive live): SegCount heads per
// pass, one segment of SegLanes lanes (a power of two) per head, a tree inside
// the segment. IsSum selects the sum over the max; Out receives one value per
// head. A macro rather than a function so the barriers sit in the kernel body.
#define CAI_SDPA_HEAD_REDUCE(IsSum, Out) \
  for (qBase = 0; qBase < FGroupSize; qBase += SegCount) \
  { \
    q = qBase + seg; \
    float v = (IsSum) ? 0.0f : -1e30f; \
    if (q < FGroupSize) \
    { \
      __local const float* row = tile + q * FChunkRows; \
      if (IsSum) { for (r = sl; r < ChunkLive; r += SegLanes) v += row[r]; } \
      else       { for (r = sl; r < ChunkLive; r += SegLanes) v = fmax(v, row[r]); } \
    } \
    FScratch[lid] = v; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (s = SegLanes >> 1; s > 0; s >>= 1) \
    { \
      if (sl < s) \
        FScratch[lid] = (IsSum) ? (FScratch[lid] + FScratch[lid + s]) \
                                : fmax(FScratch[lid], FScratch[lid + s]); \
      barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if ((sl == 0) && (q < FGroupSize)) Out[q] = FScratch[lid]; \
    barrier(CLK_LOCAL_MEM_FENCE); \
  }

// SPLIT-ROW CACHED-DECODE ATTENTION, PASS 1, FP32 KV CACHE (TNNetFusedSDPA).
// ONE WORK-GROUP PER (KV HEAD g, TOKEN ROW t, CHUNK c): dimension 1 of the
// launch carries (g*FTokenCnt + t)*FSplits + c. The group holds the
// FGroupSize query rows of head group g in local memory and attends the
// cache rows [ChunkStart, ChunkStart + ChunkLive) of chunk c, where
// ChunkStart = FChunkBase + c*FChunkRows clipped below by the sliding-window
// start jStart = LiveLen - FWindow (FWindow > 0) and ChunkLive is clipped
// above by the causal bound LiveLen = FCacheSlot + t + 1: token row t attends
// up to its OWN slot, so a width-K window agrees with K single-token steps.
//
// PARTIAL STATE. Per query head h = g*FGroupSize + q the group writes, at
// FPartials + ((h*FTokenCnt + t)*FSplits + c)*(FDk + 2):
//   [0] m = the chunk's max score, [1] l = sum over the chunk of exp(s - m),
//   [2 .. FDk+1] acc[d] = sum over the chunk of exp(s - m) * V[j][d].
// A chunk with no live row writes m = -1e30, l = 0 and acc = 0, which
// cai_sdpa_decode_merge weights to zero; chunk 0 of every token row has a
// live row unless the window empties it too.
//
// Launch 2-D with global (LocalSize, FKVHeads*FTokenCnt*FSplits) and local
// (LocalSize, 1); LocalSize must be a power of two. FScratch is
// LocalSize + FGroupSize*FDk + FChunkRows*FGroupSize + 2*FGroupSize floats of
// __local memory: the reduction scratch, the query tile, the score tile
// (head-major, FChunkRows floats per head) and the per-head max and sum.
//
// Phases: (1) lanes split the chunk's rows; a lane reads its K row once, as
// float4 loads, and scores it against every query row of the group, scale and
// the Gemma-2 soft-cap applied, then one segmented tree max per head;
// (2) exp in place on the tile and one segmented tree sum per head; (3) lanes
// split the head dimension, so consecutive lanes read consecutive V elements,
// and accumulate the chunk's rows for every head of the group.
// Coded by Claude (AI).
__kernel void cai_sdpa_decode_split
(
  const int FKVHeads,
  const int FTokenCnt,
  const int FSplits,
  const int FChunkRows,
  const int FChunkBase,
  const int FGroupSize,
  const int FDk,
  const int FCacheMax,
  const int FCacheSlot,
  const int FWindow,
  const int FXStride,
  const float FInvSqrtDk,
  const float FScoreSoftCap,
  const float FInvScoreSoftCap,
  __global const float* FX,
  __global const float* FKCache,
  __global const float* FVCache,
  __global float* FPartials,
  __local float* FScratch
)
{
  const int gid = get_group_id(1);
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  int i, d, d4, r, q, qBase, s;
  const int c = gid % FSplits;
  const int rowPair = gid / FSplits;
  const int t = rowPair % FTokenCnt;
  const int g = rowPair / FTokenCnt;
  if (g >= FKVHeads) return;

  __local float* qloc = FScratch + lsize;
  __local float* tile = qloc + FGroupSize * FDk;
  __local float* headMax = tile + FChunkRows * FGroupSize;
  __local float* headSum = headMax + FGroupSize;

  const int PartialStride = FDk + 2;
  const int PartialRow0 =
    (((g * FGroupSize) * FTokenCnt + t) * FSplits + c) * PartialStride;
  const int PartialHeadStride = FTokenCnt * FSplits * PartialStride;

  const int LiveLen = FCacheSlot + t + 1;
  const int jStart = ((FWindow > 0) && (LiveLen > FWindow))
                     ? (LiveLen - FWindow) : 0;
  int ChunkStart = FChunkBase + c * FChunkRows;
  int ChunkEnd = ChunkStart + FChunkRows;
  if (ChunkStart < jStart) ChunkStart = jStart;
  if (ChunkEnd > LiveLen) ChunkEnd = LiveLen;
  const int ChunkLive = ChunkEnd - ChunkStart;

  if (ChunkLive <= 0)
  {
    for (q = 0; q < FGroupSize; q++)
    {
      __global float* part = FPartials + PartialRow0 + q * PartialHeadStride;
      for (d = lid; d < FDk; d += lsize) part[2 + d] = 0.0f;
      if (lid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
    }
    return;
  }

  const int plane = g * FCacheMax * FDk;
  const int QTileLen = FGroupSize * FDk;
  __global const float* qsrc = FX + t * FXStride + g * QTileLen;
  for (i = lid; i < QTileLen; i += lsize) qloc[i] = qsrc[i];
  barrier(CLK_LOCAL_MEM_FENCE);

  // ---- phase 1: every query row of the group against this lane's K rows ----
  const int Dk4 = FDk >> 2;
  const int DkVecEnd = Dk4 << 2;
  for (r = lid; r < ChunkLive; r += lsize)
  {
    __global const float* krow = FKCache + plane + (ChunkStart + r) * FDk;
    for (qBase = 0; qBase < FGroupSize; qBase += CAI_SDPA_QSLAB)
    {
      const int SlabHeads = min(CAI_SDPA_QSLAB, FGroupSize - qBase);
      const int SlabHeadsM1 = SlabHeads - 1;
      __local const float* qslab = qloc + qBase * FDk;
      float acc[CAI_SDPA_QSLAB];
      #pragma unroll
      for (i = 0; i < CAI_SDPA_QSLAB; i++) acc[i] = 0.0f;
      for (d4 = 0; d4 < Dk4; d4++)
      {
        const float4 k4 = vload4(d4, krow);
        #pragma unroll
        for (i = 0; i < CAI_SDPA_QSLAB; i++)
          if (i < SlabHeads)
            acc[i] += dot(k4, vload4(d4, qslab + min(i, SlabHeadsM1) * FDk));
      }
      for (d = DkVecEnd; d < FDk; d++)
      {
        const float kd = krow[d];
        #pragma unroll
        for (i = 0; i < CAI_SDPA_QSLAB; i++)
          if (i < SlabHeads)
            acc[i] = mad(kd, qslab[min(i, SlabHeadsM1) * FDk + d], acc[i]);
      }
      #pragma unroll
      for (i = 0; i < CAI_SDPA_QSLAB; i++)
        if (i < SlabHeads)
        {
          float sc = acc[i] * FInvSqrtDk;
          if (FScoreSoftCap > 0.0f)
            sc = FScoreSoftCap * cai_tanh(sc * FInvScoreSoftCap);
          tile[(qBase + i) * FChunkRows + r] = sc;
        }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Segment geometry through shifts and masks only: PoCL miscompiles a
  // division of the local id by a run-time value (the work-group then runs
  // as if it had one lane), so no lane index is ever divided here.
  int SegShift = 0;
  while (((2 << SegShift) <= FGroupSize) && ((2 << SegShift) <= lsize)) SegShift++;
  const int SegCount = 1 << SegShift;
  const int SegLanes = lsize >> SegShift;
  const int seg = lid >> ((31 - clz(lsize)) - SegShift);
  const int sl = lid & (SegLanes - 1);
  CAI_SDPA_HEAD_REDUCE(0, headMax)

  // ---- phase 2: shifted exp in place, then the per-head normalizer ----
  for (q = 0; q < FGroupSize; q++)
  {
    __local float* row = tile + q * FChunkRows;
    const float RowMax = headMax[q];
    for (r = lid; r < ChunkLive; r += lsize)
      row[r] = exp(fmax(row[r] - RowMax, -80.0f));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  CAI_SDPA_HEAD_REDUCE(1, headSum)

  // ---- phase 3: the unnormalized value sum, one output dimension per lane ----
  for (d = lid; d < FDk; d += lsize)
  {
    __global const float* vcol = FVCache + plane + ChunkStart * FDk + d;
    for (qBase = 0; qBase < FGroupSize; qBase += CAI_SDPA_QSLAB)
    {
      const int SlabHeads = min(CAI_SDPA_QSLAB, FGroupSize - qBase);
      const int SlabHeadsM1 = SlabHeads - 1;
      __local const float* pslab = tile + qBase * FChunkRows;
      float acc[CAI_SDPA_QSLAB];
      #pragma unroll
      for (i = 0; i < CAI_SDPA_QSLAB; i++) acc[i] = 0.0f;
      for (r = 0; r < ChunkLive; r++)
      {
        const float v = vcol[r * FDk];
        #pragma unroll
        for (i = 0; i < CAI_SDPA_QSLAB; i++)
          if (i < SlabHeads)
            acc[i] = mad(pslab[min(i, SlabHeadsM1) * FChunkRows + r], v, acc[i]);
      }
      #pragma unroll
      for (i = 0; i < CAI_SDPA_QSLAB; i++)
        if (i < SlabHeads)
          FPartials[PartialRow0 + (qBase + i) * PartialHeadStride + 2 + d] = acc[i];
    }
  }
  for (q = lid; q < FGroupSize; q += lsize)
  {
    __global float* part = FPartials + PartialRow0 + q * PartialHeadStride;
    part[0] = headMax[q];
    part[1] = headSum[q];
  }
}

// SPLIT-ROW CACHED-DECODE ATTENTION, PASS 2, BOTH CACHE FORMATS
// (TNNetFusedSDPA). ONE WORK-GROUP PER (QUERY HEAD h, TOKEN ROW t): dimension
// 1 of the launch carries h*FTokenCnt + t. Merges the FSplits partial states
// pass 1 wrote for (h, t) - layout as cai_sdpa_decode_split states - by
// log-sum-exp: M = max of the chunk maxima, w_c = exp(m_c - M) or 0 for a
// chunk with l_c = 0, L = sum of l_c*w_c, and Y[t][h*FDk + d] =
// sum of w_c*acc_c[d] / L, zero when L = 0 as the host path does. FHasSinks
// adds head h's sink logit s = FSinkLogits[h] once: M also covers s and L
// gains exp(s - M), with no value row (gpt-oss attention sinks).
// Launch 2-D with global (LocalSize, FQHeads*FTokenCnt) and local
// (LocalSize, 1); LocalSize a power of two. FScratch is LocalSize + FSplits
// floats of __local memory: the reduction scratch, then the chunk weights.
// Coded by Claude (AI).
__kernel void cai_sdpa_decode_merge
(
  const int FQHeads,
  const int FTokenCnt,
  const int FSplits,
  const int FDk,
  const int FYStride,
  __global const float* FPartials,
  __global float* FY,
  __global const float* FSinkLogits,
  const int FHasSinks,
  __local float* FScratch
)
{
  const int gid = get_group_id(1);
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  int s, c, d;
  const int h = gid / FTokenCnt;
  const int t = gid - h * FTokenCnt;
  if (h >= FQHeads) return;

  __local float* weight = FScratch + lsize;
  const int PartialStride = FDk + 2;
  __global const float* part = FPartials + gid * FSplits * PartialStride;

  float m = -1e30f;
  for (c = lid; c < FSplits; c += lsize) m = fmax(m, part[c * PartialStride]);
  FScratch[lid] = m;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s) FScratch[lid] = fmax(FScratch[lid], FScratch[lid + s]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float SinkLogit = FHasSinks ? FSinkLogits[h] : -1e30f;
  const float MaxScore = fmax(FScratch[0], SinkLogit);
  barrier(CLK_LOCAL_MEM_FENCE);

  float partial = 0.0f;
  for (c = lid; c < FSplits; c += lsize)
  {
    const float ChunkSum = part[c * PartialStride + 1];
    // The exponent is clamped so an empty chunk's m = -1e30 never reaches exp:
    // its weight is forced to zero below whatever exp would have returned.
    const float w = (ChunkSum > 0.0f)
      ? exp(fmax(part[c * PartialStride] - MaxScore, -80.0f)) : 0.0f;
    weight[c] = w;
    partial += ChunkSum * w;
  }
  FScratch[lid] = partial;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (s = lsize >> 1; s > 0; s >>= 1)
  {
    if (lid < s) FScratch[lid] += FScratch[lid + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float SumExp = FScratch[0]
    + (FHasSinks ? exp(fmax(SinkLogit - MaxScore, -80.0f)) : 0.0f);
  const float InvSumExp = (SumExp > 0.0f) ? (1.0f / SumExp) : 0.0f;

  const int yBase = t * FYStride + h * FDk;
  for (d = lid; d < FDk; d += lsize)
  {
    float acc = 0.0f;
    for (c = 0; c < FSplits; c++)
      acc = mad(weight[c], part[c * PartialStride + 2 + d], acc);
    FY[yBase + d] = acc * InvSumExp;
  }
}

// acc + dot(a, b) as four chained mads.
static inline float cai_flash_mad_dot4(const float4 a, const float4 b,
  const float acc)
{
  return mad(a.s3, b.s3, mad(a.s2, b.s2,
    mad(a.s1, b.s1, mad(a.s0, b.s0, acc))));
}

// FLASH ATTENTION OVER THE KV CACHE (TNNetFusedSDPA): the arguments of
// cai_sdpa_flash and cai_sdpa_flash_int8 before and after their cache
// arguments (FColChunk: output columns per work-group, a multiple of 4 up to
// 256; FKeySplits > 1 writes partials; FBiasLen > 0, which needs FGroupSize 1,
// adds FScoreBias[FBiasBase + g*FBiasHeadStride + t*FBiasRowStride + key]
// to each score of head g, or with FBiasKeyWidth W > 0 the decomposed bias of
// key = kh*W + kw: entries kh and FBiasRowStride - W + kw of that bias row;
// FHasBiasPlaneBase replaces g*FBiasHeadStride by FBiasPlaneBase[g], so
// planes can share tables; FHasSinks adds exp(FSinkLogits[h]) to head h's
// normalizer, in the merge when FKeySplits > 1).
#define CAI_FLASH_LEADING_PARAMS \
  const int FKVHeads, const int FGroupSize, const int FTokenCnt, \
  const int FDk, const int FCacheMax, const int FKeyBase, \
  const int FMaskMode, const int FWindow, const int FKeySplits, \
  const int FSplitKeys, const int FSpanBase, const int FColChunk, \
  const int FXStride, const int FYStride, const float FInvSqrtDk, \
  const float FScoreSoftCap, const float FInvScoreSoftCap, \
  __global const float* FX, __global const int* FRowKeyEnds
#define CAI_FLASH_TRAILING_PARAMS \
  __global float* FY, __global float* FPartials, __local float4* FScratch, \
  __global const float* FScoreBias, const int FBiasBase, \
  const int FBiasRowStride, const int FBiasLen, const int FBiasHeadStride, \
  const int FBiasKeyWidth, __global const float* FSinkLogits, \
  const int FHasSinks, __global const int* FBiasPlaneBase, \
  const int FHasBiasPlaneBase

// Key lane 0..15 and row lane: a warp spans 8 key by 4 row lanes. Shifts
// only: PoCL miscompiles a lane id divided by a run-time value.
#define CAI_FLASH_KEY_LANE(lid) (((lid) & 7) | (((lid) >> 2) & 8))
#define CAI_FLASH_ROW_LANE(lid) ((((lid) >> 3) & 3) | (((lid) >> 6) << 2))

// Token row t's cache rows [lo, hi): hi = FKeyBase + (FTokenCnt, t + 1 or
// FRowKeyEnds[t]) by FMaskMode 0/1/2; lo = max(0, hi - FWindow) if FWindow > 0.
static inline int2 cai_flash_key_range(const int t, const int FTokenCnt,
  const int FKeyBase, const int FMaskMode, const int FWindow,
  __global const int* FRowKeyEnds)
{
  const int KeyHi = FKeyBase + ((FMaskMode == 1) ? (t + 1)
    : ((FMaskMode == 2) ? FRowKeyEnds[t] : FTokenCnt));
  return (int2)((FWindow > 0) ? max(0, KeyHi - FWindow) : 0, KeyHi);
}

// Token row t and group head q of packed row Row0 + r = t*FGroupSize + q;
// Row0 is uniform, so no lane-derived value is divided.
static inline int2 cai_flash_row_token_head(const int Row0, const int r,
  const int FGroupSize)
{
  int t = Row0 / FGroupSize;
  int q = Row0 - t * FGroupSize + r;
  while (q >= FGroupSize)
  {
    q -= FGroupSize;
    t++;
  }
  return (int2)(t, q);
}

// Writes row r (packed row Row0 + r = t*FGroupSize + q) of the X offset, out
// offset (Y, or split Split's partial acc[0]), lo and hi tables; dead: -1, -1, 0, 0.
static inline void cai_flash_row_entry(__local int* RowTable, const int Br,
  const int r, const int Row0, const int g, const int Split,
  const int FKeySplits, const int FGroupSize, const int FTokenCnt,
  const int FDk, const int FXStride, const int FYStride, const int FKeyBase,
  const int FMaskMode, const int FWindow, __global const int* FRowKeyEnds)
{
  const int2 TokenHead = cai_flash_row_token_head(Row0, r, FGroupSize);
  const int t = TokenHead.x;
  const int q = TokenHead.y;
  int XOffset = -1, YOffset = -1;
  int2 KeyRange = (int2)(0, 0);
  if (t < FTokenCnt)
  {
    const int h = g * FGroupSize + q;
    XOffset = t * FXStride + h * FDk;
    YOffset = (FKeySplits > 1)
      ? ((h * FTokenCnt + t) * FKeySplits + Split) * (FDk + 2) + 2
      : t * FYStride + h * FDk;
    KeyRange = cai_flash_key_range(t, FTokenCnt, FKeyBase, FMaskMode, FWindow,
      FRowKeyEnds);
  }
  RowTable[r] = XOffset;
  RowTable[Br + r] = YOffset;
  RowTable[2 * Br + r] = KeyRange.x;
  RowTable[3 * Br + r] = KeyRange.y;
}

// Min lo, max hi, max lo and min hi over the tile's live rows; every lane
// computes them alike, so the key loop bounds are uniform.
static inline int4 cai_flash_tile_bounds(const int Br, const int Row0,
  const int FGroupSize, const int FTokenCnt, const int FKeyBase,
  const int FMaskMode, const int FWindow, __global const int* FRowKeyEnds)
{
  const int FirstToken = Row0 / FGroupSize;
  const int LastToken =
    (min(Row0 + Br, FTokenCnt * FGroupSize) - 1) / FGroupSize;
  int4 Bounds = (int4)(0x7fffffff, 0, 0, 0x7fffffff);
  for (int t = FirstToken; t <= LastToken; t++)
  {
    const int2 KeyRange = cai_flash_key_range(t, FTokenCnt, FKeyBase,
      FMaskMode, FWindow, FRowKeyEnds);
    Bounds = (int4)(min(Bounds.x, KeyRange.x), max(Bounds.y, KeyRange.y),
      max(Bounds.z, KeyRange.x), min(Bounds.w, KeyRange.y));
  }
  return Bounds;
}

// The keys [lo, hi) a work-group visits: the tile's range, cut to split
// Split's FSplitKeys keys counted from FSpanBase, the step's lowest lo.
static inline int2 cai_flash_loop_range(const int4 TileBounds, const int Split,
  const int FKeySplits, const int FSplitKeys, const int FSpanBase)
{
  if (FKeySplits <= 1) return (int2)(TileBounds.x, TileBounds.y);
  const int SplitLo = FSpanBase + Split * FSplitKeys;
  return (int2)(max(TileBounds.x, SplitLo),
    min(TileBounds.y, SplitLo + FSplitKeys));
}

// The float4 at column d (< Cols) of Row, zero from Cols on; Aligned (Cols and
// the row start multiples of 4) takes one vector load.
static inline float4 cai_flash_load4(__global const float* Row, const int d,
  const int Cols, const int Aligned)
{
  if (Aligned) return *((__global const float4*)(Row + d));
  const int MaxColPos = Cols - 1;
  const float4 v = (float4)(Row[min(d, MaxColPos)],
    Row[min(d + 1, MaxColPos)], Row[min(d + 2, MaxColPos)],
    Row[min(d + 3, MaxColPos)]);
  return (float4)(v.s0, (d + 1 < Cols) ? v.s1 : 0.0f,
    (d + 2 < Cols) ? v.s2 : 0.0f, (d + 3 < Cols) ? v.s3 : 0.0f);
}

// The same over int8 codes, as floats (exact for |code| <= 127).
static inline float4 cai_flash_load_codes4(__global const char* Row,
  const int d, const int Cols, const int Aligned)
{
  if (Aligned || (d + 4 <= Cols)) return convert_float4(vload4(0, Row + d));
  const int MaxColPos = Cols - 1;
  const float4 v = (float4)(Row[min(d, MaxColPos)],
    Row[min(d + 1, MaxColPos)], Row[min(d + 2, MaxColPos)],
    Row[min(d + 3, MaxColPos)]);
  return (float4)(v.s0, (d + 1 < Cols) ? v.s1 : 0.0f,
    (d + 2 < Cols) ? v.s2 : 0.0f, (d + 3 < Cols) ? v.s3 : 0.0f);
}

// Stages float4 columns [0, Cols4) from Col0 of Rows query rows into Tile; a
// dead row reads row 0 (always live) and stores zero, so no load leaves X.
static inline void cai_flash_stage_queries(__global const float* FX,
  __local const int* XOffsets, const int Col0, const int Rows,
  const int Cols4, const int FDk, const int Aligned, __local float4* Tile,
  const int TileStride4, const int lid, const int Lanes)
{
  const int LiveOffset = XOffsets[0];
  for (int r = lid >> 4; r < Rows; r += Lanes >> 4)
  {
    const int XOffset = XOffsets[r];
    __global const float* Row = FX + max(XOffset, LiveOffset) + Col0;
    for (int c = lid & 15; c < Cols4; c += 16)
    {
      const float4 v = cai_flash_load4(Row, c << 2, FDk - Col0, Aligned);
      Tile[r * TileStride4 + c] = (XOffset >= 0) ? v : (float4)(0.0f);
    }
  }
}

// The same for Rows cache rows from Src; rows from RowsLive (>= 1) on read the
// last live row and store zero. The _codes twin reads int8 codes.
#define CAI_FLASH_STAGE_ROWS(Name, SrcType, Load) \
static inline void Name(__global const SrcType* Src, \
  const int Col0, const int Rows, const int RowsLive, const int Cols4, \
  const int FDk, const int Aligned, __local float4* Tile, \
  const int TileStride4, const int lid, const int Lanes) \
{ \
  for (int r = lid >> 4; r < Rows; r += Lanes >> 4) \
  { \
    __global const SrcType* Row = Src + min(r, RowsLive - 1) * FDk + Col0; \
    for (int c = lid & 15; c < Cols4; c += 16) \
    { \
      const float4 v = Load(Row, c << 2, FDk - Col0, Aligned); \
      Tile[r * TileStride4 + c] = (r < RowsLive) ? v : (float4)(0.0f); \
    } \
  } \
}
CAI_FLASH_STAGE_ROWS(cai_flash_stage_keys, float, cai_flash_load4)
CAI_FLASH_STAGE_ROWS(cai_flash_stage_codes, char, cai_flash_load_codes4)

// Dot * ScoreScale, soft-capped, or -1e30 when Key is outside [KeyLo, KeyHi)
// and the tile is not Interior (all its keys live for all rows).
static inline float cai_flash_score(const float Dot, const int Key,
  const int KeyLo, const int KeyHi, const int Interior,
  const float ScoreScale, const float FScoreSoftCap,
  const float FInvScoreSoftCap)
{
  float sc = Dot * ScoreScale;
  if (FScoreSoftCap > 0.0f) sc = FScoreSoftCap * cai_tanh(sc * FInvScoreSoftCap);
  return (Interior || ((Key >= KeyLo) && (Key < KeyHi))) ? sc : -1e30f;
}

// Score plus the bias of tile key KeyInTile (bias row BiasRow, tile start
// (KtH, KtW) in key rows/columns), indices clamped into the table, when FBiasLen > 0.
static inline float cai_flash_add_bias(const float Score,
  __global const float* FScoreBias, const int BiasRow, const int Kt,
  const int KeyInTile, const int KtH, const int KtW, const float InvKeyWidth,
  const int FBiasRowStride, const int FBiasLen, const int FBiasKeyWidth)
{
  if (FBiasLen <= 0) return Score;
  const int MaxBiasPos = max(FBiasLen - 1, 0);
  float Bias;
  if (FBiasKeyWidth > 0)
  {
    /* Shifts and a float quotient only: no lane value is divided. */
    int KeyCol = KtW + KeyInTile;
    int KeyRow = (int)((float)KeyCol * InvKeyWidth);
    KeyCol -= KeyRow * FBiasKeyWidth;
    if (KeyCol >= FBiasKeyWidth) { KeyCol -= FBiasKeyWidth; KeyRow++; }
    if (KeyCol < 0) { KeyCol += FBiasKeyWidth; KeyRow--; }
    Bias = FScoreBias[clamp(BiasRow + KtH + KeyRow, 0, MaxBiasPos)]
      + FScoreBias[clamp(BiasRow + FBiasRowStride - FBiasKeyWidth + KeyCol, 0,
        MaxBiasPos)];
  }
  else Bias = FScoreBias[clamp(BiasRow + Kt + KeyInTile, 0, MaxBiasPos)];
  /* A biased score at or below -1e8 is a masked key, as on the host. */
  const float Biased = Score + Bias;
  return (Biased > -1e8f) ? Biased : -1e30f;
}

// exp(Score - RowMax) in [exp(-80), 1], and exactly 0 for a masked key.
static inline float cai_flash_prob(const float Score, const float RowMax)
{
  return (Score > -1e29f) ? exp(clamp(Score - RowMax, -80.0f, 0.0f)) : 0.0f;
}

// 1 / the normalizer of a row with sum l = RowTotal at max m = RowMaxScore:
// with a sink logit s, (l + exp(s - m)) rescaled to max(m, s); 0 for l = 0
// without one.
static inline float cai_flash_inv_row_total(const float RowTotal,
  const float RowMaxScore, const int FHasSinks, const float SinkLogit)
{
  if (!FHasSinks) return (RowTotal > 0.0f) ? (1.0f / RowTotal) : 0.0f;
  const float MaxScore = fmax(RowMaxScore, SinkLogit);
  const float Rescale = exp(fmax(RowMaxScore - MaxScore, -80.0f));
  return Rescale /
    (RowTotal * Rescale + exp(fmax(SinkLogit - MaxScore, -80.0f)));
}

// The largest of a row's 16 partials and Running.
static inline float cai_flash_max16(__local const float4* Part,
  const float Running)
{
  const float4 m4 = fmax(fmax(Part[0], Part[1]), fmax(Part[2], Part[3]));
  return fmax(Running, fmax(fmax(m4.s0, m4.s1), fmax(m4.s2, m4.s3)));
}

// The sum of a row's 16 partials.
static inline float cai_flash_sum16(__local const float4* Part)
{
  const float4 s4 = (Part[0] + Part[1]) + (Part[2] + Part[3]);
  return (s4.s0 + s4.s1) + (s4.s2 + s4.s3);
}

// Writes the float4 y at column c of Row, clipped to Cols columns.
static inline void cai_flash_store4(__global float* Row, const int c,
  const int Cols, const float4 y)
{
  if (c < Cols) Row[c] = y.s0;
  if (c + 1 < Cols) Row[c + 1] = y.s1;
  if (c + 2 < Cols) Row[c + 2] = y.s2;
  if (c + 3 < Cols) Row[c + 3] = y.s3;
}

// Copies output tile rows up to MaxRowPos to columns ColBase.. (Cols4 float4,
// clipped to FDk) of Out in a loop that is not unrolled (PoCL 5.0 mis-addresses
// several divergent stores in an unrolled pass); Partials with ColBase 0 also
// writes each row's max and sum before its acc[0].
static inline void cai_flash_copy_out(__local const float4* Tile,
  const int TileStride4, __local const int* OutOffsets,
  __local const float4* RowPart, __local const float* RowMax, const int Br,
  const int MaxRowPos, const int ColBase, const int Cols4, const int FDk,
  const int Partials, __global float* Out, const int lid, const int Lanes)
{
  for (int r = lid >> 4; r < Br; r += Lanes >> 4)
  {
    const int OutOffset = OutOffsets[r];
    if (Partials && (ColBase == 0) && (r <= MaxRowPos) && ((lid & 15) == 0))
    {
      Out[OutOffset - 2] = RowMax[r];
      Out[OutOffset - 1] = cai_flash_sum16(RowPart + r * 4);
    }
    for (int c = lid & 15; c < Cols4; c += 16)
      if (r <= MaxRowPos)
        cai_flash_store4(Out + OutOffset + ColBase, c << 2, FDk - ColBase,
          Tile[r * TileStride4 + c]);
  }
}

// Component e (0..3, a compile-time constant after unrolling) of v.
#define CAI_FLASH_LANE4(v, e) \
  (((e) == 0) ? (v).s0 : (((e) == 1) ? (v).s1 : (((e) == 2) ? (v).s2 : (v).s3)))

// Lanes per work-group, key rows per tile, and the row slots of S and O one
// lane owns.
#define CAI_FLASH_LANES 256
#define CAI_FLASH_KEY_TILE 64
#define CAI_FLASH_SLOTS 4

// The FP32 cache has no row scales.
#define CAI_FLASH_NO_SCALES(kt, KeysLive)
#define CAI_FLASH_UNIT_SCALE(Key) 1.0f
// The int8 cache: the tile's K then V row scales after the row table (zero
// past KeysLive), counted in FusedSDPAFlashTiles for this kernel only.
#define CAI_FLASH_INT8_SCALE_TILE ((__local float*)(RowTable + 4 * Br))
#define CAI_FLASH_STAGE_INT8_SCALES(kt, KeysLive) \
  if (lid < CAI_FLASH_KEY_TILE) \
  { \
    const int ScaleRow = g * FCacheMax + kt + min(lid, KeysLive - 1); \
    CAI_FLASH_INT8_SCALE_TILE[lid] = \
      (lid < KeysLive) ? FKScales[ScaleRow] : 0.0f; \
    CAI_FLASH_INT8_SCALE_TILE[CAI_FLASH_KEY_TILE + lid] = \
      (lid < KeysLive) ? FVScales[ScaleRow] : 0.0f; \
  }
#define CAI_FLASH_K_SCALE(Key) CAI_FLASH_INT8_SCALE_TILE[Key]
#define CAI_FLASH_V_SCALE(Key) \
  CAI_FLASH_INT8_SCALE_TILE[CAI_FLASH_KEY_TILE + (Key)]

// Tiles as FusedSDPAFlashTiles; the macro arguments name the cache format
// (int8: K scale on the dot, V scale on p, l sums unscaled p). Claude (AI).
#define CAI_FLASH_BODY(KVType, KSrc, VSrc, Stage, StageScales, KScaleAt, \
  VScaleAt) \
{ \
  const int lid = get_local_id(0); \
  const int sx = CAI_FLASH_KEY_LANE(lid); \
  const int sy = CAI_FLASH_ROW_LANE(lid); \
  int i, j, e, d4, c4, kt, sl, vs; \
  const int Lanes = CAI_FLASH_LANES; \
  const int RowLanes = Lanes >> 4; \
  const int Dk4 = (FDk + 3) & ~3; \
  /* Q.K^T runs over all of Dk; V and O over this work-group's column chunk, \
     whose nominal width ColChunk4 sets the tiles of every work-group. */ \
  const int ColChunk4 = (min(FColChunk, FDk) + 3) & ~3; \
  const int Br = (ColChunk4 <= 128) ? 64 : 32; \
  const int Ds = (Dk4 <= 72) ? Dk4 : 64; \
  const int Bv = (ColChunk4 <= 72) ? 64 : ((ColChunk4 <= 128) ? 32 : 16); \
  const int OutColShift = (Br == 64) ? 4 : 5; \
  const int OutColLanes = 1 << OutColShift; \
  const int OutRowLanes = Lanes >> OutColShift; \
  const int ox = lid & (OutColLanes - 1); \
  const int oy = lid >> OutColShift; \
  const int RowTiles = (FTokenCnt * FGroupSize + Br - 1) / Br; \
  const int ColChunks = (FDk + FColChunk - 1) / FColChunk; \
  const int TileId = get_group_id(1) / (FKeySplits * ColChunks); \
  const int SplitChunk = get_group_id(1) - TileId * FKeySplits * ColChunks; \
  const int Split = SplitChunk / ColChunks; \
  const int ColBase = (SplitChunk - Split * ColChunks) * FColChunk; \
  const int MaxCol4Pos = \
    ((min(FColChunk, FDk - ColBase) + 3) >> 2) - 1; \
  const int g = TileId / RowTiles; \
  if (g >= FKVHeads) return; \
  const int Row0 = (TileId - g * RowTiles) * Br; \
  const int SliceStride4 = (Ds >> 2) + 1; \
  const int VStride4 = (ColChunk4 >> 2) + 1; \
  const int PStride4 = (CAI_FLASH_KEY_TILE >> 2) + 1; \
  __local float4* RegionA = FScratch; \
  __local float4* RegionB = \
    RegionA + max(Br * SliceStride4, Bv * VStride4); \
  __local float4* RowPart = \
    RegionB + max(CAI_FLASH_KEY_TILE * SliceStride4, Br * PStride4); \
  __local float* PTileF = (__local float*)RegionB; \
  __local float* RowPartF = (__local float*)RowPart; \
  __local float* RowScale = RowPartF + Br * 16; \
  __local float* RowMax = RowScale + Br; \
  __local int* RowTable = (__local int*)(RowMax + Br); \
 \
  float4 o[CAI_FLASH_SLOTS][2]; \
  float m[CAI_FLASH_SLOTS], l[CAI_FLASH_SLOTS]; \
  _Pragma("unroll") \
  for (i = 0; i < CAI_FLASH_SLOTS; i++) \
  { \
    o[i][0] = (float4)(0.0f); \
    o[i][1] = (float4)(0.0f); \
    m[i] = -1e30f; \
    l[i] = 0.0f; \
  } \
 \
  if (lid < Br) \
    cai_flash_row_entry(RowTable, Br, lid, Row0, g, Split, FKeySplits, \
      FGroupSize, FTokenCnt, FDk, FXStride, FYStride, FKeyBase, FMaskMode, \
      FWindow, FRowKeyEnds); \
  const int4 TileBounds = cai_flash_tile_bounds(Br, Row0, FGroupSize, \
    FTokenCnt, FKeyBase, FMaskMode, FWindow, FRowKeyEnds); \
  const int2 LoopRange = cai_flash_loop_range(TileBounds, Split, FKeySplits, \
    FSplitKeys, FSpanBase); \
  const int LoopLo = LoopRange.x; \
  const int LoopHi = LoopRange.y; \
  const int TileMaxLo = TileBounds.z; \
  const int InteriorHi = min(TileBounds.w, LoopHi); \
  barrier(CLK_LOCAL_MEM_FENCE); \
  const int MaxRowPos = FTokenCnt * FGroupSize - 1 - Row0; \
  const int KAligned = (FDk & 3) == 0; \
  const int QAligned = KAligned && ((FXStride & 3) == 0); \
  const int BiasKeyDivisor = max(FBiasKeyWidth, 1); \
  const int BiasPlaneOfs = FHasBiasPlaneBase ? FBiasPlaneBase[g] \
    : g * FBiasHeadStride; \
  const float InvKeyWidth = 1.0f / (float)BiasKeyDivisor; \
  const int Slices = (Dk4 + Ds - 1) / Ds; \
  __global const KVType* KPlane = KSrc + g * FCacheMax * FDk; \
  __global const KVType* VPlane = VSrc + g * FCacheMax * FDk; \
 \
  for (kt = LoopLo; kt < LoopHi; kt += CAI_FLASH_KEY_TILE) \
  { \
    const int KeysLive = min(CAI_FLASH_KEY_TILE, LoopHi - kt); \
    const int Interior = (kt >= TileMaxLo) \
      && (kt + CAI_FLASH_KEY_TILE <= InteriorHi); \
    const int KtH = kt / BiasKeyDivisor; \
    const int KtW = kt - KtH * BiasKeyDivisor; \
    float s[CAI_FLASH_SLOTS][4]; \
    _Pragma("unroll") \
    for (i = 0; i < CAI_FLASH_SLOTS; i++) \
      _Pragma("unroll") \
      for (j = 0; j < 4; j++) s[i][j] = 0.0f; \
 \
    for (sl = 0; sl < Slices; sl++) \
    { \
      const int Col0 = sl * Ds; \
      const int SliceCols4 = min(Ds, Dk4 - Col0) >> 2; \
      /* The previous slice's dot (or the previous tile's P.V) is finished \
         before the Q and K slices overwrite regions A and B. */ \
      barrier(CLK_LOCAL_MEM_FENCE); \
      cai_flash_stage_queries(FX, RowTable, Col0, Br, SliceCols4, FDk, \
        QAligned, RegionA, SliceStride4, lid, Lanes); \
      Stage(KPlane + kt * FDk, Col0, CAI_FLASH_KEY_TILE, KeysLive, \
        SliceCols4, FDk, KAligned, RegionB, SliceStride4, lid, Lanes); \
      if (sl == 0) { StageScales(kt, KeysLive) } \
      barrier(CLK_LOCAL_MEM_FENCE); \
      for (d4 = 0; d4 < SliceCols4; d4++) \
      { \
        float4 kv[4]; \
        _Pragma("unroll") \
        for (j = 0; j < 4; j++) \
          kv[j] = RegionB[(sx + 16 * j) * SliceStride4 + d4]; \
        _Pragma("unroll") \
        for (i = 0; i < CAI_FLASH_SLOTS; i++) \
          if (sy + RowLanes * i < Br) \
          { \
            const float4 q = RegionA[(sy + RowLanes * i) * SliceStride4 + d4]; \
            _Pragma("unroll") \
            for (j = 0; j < 4; j++) s[i][j] = cai_flash_mad_dot4(q, kv[j], s[i][j]); \
          } \
      } \
    } \
    _Pragma("unroll") \
    for (i = 0; i < CAI_FLASH_SLOTS; i++) \
      if (sy + RowLanes * i < Br) \
      { \
        const int row = sy + RowLanes * i; \
        const int KeyLo = RowTable[2 * Br + row]; \
        const int KeyHi = min(RowTable[3 * Br + row], LoopHi); \
        /* The bias row of token row t = Row0 + row of head g (FGroupSize 1). */ \
        const int BiasRow = FBiasBase + BiasPlaneOfs \
          + min(Row0 + row, FTokenCnt - 1) * FBiasRowStride; \
        float PartMax = -1e30f; \
        _Pragma("unroll") \
        for (j = 0; j < 4; j++) \
        { \
          s[i][j] = cai_flash_score(s[i][j], kt + sx + 16 * j, KeyLo, \
            KeyHi, Interior, KScaleAt(sx + 16 * j) * FInvSqrtDk, \
            FScoreSoftCap, FInvScoreSoftCap); \
          s[i][j] = cai_flash_add_bias(s[i][j], FScoreBias, BiasRow, kt, \
            sx + 16 * j, KtH, KtW, InvKeyWidth, FBiasRowStride, FBiasLen, \
            FBiasKeyWidth); \
          PartMax = fmax(PartMax, s[i][j]); \
        } \
        RowPartF[row * 16 + sx] = PartMax; \
      } \
    barrier(CLK_LOCAL_MEM_FENCE); \
 \
    /* Every Q and K read is done: V slice 0 replaces the Q slice and P the K \
       slice; O is rescaled only for rows whose max grew. */ \
    Stage(VPlane + kt * FDk, ColBase, Bv, KeysLive, MaxCol4Pos + 1, FDk, \
      KAligned, RegionA, VStride4, lid, Lanes); \
    _Pragma("unroll") \
    for (i = 0; i < CAI_FLASH_SLOTS; i++) \
      if (sy + RowLanes * i < Br) \
      { \
        const int row = sy + RowLanes * i; \
        const float TileMax = cai_flash_max16(RowPart + row * 4, m[i]); \
        float Rescale = 1.0f; \
        if (TileMax > m[i]) \
        { \
          Rescale = exp(fmax(m[i] - TileMax, -80.0f)); \
          m[i] = TileMax; \
          l[i] *= Rescale; \
        } \
        _Pragma("unroll") \
        for (j = 0; j < 4; j++) \
        { \
          const float p = cai_flash_prob(s[i][j], m[i]); \
          l[i] += p; \
          PTileF[row * (CAI_FLASH_KEY_TILE + 4) + sx + 16 * j] = \
            p * VScaleAt(sx + 16 * j); \
        } \
        if (sx == 0) RowScale[row] = Rescale; \
      } \
    barrier(CLK_LOCAL_MEM_FENCE); \
 \
    _Pragma("unroll") \
    for (i = 0; i < CAI_FLASH_SLOTS; i++) \
    { \
      const float Rescale = RowScale[oy + OutRowLanes * i]; \
      if (Rescale != 1.0f) \
      { \
        o[i][0] *= Rescale; \
        o[i][1] *= Rescale; \
      } \
    } \
    const int Col0 = min(ox, MaxCol4Pos); \
    const int Col1 = min(ox + OutColLanes, MaxCol4Pos); \
    for (vs = 0; vs * Bv < KeysLive; vs++) \
    { \
      const int ValueRowsLive = min(Bv, KeysLive - vs * Bv); \
      if (vs > 0) \
      { \
        barrier(CLK_LOCAL_MEM_FENCE); \
        Stage(VPlane + (kt + vs * Bv) * FDk, ColBase, Bv, ValueRowsLive, \
          MaxCol4Pos + 1, FDk, KAligned, RegionA, VStride4, lid, Lanes); \
        barrier(CLK_LOCAL_MEM_FENCE); \
      } \
      /* Keys up to the next multiple of 4 have p = 0 and a zero V row. */ \
      const int MaxKey4Pos = ((ValueRowsLive + 3) >> 2) - 1; \
      const int PCol4 = (vs * Bv) >> 2; \
      for (c4 = 0; c4 <= MaxKey4Pos; c4++) \
      { \
        float4 p4[CAI_FLASH_SLOTS]; \
        _Pragma("unroll") \
        for (i = 0; i < CAI_FLASH_SLOTS; i++) \
          p4[i] = RegionB[(oy + OutRowLanes * i) * PStride4 + PCol4 + c4]; \
        __local const float4* VRows = RegionA + (c4 << 2) * VStride4; \
        _Pragma("unroll") \
        for (e = 0; e < 4; e++) \
        { \
          const float4 v0 = VRows[e * VStride4 + Col0]; \
          const float4 v1 = VRows[e * VStride4 + Col1]; \
          _Pragma("unroll") \
          for (i = 0; i < CAI_FLASH_SLOTS; i++) \
          { \
            const float p = CAI_FLASH_LANE4(p4[i], e); \
            o[i][0] = mad((float4)(p), v0, o[i][0]); \
            o[i][1] = mad((float4)(p), v1, o[i][1]); \
          } \
        } \
      } \
    } \
  } \
 \
  /* RowPart was last read before the final P.V barriers. */ \
  _Pragma("unroll") \
  for (i = 0; i < CAI_FLASH_SLOTS; i++) \
    if (sy + RowLanes * i < Br) \
    { \
      RowPartF[(sy + RowLanes * i) * 16 + sx] = l[i]; \
      RowMax[sy + RowLanes * i] = m[i]; \
    } \
  barrier(CLK_LOCAL_MEM_FENCE); \
  /* Regions A and B become the output tile (Br rows of VStride4 float4); \
     a column past Dk stores into the row's pad column. */ \
  _Pragma("unroll") \
  for (i = 0; i < CAI_FLASH_SLOTS; i++) \
  { \
    const int row = oy + OutRowLanes * i; \
    const float RowTotal = cai_flash_sum16(RowPart + row * 4); \
    const float SinkLogit = FHasSinks ? FSinkLogits[g * FGroupSize \
      + cai_flash_row_token_head(Row0, row, FGroupSize).y] : 0.0f; \
    const float InvRowTotal = (FKeySplits > 1) ? 1.0f \
      : cai_flash_inv_row_total(RowTotal, RowMax[row], FHasSinks, \
        SinkLogit); \
    RegionA[row * VStride4 + min(ox, MaxCol4Pos + 1)] = o[i][0] * InvRowTotal; \
    RegionA[row * VStride4 + min(ox + OutColLanes, MaxCol4Pos + 1)] = \
      o[i][1] * InvRowTotal; \
  } \
  barrier(CLK_LOCAL_MEM_FENCE); \
  cai_flash_copy_out(RegionA, VStride4, RowTable + Br, RowPart, RowMax, Br, \
    min(MaxRowPos, Br - 1), ColBase, MaxCol4Pos + 1, FDk, FKeySplits > 1, \
    (FKeySplits > 1) ? FPartials : FY, lid, Lanes); \
}

// 256 lanes, 4x4 scores and 4 rows x 2 float4 of O per lane, FP32 cache.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void cai_sdpa_flash(CAI_FLASH_LEADING_PARAMS,
  __global const float* FKCache, __global const float* FVCache,
  CAI_FLASH_TRAILING_PARAMS)
CAI_FLASH_BODY(float, FKCache, FVCache, cai_flash_stage_keys,
  CAI_FLASH_NO_SCALES, CAI_FLASH_UNIT_SCALE, CAI_FLASH_UNIT_SCALE)

// The same over the int8 cache (codes and per-row scales as
// cai_sdpa_append_kv_int8 writes them).
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void cai_sdpa_flash_int8(CAI_FLASH_LEADING_PARAMS,
  __global const char* FKCodes, __global const float* FKScales,
  __global const char* FVCodes, __global const float* FVScales,
  CAI_FLASH_TRAILING_PARAMS)
CAI_FLASH_BODY(char, FKCodes, FVCodes, cai_flash_stage_codes,
  CAI_FLASH_STAGE_INT8_SCALES, CAI_FLASH_K_SCALE, CAI_FLASH_V_SCALE)

// SAM WINDOW ATTENTION (TNNetSAMVisionAttention). Windows are FWinH x FWinW
// tokens (a global block is one window over the grid), FWindowsX per row of
// windows, and plane g = w*FHeads + h is head h of window w. Flash query row t
// of plane g sits at FQ[t*FPlanes*FDk + g*FDk]; key/value row t at
// FK/FV[(g*FWinTok + t)*FDk].

// The token-major qkv projection FQKV ((FGridH*FGridW) x 3C) plus FQKVBias
// into the window planes; a padded token's input row is zero (bias only).
__kernel void cai_sam_window_partition(
  const int FGridH, const int FGridW, const int FWinH, const int FWinW,
  const int FWindowsX, const int FWindows, const int FHeads, const int FDk,
  __global const float* FQKV, __global const float* FQKVBias,
  __global float* FQ, __global float* FK, __global float* FV)
{
  const int Channels = FHeads * FDk;
  const int QKVDepth = 3 * Channels;
  const int WinTok = FWinH * FWinW;
  const int Planes = FWindows * FHeads;
  const int id = get_global_id(0);
  if (id >= FWindows * WinTok * QKVDepth) return;
  const int o = id % QKVDepth;
  const int WindowToken = id / QKVDepth;
  const int t = WindowToken % WinTok;
  const int w = WindowToken / WinTok;
  const int wy = w / FWindowsX;
  const int ty = t / FWinW;
  const int gy = wy * FWinH + ty;
  const int gx = (w - wy * FWindowsX) * FWinW + (t - ty * FWinW);
  const int InGrid = (gy < FGridH) && (gx < FGridW);
  const float Projected = FQKV[InGrid ? ((gy * FGridW + gx) * QKVDepth + o) : 0];
  const float Value = FQKVBias[o] + (InGrid ? Projected : 0.0f);
  const int Part = o / Channels;
  const int c = o - Part * Channels;
  const int h = c / FDk;
  const int d = c - h * FDk;
  const int g = w * FHeads + h;
  __global float* Dst = (Part == 0) ? FQ : ((Part == 1) ? FK : FV);
  Dst[(Part == 0) ? (t * Planes * FDk + g * FDk + d)
    : ((g * WinTok + t) * FDk + d)] = Value;
}

// FTables[(g*WinTok + t)*(FWinH + FWinW) + c]: plane g's query t (row qi, column
// qj) . FRelPos[qi - c + FWinH - 1] for key row c < FWinH, else
// . FRelPos[FRelHRows + qj - kj + FWinW - 1] for key column kj = c - FWinH.
__kernel void cai_sam_rel_pos_tables(
  const int FWinH, const int FWinW, const int FPlanes, const int FDk,
  const int FRelHRows, __global const float* FQ,
  __global const float* FRelPos, __global float* FTables)
{
  const int WinTok = FWinH * FWinW;
  const int TableCols = FWinH + FWinW;
  const int id = get_global_id(0);
  if (id >= FPlanes * WinTok * TableCols) return;
  const int c = id % TableCols;
  const int PlaneToken = id / TableCols;
  const int t = PlaneToken % WinTok;
  const int g = PlaneToken / WinTok;
  const int qi = t / FWinW;
  const int qj = t - qi * FWinW;
  const int RelRow = (c < FWinH) ? (qi - c + FWinH - 1)
    : (FRelHRows + qj - (c - FWinH) + FWinW - 1);
  __global const float* Query = FQ + t * FPlanes * FDk + g * FDk;
  __global const float* Rel = FRelPos + RelRow * FDk;
  float Dot = 0.0f;
  for (int d = 0; d < FDk; d++) Dot = mad(Query[d], Rel[d], Dot);
  FTables[id] = Dot;
}

// FY ((FGridH*FGridW) x C, token-major) = the out projection FProj, row
// t*FWindows + w per window token, plus FProjBias; padded tokens are dropped.
__kernel void cai_sam_window_merge(
  const int FGridH, const int FGridW, const int FWinH, const int FWinW,
  const int FWindowsX, const int FWindows, const int FChannels,
  __global const float* FProj, __global const float* FProjBias,
  __global float* FY)
{
  const int id = get_global_id(0);
  if (id >= FGridH * FGridW * FChannels) return;
  const int o = id % FChannels;
  const int Token = id / FChannels;
  const int gy = Token / FGridW;
  const int gx = Token - gy * FGridW;
  const int wy = gy / FWinH;
  const int wx = gx / FWinW;
  const int t = (gy - wy * FWinH) * FWinW + (gx - wx * FWinW);
  const int w = wy * FWindowsX + wx;
  FY[id] = FProj[(t * FWindows + w) * FChannels + o] + FProjBias[o];
}

// INT8 KV-CACHE APPEND (TNNetFusedSDPA, int8 cache). Quantizes the step's K
// and V slices into the resident int8 cache at slots FCacheSlot ..
// FCacheSlot+FTokenCnt-1, one work-group per (KV head, token row) exactly as
// cai_sdpa_append_kv above, lanes splitting FDk. The format is the host's,
// unchanged: one symmetric FP32 scale per row, scale = maxabs/127, codes in
// [-127,127], laid out exactly as
// TNNetScaledDotProductAttention.QuantizeCacheRow writes them, so the cache
// stays byte-comparable with FKCacheQ/FVCacheQ.
//
// Four deliberate choices:
//   - magnitudes are compared as integers, on the bits: -cl-fast-relaxed-math
//     implies -cl-finite-math-only and may fold isnan away, and no NaN or
//     infinity reaches a floating point instruction, where PoCL would trap. As
//     on the host, NaN gets code 0, an infinity +/-127, and a row without a
//     finite nonzero value unit scale and zero codes.
//   - a row maximum below CAI_INT8_MIN_ROW_MAX_BITS (128 * FLT_MIN) emits zero
//     codes and unit scale: its scale would be denormal, which devices may flush
//     to zero. The host still codes such a row; the values involved are below
//     2e-36.
//   - v * 127 / maxabs is formed as v * (128 / maxabs) * (127 / 128), which stays
//     finite in every order relaxed math may pick. The powers of two are applied
//     on the exponent bits, since relaxed division may return 0 for a divisor
//     above 2^126.
//   - adding 2^23 rounds half to even like FPC's Round and leaves the integer in
//     the low mantissa bits; OpenCL's round is half-away-from-zero, and PoCL's
//     rint traps on stale vector lanes. The fmin before the addition keeps the
//     product from fusing with it, which would round once instead of twice.
// FScratch is LocalSize 4-byte words. Coded by Claude (AI).
#define CAI_INT8_MIN_ROW_MAX_BITS 0x04000000u
__kernel void cai_sdpa_append_kv_int8
(
  const int FKVHeads,
  const int FTokenCnt,
  const int FDk,
  const int FCacheMax,
  const int FCacheSlot,
  const int FQW,
  const int FKW,
  const int FXStride,
  __global const float* FX,
  __global char* FKCodes,
  __global float* FKScales,
  __global char* FVCodes,
  __global float* FVScales,
  __local uint* FScratch
)
{
  const int gid = get_group_id(1);
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  int s, d, part;
  const int g = gid / FTokenCnt;
  const int t = gid - g * FTokenCnt;
  if (g >= FKVHeads) return;
  const int slot = g * FCacheMax + FCacheSlot + t;
  const int dst = slot * FDk;
  const int kBase = t * FXStride + FQW + g * FDk;

  for (part = 0; part < 2; part++)
  {
    const int base = (part == 0) ? kBase : (kBase + FKW);
    __global const uint* RowBits = (__global const uint*)(FX + base);
    __global char* codes = (part == 0) ? FKCodes : FVCodes;
    __global float* scales = (part == 0) ? FKScales : FVScales;

    // ---- the row maximum over finite magnitudes, MaxAbsFinite's rule ----
    uint m = 0u;
    for (d = lid; d < FDk; d += lsize)
    {
      const uint a = RowBits[d] & 0x7FFFFFFFu;
      if (a <= 0x7F7FFFFFu) m = max(m, a);
    }
    FScratch[lid] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (s = lsize >> 1; s > 0; s >>= 1)
    {
      if (lid < s) FScratch[lid] = max(FScratch[lid], FScratch[lid + s]);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint MaxBits = FScratch[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    const int Usable = (MaxBits >= CAI_INT8_MIN_ROW_MAX_BITS);
    const uint SafeBits = max(MaxBits, CAI_INT8_MIN_ROW_MAX_BITS);
    // 128 / maximum.
    const float Recip = as_float(
      as_uint(1.0f / as_float(SafeBits - 0x01800000u)) + 0x02000000u);
    // An unusable row has every magnitude capped at 0.
    const uint CapBits = Usable ? MaxBits : 0u;
    if (lid == 0) scales[slot] = Usable ? (as_float(SafeBits) / 127.0f) : 1.0f;
    for (d = lid; d < FDk; d += lsize)
    {
      const uint Bits = RowBits[d];
      const uint a = Bits & 0x7FFFFFFFu;
      const uint Kept = (a > 0x7F800000u) ? 0u : min(a, CapBits);
      const float Scaled = fmin(as_float(Kept) * Recip * 0.9921875f, 127.0f);
      const int Code = as_int(Scaled + 8388608.0f) - 0x4B000000;
      codes[dst + d] = (char)((Bits >> 31) ? -Code : Code);
    }
  }
}

// SPLIT-ROW CACHED-DECODE ATTENTION, PASS 1, INT8 KV CACHE (TNNetFusedSDPA).
// The same work-group geometry, chunk bounds, partial layout and empty-chunk
// rule as cai_sdpa_decode_split above, and the same merge; only the loads
// differ. A lane reads its K row as 16-byte loads, the codes go straight into
// the accumulators, and the row scale is folded in once per row OUTSIDE the
// element loop, so the cache is never dequantized into memory - which is what
// makes an int8 cache a bandwidth saving. Phase 3 folds the V row scale into
// the value the lane multiplies, once per row per lane. char is signed in
// OpenCL C, so the conversion sign-extends with no mask. FScratch is sized as
// for cai_sdpa_decode_split. Coded by Claude (AI).
__kernel void cai_sdpa_decode_split_int8
(
  const int FKVHeads,
  const int FTokenCnt,
  const int FSplits,
  const int FChunkRows,
  const int FChunkBase,
  const int FGroupSize,
  const int FDk,
  const int FCacheMax,
  const int FCacheSlot,
  const int FWindow,
  const int FXStride,
  const float FInvSqrtDk,
  const float FScoreSoftCap,
  const float FInvScoreSoftCap,
  __global const float* FX,
  __global const char* FKCodes,
  __global const float* FKScales,
  __global const char* FVCodes,
  __global const float* FVScales,
  __global float* FPartials,
  __local float* FScratch
)
{
  const int gid = get_group_id(1);
  const int lid = get_local_id(0);
  const int lsize = get_local_size(0);
  int i, d, d16, r, q, qBase, s;
  const int c = gid % FSplits;
  const int rowPair = gid / FSplits;
  const int t = rowPair % FTokenCnt;
  const int g = rowPair / FTokenCnt;
  if (g >= FKVHeads) return;

  __local float* qloc = FScratch + lsize;
  __local float* tile = qloc + FGroupSize * FDk;
  __local float* headMax = tile + FChunkRows * FGroupSize;
  __local float* headSum = headMax + FGroupSize;

  const int PartialStride = FDk + 2;
  const int PartialRow0 =
    (((g * FGroupSize) * FTokenCnt + t) * FSplits + c) * PartialStride;
  const int PartialHeadStride = FTokenCnt * FSplits * PartialStride;

  const int LiveLen = FCacheSlot + t + 1;
  const int jStart = ((FWindow > 0) && (LiveLen > FWindow))
                     ? (LiveLen - FWindow) : 0;
  int ChunkStart = FChunkBase + c * FChunkRows;
  int ChunkEnd = ChunkStart + FChunkRows;
  if (ChunkStart < jStart) ChunkStart = jStart;
  if (ChunkEnd > LiveLen) ChunkEnd = LiveLen;
  const int ChunkLive = ChunkEnd - ChunkStart;

  if (ChunkLive <= 0)
  {
    for (q = 0; q < FGroupSize; q++)
    {
      __global float* part = FPartials + PartialRow0 + q * PartialHeadStride;
      for (d = lid; d < FDk; d += lsize) part[2 + d] = 0.0f;
      if (lid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
    }
    return;
  }

  const int scalePlane = g * FCacheMax;
  const int plane = scalePlane * FDk;
  const int QTileLen = FGroupSize * FDk;
  __global const float* qsrc = FX + t * FXStride + g * QTileLen;
  for (i = lid; i < QTileLen; i += lsize) qloc[i] = qsrc[i];
  barrier(CLK_LOCAL_MEM_FENCE);

  // ---- phase 1: every query row of the group against this lane's K rows ----
  const int Dk16 = FDk >> 4;
  const int DkVecEnd = Dk16 << 4;
  for (r = lid; r < ChunkLive; r += lsize)
  {
    const int j = ChunkStart + r;
    __global const char* krow = FKCodes + plane + j * FDk;
    const float RowScale = FKScales[scalePlane + j] * FInvSqrtDk;
    for (qBase = 0; qBase < FGroupSize; qBase += CAI_SDPA_QSLAB)
    {
      const int SlabHeads = min(CAI_SDPA_QSLAB, FGroupSize - qBase);
      const int SlabHeadsM1 = SlabHeads - 1;
      __local const float* qslab = qloc + qBase * FDk;
      float acc[CAI_SDPA_QSLAB];
      #pragma unroll
      for (i = 0; i < CAI_SDPA_QSLAB; i++) acc[i] = 0.0f;
      for (d16 = 0; d16 < Dk16; d16++)
      {
        const float16 k16 = convert_float16(vload16(d16, krow));
        #pragma unroll
        for (i = 0; i < CAI_SDPA_QSLAB; i++)
          if (i < SlabHeads)
          {
            const float16 q16 = vload16(d16, qslab + min(i, SlabHeadsM1) * FDk);
            acc[i] += dot(k16.s0123, q16.s0123) + dot(k16.s4567, q16.s4567)
                    + dot(k16.s89ab, q16.s89ab) + dot(k16.scdef, q16.scdef);
          }
      }
      for (d = DkVecEnd; d < FDk; d++)
      {
        const float kd = (float)krow[d];
        #pragma unroll
        for (i = 0; i < CAI_SDPA_QSLAB; i++)
          if (i < SlabHeads)
            acc[i] = mad(kd, qslab[min(i, SlabHeadsM1) * FDk + d], acc[i]);
      }
      #pragma unroll
      for (i = 0; i < CAI_SDPA_QSLAB; i++)
        if (i < SlabHeads)
        {
          float sc = acc[i] * RowScale;
          if (FScoreSoftCap > 0.0f)
            sc = FScoreSoftCap * cai_tanh(sc * FInvScoreSoftCap);
          tile[(qBase + i) * FChunkRows + r] = sc;
        }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Segment geometry through shifts and masks only: PoCL miscompiles a
  // division of the local id by a run-time value (the work-group then runs
  // as if it had one lane), so no lane index is ever divided here.
  int SegShift = 0;
  while (((2 << SegShift) <= FGroupSize) && ((2 << SegShift) <= lsize)) SegShift++;
  const int SegCount = 1 << SegShift;
  const int SegLanes = lsize >> SegShift;
  const int seg = lid >> ((31 - clz(lsize)) - SegShift);
  const int sl = lid & (SegLanes - 1);
  CAI_SDPA_HEAD_REDUCE(0, headMax)

  // ---- phase 2: shifted exp in place, then the per-head normalizer ----
  for (q = 0; q < FGroupSize; q++)
  {
    __local float* row = tile + q * FChunkRows;
    const float RowMax = headMax[q];
    for (r = lid; r < ChunkLive; r += lsize)
      row[r] = exp(fmax(row[r] - RowMax, -80.0f));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  CAI_SDPA_HEAD_REDUCE(1, headSum)

  // ---- phase 3: the unnormalized value sum, one output dimension per lane ----
  for (d = lid; d < FDk; d += lsize)
  {
    __global const char* vcol = FVCodes + plane + ChunkStart * FDk + d;
    __global const float* vscale = FVScales + scalePlane + ChunkStart;
    for (qBase = 0; qBase < FGroupSize; qBase += CAI_SDPA_QSLAB)
    {
      const int SlabHeads = min(CAI_SDPA_QSLAB, FGroupSize - qBase);
      const int SlabHeadsM1 = SlabHeads - 1;
      __local const float* pslab = tile + qBase * FChunkRows;
      float acc[CAI_SDPA_QSLAB];
      #pragma unroll
      for (i = 0; i < CAI_SDPA_QSLAB; i++) acc[i] = 0.0f;
      for (r = 0; r < ChunkLive; r++)
      {
        const float v = vscale[r] * (float)vcol[r * FDk];
        #pragma unroll
        for (i = 0; i < CAI_SDPA_QSLAB; i++)
          if (i < SlabHeads)
            acc[i] = mad(pslab[min(i, SlabHeadsM1) * FChunkRows + r], v, acc[i]);
      }
      #pragma unroll
      for (i = 0; i < CAI_SDPA_QSLAB; i++)
        if (i < SlabHeads)
          FPartials[PartialRow0 + (qBase + i) * PartialHeadStride + 2 + d] = acc[i];
    }
  }
  for (q = lid; q < FGroupSize; q += lsize)
  {
    __global float* part = FPartials + PartialRow0 + q * PartialHeadStride;
    part[0] = headMax[q];
    part[1] = headSum[q];
  }
}

// FUSED MIXTURE-OF-EXPERTS DOWN PROJECTION (TNNetMoEExpertBankDown).
// Computes the whole gate-weighted expert mixture of one MoE block in a single
// launch:
//
//   Out[t,h] = SUM over the slots j of token t:
//                SlotGate[t,j] * ( W_down[SlotExpert[t,j]][h] . Hidden[t,j][:]
//                                  + Bias[SlotExpert[t,j]][h] )
//
// The routing decision is made on the host (the gate|up bank's slot map) and
// rides in as three small arrays, so this kernel never scans the router. Slots
// a token did not fill are simply not iterated (SlotCount[t] <= TopK), and a
// token with no slot at all yields exactly 0.
// FUnitCombine = 1 is Llama-4 routing, where the gate already scaled the expert
// INPUT: the mixture then combines the slots with weight 1.
// The bias is added INSIDE the slot loop and is therefore gate-weighted, once
// per slot - matching TNNetMoEExpertBankDown.ComputeMixture exactly.
// One work-item per output element; global size = (FHiddenSize, FTokenCnt).
// Deliberately unoptimized (no local memory, no tiling, no manual work-group
// size) so the runtime picks its own configuration on every device.
// Coded by Claude (AI).
__kernel void cai_moe_expert_down
(
  const int FTokenCnt,
  const int FTopK,
  const int FHiddenSize,
  const int FExpertWidth,
  const int FUnitCombine,
  const int FUseBias,
  __global const int*   FSlotExpert,
  __global const float* FSlotGate,
  __global const int*   FSlotCount,
  __global const float* FHidden,
  __global const float* FWeights,
  __global const float* FBias,
  __global float* FOut
)
{
  const int h = get_global_id(0);
  const int t = get_global_id(1);
  if ((h >= FHiddenSize) || (t >= FTokenCnt)) return;

  const int PairBase = t * FTopK;
  const int SlotCnt = FSlotCount[t];
  float acc = 0.0f;

  for (int j = 0; j < SlotCnt; j++)
  {
    const int e = FSlotExpert[PairBase + j];
    const float g = (FUnitCombine != 0) ? 1.0f : FSlotGate[PairBase + j];
    // Row-major weights: the layer's int8/FP32 row order, uploaded verbatim.
    const int row = e * FHiddenSize + h;
    const int wBase = row * FExpertWidth;
    const int hBase = (PairBase + j) * FExpertWidth;
    float d = 0.0f;
    for (int i = 0; i < FExpertWidth; i++)
    {
      d = mad(FWeights[wBase + i], FHidden[hBase + i], d);
    }
    if (FUseBias != 0) d += FBias[row];
    acc = mad(g, d, acc);
  }

  FOut[t * FHiddenSize + h] = acc;
} // end of kernel

// Int8-weight twin of cai_moe_expert_down. The weights are the layer's
// per-row symmetric int8 codes (dequantized value = code * FScales[row]) in
// the SAME row-major order, so the quantization table uploads verbatim. The
// per-row scale is applied ONCE to the reduced raw code sum and BEFORE the
// (FP32, unscaled) bias, mirroring the host fused kernel
// (TNNetMoEExpertBankDown.ComputeMixtureQuantizedInt8) and cai_dot_product_int8
// so device and host agree to normal float tolerance. Coded by Claude (AI).
__kernel void cai_moe_expert_down_int8
(
  const int FTokenCnt,
  const int FTopK,
  const int FHiddenSize,
  const int FExpertWidth,
  const int FUnitCombine,
  const int FUseBias,
  __global const int*   FSlotExpert,
  __global const float* FSlotGate,
  __global const int*   FSlotCount,
  __global const float* FHidden,
  __global const char*  FCodes,
  __global const float* FBias,
  __global float* FOut,
  __global const float* FScales
)
{
  const int h = get_global_id(0);
  const int t = get_global_id(1);
  if ((h >= FHiddenSize) || (t >= FTokenCnt)) return;

  const int PairBase = t * FTopK;
  const int SlotCnt = FSlotCount[t];
  float acc = 0.0f;

  for (int j = 0; j < SlotCnt; j++)
  {
    const int e = FSlotExpert[PairBase + j];
    const float g = (FUnitCombine != 0) ? 1.0f : FSlotGate[PairBase + j];
    const int row = e * FHiddenSize + h;
    const int wBase = row * FExpertWidth;
    const int hBase = (PairBase + j) * FExpertWidth;
    float d = 0.0f;
    for (int i = 0; i < FExpertWidth; i++)
    {
      d = mad(convert_float(FCodes[wBase + i]), FHidden[hBase + i], d);
    }
    // Deferred per-row dequantization scale: once on the raw code sum, BEFORE
    // the bias - the same order as the host fused path.
    d *= FScales[row];
    if (FUseBias != 0) d += FBias[row];
    acc = mad(g, d, acc);
  }

  FOut[t * FHiddenSize + h] = acc;
} // end of kernel

// Gate|up half of a fused MoE block in a single launch: for every (token,
// slot) pair the router filled, the SwiGLU'd hidden of that slot's expert
//
//   Out[t,j,w] = up * (g * sigmoid(g)),   up = s * (W[e*2I + w]     . x[t]) + b
//                                          g = s * (W[e*2I + I + w] . x[t]) + b
//
// with e = SlotExpert[t,j] and s = SlotGate[t,j] when FScaleInput (Llama-4
// routing scales the expert INPUT; the projection is linear in x) else 1.
// Rows 0..I-1 of an expert are UP, rows I..2I-1 are GATE, the half-swap order
// of TNNetMoEExpertBankGateUp. Slots a token did not fill are written as 0.
// The slot map is built on the host and shared with cai_moe_expert_down, so the
// result can stay in OpenCL memory for the down bank.
// One work-item per output element; global size = (FExpertWidth,
// FTokenCnt*FTopK). The sigmoid is trap-free: exp(-g) may reach +inf, which
// makes g/(1+inf) a signed zero.
// Coded by Claude (AI).
__kernel void cai_moe_expert_gateup
(
  const int FTokenCnt,
  const int FTopK,
  const int FExpertWidth,
  const int FVectorSize,
  const int FScaleInput,
  const int FUseBias,
  __global const int*   FSlotExpert,
  __global const float* FSlotGate,
  __global const int*   FSlotCount,
  __global const float* FSource,
  __global const float* FWeights,
  __global const float* FBias,
  __global float* FOut
)
{
  const int w = get_global_id(0);
  const int pair = get_global_id(1);
  if ((w >= FExpertWidth) || (pair >= FTokenCnt * FTopK)) return;

  const int t = pair / FTopK;
  const int j = pair - t * FTopK;
  float result = 0.0f;
  if (j < FSlotCount[t])
  {
    const int e = FSlotExpert[pair];
    const float s = (FScaleInput != 0) ? FSlotGate[pair] : 1.0f;
    const int upRow = e * 2 * FExpertWidth + w;
    const int gateRow = upRow + FExpertWidth;
    // 64-bit offsets: a whole bank can exceed 2^31 weights.
    const long upBase = (long)upRow * FVectorSize;
    const long gateBase = (long)gateRow * FVectorSize;
    const int srcBase = t * FVectorSize;
    float up = 0.0f;
    float g = 0.0f;
    for (int i = 0; i < FVectorSize; i++)
    {
      const float x = FSource[srcBase + i];
      up = mad(FWeights[upBase + i], x, up);
      g = mad(FWeights[gateBase + i], x, g);
    }
    up *= s;
    g *= s;
    if (FUseBias != 0)
    {
      up += FBias[upRow];
      g += FBias[gateRow];
    }
    result = up * (g * (1.0f / (1.0f + exp(-g))));
  }
  FOut[pair * FExpertWidth + w] = result;
} // end of kernel

// Int8-weight twin of cai_moe_expert_gateup over the layer's per-row symmetric
// int8 codes in the same row-major order. The per-row scale (times the input
// gate s) is applied ONCE to the raw code sum and BEFORE the FP32 bias,
// mirroring TNNetMoEExpertBankGateUp.ComputeExpertsQuantizedInt8.
// Coded by Claude (AI).
__kernel void cai_moe_expert_gateup_int8
(
  const int FTokenCnt,
  const int FTopK,
  const int FExpertWidth,
  const int FVectorSize,
  const int FScaleInput,
  const int FUseBias,
  __global const int*   FSlotExpert,
  __global const float* FSlotGate,
  __global const int*   FSlotCount,
  __global const float* FSource,
  __global const char*  FCodes,
  __global const float* FBias,
  __global float* FOut,
  __global const float* FScales
)
{
  const int w = get_global_id(0);
  const int pair = get_global_id(1);
  if ((w >= FExpertWidth) || (pair >= FTokenCnt * FTopK)) return;

  const int t = pair / FTopK;
  const int j = pair - t * FTopK;
  float result = 0.0f;
  if (j < FSlotCount[t])
  {
    const int e = FSlotExpert[pair];
    const float s = (FScaleInput != 0) ? FSlotGate[pair] : 1.0f;
    const int upRow = e * 2 * FExpertWidth + w;
    const int gateRow = upRow + FExpertWidth;
    const long upBase = (long)upRow * FVectorSize;
    const long gateBase = (long)gateRow * FVectorSize;
    const int srcBase = t * FVectorSize;
    float up = 0.0f;
    float g = 0.0f;
    for (int i = 0; i < FVectorSize; i++)
    {
      const float x = FSource[srcBase + i];
      up = mad(convert_float(FCodes[upBase + i]), x, up);
      g = mad(convert_float(FCodes[gateBase + i]), x, g);
    }
    up *= FScales[upRow] * s;
    g *= FScales[gateRow] * s;
    if (FUseBias != 0)
    {
      up += FBias[upRow];
      g += FBias[gateRow];
    }
    result = up * (g * (1.0f / (1.0f + exp(-g))));
  }
  FOut[pair * FExpertWidth + w] = result;
} // end of kernel

// Body of the cai_moe_expert_down[_int8]_h kernels. The compile-time constant
// CodesAreWeights picks FCodes and FScales over FWeights. Coded by Claude (AI).
static inline void cai_moe_expert_down_h_body
(
  const int FTokenCnt,
  const int FTopK,
  const int FHiddenSize,
  const int FExpertWidth,
  const int FUnitCombine,
  const int FUseBias,
  __global const int*   FSlotExpert,
  __global const float* FSlotGate,
  __global const int*   FSlotCount,
  __global const half*  FHidden,
  __global const float* FWeights,
  __global const char*  FCodes,
  const int CodesAreWeights,
  __global const float* FScales,
  __global const float* FBias,
  __global float* FOut
)
{
  const int h = get_global_id(0);
  const int t = get_global_id(1);
  if ((h >= FHiddenSize) || (t >= FTokenCnt)) return;

  const int PairBase = t * FTopK;
  const int SlotCnt = FSlotCount[t];
  float acc = 0.0f;

  for (int j = 0; j < SlotCnt; j++)
  {
    const int e = FSlotExpert[PairBase + j];
    const float g = (FUnitCombine != 0) ? 1.0f : FSlotGate[PairBase + j];
    const int row = e * FHiddenSize + h;
    // 64-bit offset: a whole bank can exceed 2^31 weights.
    const long wBase = (long)row * FExpertWidth;
    const int hBase = (PairBase + j) * FExpertWidth;
    float d = 0.0f;
    for (int i = 0; i < FExpertWidth; i++)
    {
      d = mad(CodesAreWeights ? convert_float(FCodes[wBase + i])
        : FWeights[wBase + i], vload_half(hBase + i, FHidden), d);
    }
    if (CodesAreWeights) d *= FScales[row];
    if (FUseBias != 0) d += FBias[row];
    acc = mad(g, d, acc);
  }

  FOut[t * FHiddenSize + h] = acc;
}

// cai_moe_expert_down with a half source. Coded by Claude (AI).
__kernel void cai_moe_expert_down_h
(
  const int FTokenCnt,
  const int FTopK,
  const int FHiddenSize,
  const int FExpertWidth,
  const int FUnitCombine,
  const int FUseBias,
  __global const int*   FSlotExpert,
  __global const float* FSlotGate,
  __global const int*   FSlotCount,
  __global const half*  FHidden,
  __global const float* FWeights,
  __global const float* FBias,
  __global float* FOut
)
{
  cai_moe_expert_down_h_body(FTokenCnt, FTopK, FHiddenSize, FExpertWidth,
    FUnitCombine, FUseBias, FSlotExpert, FSlotGate, FSlotCount, FHidden, FWeights, 0, 0,
    0, FBias, FOut);
} // end of kernel

// cai_moe_expert_down_int8 with a half source. Coded by Claude (AI).
__kernel void cai_moe_expert_down_int8_h
(
  const int FTokenCnt,
  const int FTopK,
  const int FHiddenSize,
  const int FExpertWidth,
  const int FUnitCombine,
  const int FUseBias,
  __global const int*   FSlotExpert,
  __global const float* FSlotGate,
  __global const int*   FSlotCount,
  __global const half*  FHidden,
  __global const char*  FCodes,
  __global const float* FBias,
  __global float* FOut,
  __global const float* FScales
)
{
  cai_moe_expert_down_h_body(FTokenCnt, FTopK, FHiddenSize, FExpertWidth,
    FUnitCombine, FUseBias, FSlotExpert, FSlotGate, FSlotCount, FHidden, 0, FCodes, 1,
    FScales, FBias, FOut);
} // end of kernel

// Body of the cai_moe_expert_gateup[_int8]_h kernels; CodesAreWeights as in
// cai_moe_expert_down_h_body. Coded by Claude (AI).
static inline void cai_moe_expert_gateup_h_body
(
  const int FTokenCnt,
  const int FTopK,
  const int FExpertWidth,
  const int FVectorSize,
  const int FScaleInput,
  const int FUseBias,
  __global const int*   FSlotExpert,
  __global const float* FSlotGate,
  __global const int*   FSlotCount,
  __global const half*  FSource,
  __global const float* FWeights,
  __global const char*  FCodes,
  const int CodesAreWeights,
  __global const float* FScales,
  __global const float* FBias,
  __global float* FOut
)
{
  const int w = get_global_id(0);
  const int pair = get_global_id(1);
  if ((w >= FExpertWidth) || (pair >= FTokenCnt * FTopK)) return;

  const int t = pair / FTopK;
  const int j = pair - t * FTopK;
  float result = 0.0f;
  if (j < FSlotCount[t])
  {
    const int e = FSlotExpert[pair];
    const float s = (FScaleInput != 0) ? FSlotGate[pair] : 1.0f;
    const int upRow = e * 2 * FExpertWidth + w;
    const int gateRow = upRow + FExpertWidth;
    // 64-bit offsets: a whole bank can exceed 2^31 weights.
    const long upBase = (long)upRow * FVectorSize;
    const long gateBase = (long)gateRow * FVectorSize;
    const int srcBase = t * FVectorSize;
    float up = 0.0f;
    float g = 0.0f;
    for (int i = 0; i < FVectorSize; i++)
    {
      const float x = vload_half(srcBase + i, FSource);
      up = mad(CodesAreWeights ? convert_float(FCodes[upBase + i])
        : FWeights[upBase + i], x, up);
      g = mad(CodesAreWeights ? convert_float(FCodes[gateBase + i])
        : FWeights[gateBase + i], x, g);
    }
    up *= CodesAreWeights ? FScales[upRow] * s : s;
    g *= CodesAreWeights ? FScales[gateRow] * s : s;
    if (FUseBias != 0)
    {
      up += FBias[upRow];
      g += FBias[gateRow];
    }
    result = up * (g * (1.0f / (1.0f + exp(-g))));
  }
  FOut[pair * FExpertWidth + w] = result;
}

// cai_moe_expert_gateup with a half source. Coded by Claude (AI).
__kernel void cai_moe_expert_gateup_h
(
  const int FTokenCnt,
  const int FTopK,
  const int FExpertWidth,
  const int FVectorSize,
  const int FScaleInput,
  const int FUseBias,
  __global const int*   FSlotExpert,
  __global const float* FSlotGate,
  __global const int*   FSlotCount,
  __global const half*  FSource,
  __global const float* FWeights,
  __global const float* FBias,
  __global float* FOut
)
{
  cai_moe_expert_gateup_h_body(FTokenCnt, FTopK, FExpertWidth, FVectorSize,
    FScaleInput, FUseBias, FSlotExpert, FSlotGate, FSlotCount, FSource, FWeights, 0, 0,
    0, FBias, FOut);
} // end of kernel

// cai_moe_expert_gateup_int8 with a half source. Coded by Claude (AI).
__kernel void cai_moe_expert_gateup_int8_h
(
  const int FTokenCnt,
  const int FTopK,
  const int FExpertWidth,
  const int FVectorSize,
  const int FScaleInput,
  const int FUseBias,
  __global const int*   FSlotExpert,
  __global const float* FSlotGate,
  __global const int*   FSlotCount,
  __global const half*  FSource,
  __global const char*  FCodes,
  __global const float* FBias,
  __global float* FOut,
  __global const float* FScales
)
{
  cai_moe_expert_gateup_h_body(FTokenCnt, FTopK, FExpertWidth, FVectorSize,
    FScaleInput, FUseBias, FSlotExpert, FSlotGate, FSlotCount, FSource, 0, FCodes, 1,
    FScales, FBias, FOut);
} // end of kernel

// Upper bound on the k of cai_topk_gate (its private selection buffers). The
// host checks it before launching and keeps a larger k on the CPU.
#define CAI_TOPK_GATE_MAX_K 32

// Hard top-k MoE routing gate (TNNetTopKGate / TNNetBiasBalancedTopKGate), one
// work-item per cell over its FDepth expert weights.
//
// Selection is the insertion scan of the host NeuralMarkTopK, step for step: a
// value enters a full buffer only when STRICTLY greater than the worst kept
// one, and is inserted after every kept value it does not beat. On equal values
// the lower expert index therefore wins, and the kept set is the CPU's.
// FUseBias ranks by g + b (the selection bias of the bias-balanced gate); the
// output always carries the unbiased g. FRenormalize divides the survivors by
// their sum, accumulated in ascending expert order as on the host (a zero sum
// divides by 1); else the survivors keep g. Non-survivors are written as 0.
// FTopK >= FDepth is the host's identity copy (no renormalization). FCountLoad
// adds one per kept expert to FLoadCount, the bias-balanced load accumulator.
// Coded by Claude (AI).
__kernel void cai_topk_gate
(
  const int FCellCnt,
  const int FDepth,
  const int FTopK,
  const int FRenormalize,
  const int FUseBias,
  const int FCountLoad,
  __global const float* FSource,
  __global const float* FBias,
  __global float* FOut,
  __global int* FLoadCount
)
{
  const int c = get_global_id(0);
  if (c >= FCellCnt) return;
  const int base = c * FDepth;
  if (FTopK >= FDepth)
  {
    for (int d = 0; d < FDepth; d++)
    {
      FOut[base + d] = FSource[base + d];
      if (FCountLoad != 0) atomic_inc(&FLoadCount[d]);
    }
    return;
  }
  float topVal[CAI_TOPK_GATE_MAX_K];
  int topIdx[CAI_TOPK_GATE_MAX_K];
  int kept = 0;
  const int lastK = FTopK - 1;
  for (int d = 0; d < FDepth; d++)
  {
    float val = FSource[base + d];
    if (FUseBias != 0) val += FBias[d];
    if ((kept == FTopK) && !(val > topVal[lastK])) continue;
    if (kept < FTopK) kept++;
    int ins = kept - 1;
    while ((ins > 0) && (val > topVal[ins - 1]))
    {
      topVal[ins] = topVal[ins - 1];
      topIdx[ins] = topIdx[ins - 1];
      ins--;
    }
    topVal[ins] = val;
    topIdx[ins] = d;
  }
  // Survivors back into ascending expert order: the order of the host's sum.
  for (int i = 1; i < kept; i++)
  {
    const int idx = topIdx[i];
    int j = i;
    while ((j > 0) && (topIdx[j - 1] > idx))
    {
      topIdx[j] = topIdx[j - 1];
      j--;
    }
    topIdx[j] = idx;
  }
  float survSum = 1.0f;
  if (FRenormalize != 0)
  {
    survSum = 0.0f;
    for (int i = 0; i < kept; i++) survSum += FSource[base + topIdx[i]];
    if (survSum == 0.0f) survSum = 1.0f;
  }
  for (int d = 0; d < FDepth; d++) FOut[base + d] = 0.0f;
  for (int i = 0; i < kept; i++)
  {
    const int d = topIdx[i];
    const float g = FSource[base + d];
    FOut[base + d] = (FRenormalize != 0) ? (g / survSum) : g;
    if (FCountLoad != 0) atomic_inc(&FLoadCount[d]);
  }
} // end of kernel

// TNNetTopKValues forward: the FTopK largest of each cell's FDepth values,
// largest first, written to FOut[cell * FTopK + i]. One work-item per cell runs
// the host NeuralMarkTopK insertion scan, so a value enters a full buffer only
// when STRICTLY greater than the worst kept one and equal values keep the lower
// index first, as on the CPU. The host keeps FTopK <= CAI_TOPK_GATE_MAX_K and
// FTopK <= FDepth. Coded by Claude (AI).
__kernel void cai_topk_values
(
  const int FCellCnt,
  const int FDepth,
  const int FTopK,
  __global const float* FSource,
  __global float* FOut
)
{
  const int c = get_global_id(0);
  if (c >= FCellCnt) return;
  const int base = c * FDepth;
  float topVal[CAI_TOPK_GATE_MAX_K];
  int kept = 0;
  const int lastK = FTopK - 1;
  for (int d = 0; d < FDepth; d++)
  {
    const float val = FSource[base + d];
    if ((kept == FTopK) && !(val > topVal[lastK])) continue;
    if (kept < FTopK) kept++;
    int ins = kept - 1;
    while ((ins > 0) && (val > topVal[ins - 1]))
    {
      topVal[ins] = topVal[ins - 1];
      ins--;
    }
    topVal[ins] = val;
  }
  const int outBase = c * FTopK;
  for (int i = 0; i < kept; i++) FOut[outBase + i] = topVal[i];
} // end of kernel

// Device twin of TNNetMoEExpertBankGateUp.BuildSlotMap over a router output
// left in OpenCL memory (FTokenCnt rows of FNumExperts gate weights): a token's
// slots take its non-zero gates in ascending expert order, at most FTopK. A
// TNNetTopKGate router never exceeds FTopK, so the break only mirrors the host.
// Slots past FSlotCount[t] keep stale values; every reader stops at the count.
// One work-item per token. Coded by Claude (AI).
__kernel void cai_moe_build_slot_map
(
  const int FTokenCnt,
  const int FNumExperts,
  const int FTopK,
  __global const float* FGate,
  __global int*   FSlotExpert,
  __global float* FSlotGate,
  __global int*   FSlotCount
)
{
  const int t = get_global_id(0);
  if (t >= FTokenCnt) return;
  const int gateBase = t * FNumExperts;
  const int pairBase = t * FTopK;
  int slot = 0;
  for (int e = 0; e < FNumExperts; e++)
  {
    const float g = FGate[gateBase + e];
    if (g != 0.0f)
    {
      if (slot >= FTopK) break;
      FSlotExpert[pairBase + slot] = e;
      FSlotGate[pairBase + slot] = g;
      slot++;
    }
  }
  FSlotCount[t] = slot;
} // end of kernel

// 3D Gaussian Splatting (TGaussianSplatRasterizerCL). CAI_GAUSSIAN_SPLAT_TILE
// must equal GaussianSplatTileSize in neuralgaussiansplat.pas.
#define CAI_GAUSSIAN_SPLAT_TILE 16
#define CAI_GAUSSIAN_SPLAT_BATCH (CAI_GAUSSIAN_SPLAT_TILE * CAI_GAUSSIAN_SPLAT_TILE)

static inline int cai_gaussian_splat_clamp_tile(const float FCoordinate, const int FTileCount)
{
  // Clamped in float before the conversion: a vectorized kernel may convert
  // the coordinates of culled Gaussians too, and out-of-range ones trap.
  return (int)fmax(0.0f, fmin(FCoordinate, (float)FTileCount));
}

// TGaussianSplatRasterizer.Preprocess, one work-item per Gaussian: view-space
// mean, 2D conic (J W Sigma W^T J^T + 0.3 I inverted), 3-sigma radius, SH colour
// and tile rect. FCamera: WorldToView[12], FocalX, FocalY, PrincipalX,
// PrincipalY, camera centre xyz, near plane. FRadii[g] = 0 marks a culled one.
__kernel void cai_gaussian_splat_preprocess
(
  const int FGaussianCount,
  const int FSHDegree,
  const int FSHCoefCount,
  const int FWidth,
  const int FHeight,
  const int FTileCountX,
  const int FTileCountY,
  __global const float* FCamera,
  __global const float* FPositions,
  __global const float* FScales,
  __global const float* FRotations,
  __global const float* FOpacities,
  __global const float* FSHCoefs,
  __global float* FMeansImage,
  __global float* FDepths,
  __global int* FRadii,
  __global float* FConicOpacity,
  __global float* FColors,
  __global int* FTileRects
)
{
  const int g = get_global_id(0);
  if (g >= FGaussianCount) return;
  FRadii[g] = 0;
  const float px = FPositions[3 * g];
  const float py = FPositions[3 * g + 1];
  const float pz = FPositions[3 * g + 2];
  const float viewX = FCamera[0] * px + FCamera[1] * py + FCamera[2] * pz + FCamera[3];
  const float viewY = FCamera[4] * px + FCamera[5] * py + FCamera[6] * pz + FCamera[7];
  const float viewZ = FCamera[8] * px + FCamera[9] * py + FCamera[10] * pz + FCamera[11];
  if (viewZ <= FCamera[19]) return;
  const float focalX = FCamera[12];
  const float focalY = FCamera[13];
  const float invZ = 1.0f / viewZ;
  const float limitX = 1.3f * (float)FWidth / (2.0f * focalX);
  const float limitY = 1.3f * (float)FHeight / (2.0f * focalY);
  const float clampedX = fmin(limitX, fmax(-limitX, viewX * invZ)) * viewZ;
  const float clampedY = fmin(limitY, fmax(-limitY, viewY * invZ)) * viewZ;
  const float j00 = focalX * invZ;
  const float j02 = -focalX * clampedX * invZ * invZ;
  const float j11 = focalY * invZ;
  const float j12 = -focalY * clampedY * invZ * invZ;
  const float a0 = j00 * FCamera[0] + j02 * FCamera[8];
  const float a1 = j00 * FCamera[1] + j02 * FCamera[9];
  const float a2 = j00 * FCamera[2] + j02 * FCamera[10];
  const float b0 = j11 * FCamera[4] + j12 * FCamera[8];
  const float b1 = j11 * FCamera[5] + j12 * FCamera[9];
  const float b2 = j11 * FCamera[6] + j12 * FCamera[10];
  const float qw = FRotations[4 * g];
  const float qx = FRotations[4 * g + 1];
  const float qy = FRotations[4 * g + 2];
  const float qz = FRotations[4 * g + 3];
  const float r00 = 1.0f - 2.0f * (qy * qy + qz * qz), r01 = 2.0f * (qx * qy - qw * qz), r02 = 2.0f * (qx * qz + qw * qy);
  const float r10 = 2.0f * (qx * qy + qw * qz), r11 = 1.0f - 2.0f * (qx * qx + qz * qz), r12 = 2.0f * (qy * qz - qw * qx);
  const float r20 = 2.0f * (qx * qz - qw * qy), r21 = 2.0f * (qy * qz + qw * qx), r22 = 1.0f - 2.0f * (qx * qx + qy * qy);
  const float varX = FScales[3 * g] * FScales[3 * g];
  const float varY = FScales[3 * g + 1] * FScales[3 * g + 1];
  const float varZ = FScales[3 * g + 2] * FScales[3 * g + 2];
  const float c0 = r00 * r00 * varX + r01 * r01 * varY + r02 * r02 * varZ;
  const float c1 = r00 * r10 * varX + r01 * r11 * varY + r02 * r12 * varZ;
  const float c2 = r00 * r20 * varX + r01 * r21 * varY + r02 * r22 * varZ;
  const float c3 = r10 * r10 * varX + r11 * r11 * varY + r12 * r12 * varZ;
  const float c4 = r10 * r20 * varX + r11 * r21 * varY + r12 * r22 * varZ;
  const float c5 = r20 * r20 * varX + r21 * r21 * varY + r22 * r22 * varZ;
  const float sa0 = c0 * a0 + c1 * a1 + c2 * a2;
  const float sa1 = c1 * a0 + c3 * a1 + c4 * a2;
  const float sa2 = c2 * a0 + c4 * a1 + c5 * a2;
  const float covA = a0 * sa0 + a1 * sa1 + a2 * sa2 + 0.3f;
  const float covB = b0 * sa0 + b1 * sa1 + b2 * sa2;
  const float covC = b0 * (c0 * b0 + c1 * b1 + c2 * b2) +
    b1 * (c1 * b0 + c3 * b1 + c4 * b2) + b2 * (c2 * b0 + c4 * b1 + c5 * b2) + 0.3f;
  const float det = covA * covC - covB * covB;
  if (det <= 0.0f) return;
  const float invDet = 1.0f / det;
  const float midValue = 0.5f * (covA + covC);
  const float lambda1 = midValue + sqrt(fmax(0.1f, midValue * midValue - det));
  const int radius = (int)fmin(ceil(3.0f * sqrt(lambda1)), 1e8f);
  const float meanX = focalX * viewX * invZ + FCamera[14];
  const float meanY = focalY * viewY * invZ + FCamera[15];
  const float invTileSize = 1.0f / (float)CAI_GAUSSIAN_SPLAT_TILE;
  const float tileExtent = (float)(CAI_GAUSSIAN_SPLAT_TILE - 1);
  const int minTileX = cai_gaussian_splat_clamp_tile((meanX - radius) * invTileSize, FTileCountX);
  const int minTileY = cai_gaussian_splat_clamp_tile((meanY - radius) * invTileSize, FTileCountY);
  const int maxTileX = cai_gaussian_splat_clamp_tile((meanX + radius + tileExtent) * invTileSize, FTileCountX);
  const int maxTileY = cai_gaussian_splat_clamp_tile((meanY + radius + tileExtent) * invTileSize, FTileCountY);
  if ((maxTileX <= minTileX) || (maxTileY <= minTileY)) return;
  float basis[16];
  basis[0] = 0.28209479177387814f;
  if (FSHDegree > 0)
  {
    float dirX = px - FCamera[16];
    float dirY = py - FCamera[17];
    float dirZ = pz - FCamera[18];
    float invLength = dirX * dirX + dirY * dirY + dirZ * dirZ;
    if (invLength > 0.0f) invLength = 1.0f / sqrt(invLength);
    dirX *= invLength;
    dirY *= invLength;
    dirZ *= invLength;
    basis[1] = -0.4886025119029199f * dirY;
    basis[2] = 0.4886025119029199f * dirZ;
    basis[3] = -0.4886025119029199f * dirX;
    if (FSHDegree > 1)
    {
      const float xx = dirX * dirX, yy = dirY * dirY, zz = dirZ * dirZ;
      const float xy = dirX * dirY, yz = dirY * dirZ, xz = dirX * dirZ;
      basis[4] = 1.0925484305920792f * xy;
      basis[5] = -1.0925484305920792f * yz;
      basis[6] = 0.31539156525252005f * (2.0f * zz - xx - yy);
      basis[7] = -1.0925484305920792f * xz;
      basis[8] = 0.5462742152960396f * (xx - yy);
      if (FSHDegree > 2)
      {
        basis[9] = -0.5900435899266435f * dirY * (3.0f * xx - yy);
        basis[10] = 2.890611442640554f * xy * dirZ;
        basis[11] = -0.4570457994644658f * dirY * (4.0f * zz - xx - yy);
        basis[12] = 0.3731763325901154f * dirZ * (2.0f * zz - 3.0f * xx - 3.0f * yy);
        basis[13] = -0.4570457994644658f * dirX * (4.0f * zz - xx - yy);
        basis[14] = 1.445305721320277f * dirZ * (xx - yy);
        basis[15] = -0.5900435899266435f * dirX * (xx - 3.0f * yy);
      }
    }
  }
  const int shBase = 3 * FSHCoefCount * g;
  for (int channel = 0; channel < 3; channel++)
  {
    float sum = 0.5f;
    for (int coef = 0; coef < FSHCoefCount; coef++)
      sum += basis[coef] * FSHCoefs[shBase + 3 * coef + channel];
    FColors[3 * g + channel] = fmax(sum, 0.0f);
  }
  FRadii[g] = radius;
  FDepths[g] = viewZ;
  FMeansImage[2 * g] = meanX;
  FMeansImage[2 * g + 1] = meanY;
  FConicOpacity[4 * g] = covC * invDet;
  FConicOpacity[4 * g + 1] = -covB * invDet;
  FConicOpacity[4 * g + 2] = covA * invDet;
  FConicOpacity[4 * g + 3] = FOpacities[g];
  FTileRects[4 * g] = minTileX;
  FTileRects[4 * g + 1] = minTileY;
  FTileRects[4 * g + 2] = maxTileX;
  FTileRects[4 * g + 3] = maxTileY;
} // end of kernel

// TGaussianSplatRasterizer.BlendTile with one 16x16 work-group per tile and one
// work-item per pixel: the tile's depth-sorted list is staged through local
// memory one batch at a time, and the group stops when every pixel is opaque.
__kernel void cai_gaussian_splat_blend
(
  const int FWidth,
  const int FHeight,
  const int FTileCountX,
  const float FBackgroundRed,
  const float FBackgroundGreen,
  const float FBackgroundBlue,
  __global const int* FTileRanges,
  __global const int* FTileGaussianList,
  __global const float* FMeansImage,
  __global const float* FConicOpacity,
  __global const float* FColors,
  __global float* FOutput
)
{
  __local float stagedMean[2 * CAI_GAUSSIAN_SPLAT_BATCH];
  __local float stagedConic[4 * CAI_GAUSSIAN_SPLAT_BATCH];
  __local float stagedColor[3 * CAI_GAUSSIAN_SPLAT_BATCH];
  __local int doneCount;
  const int localX = get_local_id(0);
  const int localY = get_local_id(1);
  const int lid = localY * CAI_GAUSSIAN_SPLAT_TILE + localX;
  const int pixelX = get_group_id(0) * CAI_GAUSSIAN_SPLAT_TILE + localX;
  const int pixelY = get_group_id(1) * CAI_GAUSSIAN_SPLAT_TILE + localY;
  const int tile = get_group_id(1) * FTileCountX + get_group_id(0);
  const int firstListPos = FTileRanges[2 * tile];
  const int endListPos = FTileRanges[2 * tile + 1];
  const int inside = (pixelX < FWidth) && (pixelY < FHeight);
  int done = !inside;
  if (lid == 0) doneCount = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (done) atomic_inc(&doneCount);
  float transmittance = 1.0f;
  float sumRed = 0.0f, sumGreen = 0.0f, sumBlue = 0.0f;
  for (int batchStart = firstListPos; batchStart < endListPos; batchStart += CAI_GAUSSIAN_SPLAT_BATCH)
  {
    // doneCount only changes after the staging barrier below, so every
    // work-item reads the same value here and the break is uniform.
    barrier(CLK_LOCAL_MEM_FENCE);
    if (doneCount == CAI_GAUSSIAN_SPLAT_BATCH) break;
    const int fetchPos = batchStart + lid;
    if (fetchPos < endListPos)
    {
      const int g = FTileGaussianList[fetchPos];
      stagedMean[2 * lid] = FMeansImage[2 * g];
      stagedMean[2 * lid + 1] = FMeansImage[2 * g + 1];
      stagedConic[4 * lid] = FConicOpacity[4 * g];
      stagedConic[4 * lid + 1] = FConicOpacity[4 * g + 1];
      stagedConic[4 * lid + 2] = FConicOpacity[4 * g + 2];
      stagedConic[4 * lid + 3] = FConicOpacity[4 * g + 3];
      stagedColor[3 * lid] = FColors[3 * g];
      stagedColor[3 * lid + 1] = FColors[3 * g + 1];
      stagedColor[3 * lid + 2] = FColors[3 * g + 2];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!done)
    {
      const int batchCount = min(CAI_GAUSSIAN_SPLAT_BATCH, endListPos - batchStart);
      for (int j = 0; j < batchCount; j++)
      {
        const float deltaX = stagedMean[2 * j] - (float)pixelX;
        const float deltaY = stagedMean[2 * j + 1] - (float)pixelY;
        const float power = -0.5f * (stagedConic[4 * j] * deltaX * deltaX +
          stagedConic[4 * j + 2] * deltaY * deltaY) - stagedConic[4 * j + 1] * deltaX * deltaY;
        if (power > 0.0f) continue;
        const float alpha = fmin(0.99f, stagedConic[4 * j + 3] * cai_exp_floored(power));
        if (alpha < 1.0f / 255.0f) continue;
        const float nextTransmittance = transmittance * (1.0f - alpha);
        if (nextTransmittance < 0.0001f)
        {
          done = 1;
          atomic_inc(&doneCount);
          break;
        }
        const float weight = alpha * transmittance;
        sumRed += stagedColor[3 * j] * weight;
        sumGreen += stagedColor[3 * j + 1] * weight;
        sumBlue += stagedColor[3 * j + 2] * weight;
        transmittance = nextTransmittance;
      }
    }
  }
  if (inside)
  {
    const int outputPos = (pixelY * FWidth + pixelX) * 3;
    FOutput[outputPos] = sumRed + transmittance * FBackgroundRed;
    FOutput[outputPos + 1] = sumGreen + transmittance * FBackgroundGreen;
    FOutput[outputPos + 2] = sumBlue + transmittance * FBackgroundBlue;
  }
} // end of kernel
