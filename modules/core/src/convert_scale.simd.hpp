// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html


#include "precomp.hpp"
#include "convert.hpp"
#include "opencv2/core/private/static_pruning_inst.hpp"
#include <array>
#include <utility>

namespace cv {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

BinaryFunc getCvtScaleAbsFunc(int depth);
BinaryFunc getConvertScaleFunc(int sdepth, int ddepth);
template <int StaticD>
BinaryFunc getCvtScaleAbsFunc(int depth);
template <typename Spec>
BinaryFunc getConvertScaleFunc(int sdepth, int ddepth);

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

/****************************************************************************************\
*                                convertScale[Abs]                                       *
\****************************************************************************************/

template<typename _Ts, typename _Td> inline void
cvtabs_32f( const _Ts* src, size_t sstep, _Td* dst, size_t dstep,
            Size size, float a, float b )
{
#if (CV_SIMD || CV_SIMD_SCALABLE)
    v_float32 va = vx_setall_f32(a), vb = vx_setall_f32(b);
    const int VECSZ = VTraits<v_float32>::vlanes()*2;
    // GCC miscompiles this scalable block only on VLEN=128 RVV (opencv/issues/26936);
    // use scalar there, keep SIMD on wider vectors. Ask the hardware for VLEN directly:
    // vlanes() would depend on the LMUL the universal intrinsics happen to use.
#if (CV_RVV && CV_SIMD_SCALABLE && defined(__GNUC__) && !defined(__clang__))
    const bool useSIMD = __riscv_vlenb()*8 != 128;
#else
    const bool useSIMD = true;
#endif
#endif
    sstep /= sizeof(src[0]);
    dstep /= sizeof(dst[0]);

    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
    {
        int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
        if( useSIMD )
        for( ; j < size.width; j += VECSZ )
        {
            if( j > size.width - VECSZ )
            {
                if( j == 0 || src == (_Ts*)dst )
                    break;
                j = size.width - VECSZ;
            }
            v_float32 v0, v1;
            vx_load_pair_as(src + j, v0, v1);
            v0 = v_fma(v0, va, vb);
            v1 = v_fma(v1, va, vb);
            v_store_pair_as(dst + j, v_abs(v0), v_abs(v1));
        }
#endif
        for( ; j < size.width; j++ )
            dst[j] = saturate_cast<_Td>(std::abs(src[j]*a + b));
    }
}

static void
cvtabs_32f( const bool* src_, size_t sstep,
            uchar* dst, size_t dstep,
            Size size, float a, float b )
{
    const uchar* src = (const uchar*)src_;
    uchar v0 = saturate_cast<uchar>(std::abs(b));
    uchar v1 = saturate_cast<uchar>(std::abs(a + b));
    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
    {
        for (int j = 0; j < size.width; j++)
            dst[j] = src[j] != 0 ? v1 : v0;
    }
}

template<typename _Ts, typename _Td> inline void
cvt_32f( const _Ts* src, size_t sstep, _Td* dst, size_t dstep,
         Size size, float a, float b )
{
#if (CV_SIMD || (CV_SIMD_SCALABLE && !(defined(__GNUC__) && !defined(__clang__))) )
    v_float32 va = vx_setall_f32(a), vb = vx_setall_f32(b);
    const int VECSZ = VTraits<v_float32>::vlanes()*2;
#endif
    sstep /= sizeof(src[0]);
    dstep /= sizeof(dst[0]);

    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
    {
        int j = 0;
// Excluding GNU in CV_SIMD_SCALABLE because of "opencv/issues/26936"
#if (CV_SIMD || (CV_SIMD_SCALABLE && !(defined(__GNUC__) && !defined(__clang__))) )
        for( ; j < size.width; j += VECSZ )
        {
            if( j > size.width - VECSZ )
            {
                if( j == 0 || src == (_Ts*)dst )
                    break;
                j = size.width - VECSZ;
            }
            v_float32 v0, v1;
            vx_load_pair_as(src + j, v0, v1);
            v0 = v_fma(v0, va, vb);
            v1 = v_fma(v1, va, vb);
            v_store_pair_as(dst + j, v0, v1);
        }
#endif
        for( ; j < size.width; j++ )
            dst[j] = saturate_cast<_Td>(src[j]*a + b);
    }
}

// variant for conversions 16f <-> ... w/o unrolling
template<typename _Ts, typename _Td> inline void
cvt1_32f( const _Ts* src, size_t sstep, _Td* dst, size_t dstep,
          Size size, float a, float b )
{
#if (CV_SIMD || CV_SIMD_SCALABLE)
    v_float32 va = vx_setall_f32(a), vb = vx_setall_f32(b);
    const int VECSZ = VTraits<v_float32>::vlanes();
#endif
    sstep /= sizeof(src[0]);
    dstep /= sizeof(dst[0]);

    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
    {
        int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
        for( ; j < size.width; j += VECSZ )
        {
            if( j > size.width - VECSZ )
            {
                if( j == 0 || src == (_Ts*)dst )
                    break;
                j = size.width - VECSZ;
            }
            v_float32 v0;
            vx_load_as(src + j, v0);
            v0 = v_fma(v0, va, vb);
            v_store_as(dst + j, v0);
        }
#endif
        for( ; j < size.width; j++ )
            dst[j] = saturate_cast<_Td>(src[j]*a + b);
    }
}


template<typename _Ts, typename _Td> inline void
cvt_64f( const _Ts* src, size_t sstep, _Td* dst, size_t dstep,
         Size size, double a, double b )
{
#if (CV_SIMD_64F || (CV_SIMD_SCALABLE_64F && !(defined(__GNUC__) && !defined(__clang__))) )
    v_float64 va = vx_setall_f64(a), vb = vx_setall_f64(b);
    const int VECSZ = VTraits<v_float64>::vlanes()*2;
#endif
    sstep /= sizeof(src[0]);
    dstep /= sizeof(dst[0]);

    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
    {
        int j = 0;
// Excluding GNU in CV_SIMD_SCALABLE because of "opencv/issues/26936"
#if (CV_SIMD_64F || (CV_SIMD_SCALABLE_64F && !(defined(__GNUC__) && !defined(__clang__))) )
        for( ; j < size.width; j += VECSZ )
        {
            if( j > size.width - VECSZ )
            {
                if( j == 0 || src == (_Ts*)dst )
                    break;
                j = size.width - VECSZ;
            }
            v_float64 v0, v1;
            vx_load_pair_as(src + j, v0, v1);
            v0 = v_fma(v0, va, vb);
            v1 = v_fma(v1, va, vb);
            v_store_pair_as(dst + j, v0, v1);
        }
#endif
        for( ; j < size.width; j++ )
            dst[j] = saturate_cast<_Td>(src[j]*a + b);
    }
}

//==================================================================================================

template<typename _Ts>
static void cvtScaleAbsVecKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                                 uchar* dst_, size_t dstep, Size size, void* scale_)
{
    const double* scale = (const double*)scale_;
    cvtabs_32f((const _Ts*)src_, sstep, dst_, dstep, size, (float)scale[0], (float)scale[1]);
}

template<typename _Ts>
static void cvtScaleAbsScalarKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                                    uchar* dst, size_t dstep, Size size, void* scale_)
{
    const _Ts* src = (const _Ts*)src_;
    const double* scale = (const double*)scale_;
    float a = (float)scale[0], b = (float)scale[1];
    sstep /= sizeof(src[0]);
    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
        for( int j = 0; j < size.width; j++ )
            dst[j] = saturate_cast<uchar>(std::abs((float)src[j]*a + b));
}

template<typename _Ts, typename _Td>
static void cvtScale32fKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                              uchar* dst_, size_t dstep, Size size, void* scale_)
{
    const double* scale = (const double*)scale_;
    cvt_32f((const _Ts*)src_, sstep, (_Td*)dst_, dstep, size, (float)scale[0], (float)scale[1]);
}

template<typename _Ts, typename _Td>
static void cvtScale1_32fKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                                uchar* dst_, size_t dstep, Size size, void* scale_)
{
    const double* scale = (const double*)scale_;
    cvt1_32f((const _Ts*)src_, sstep, (_Td*)dst_, dstep, size, (float)scale[0], (float)scale[1]);
}

template<typename _Ts, typename _Td>
static void cvtScale64fKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                              uchar* dst_, size_t dstep, Size size, void* scale_)
{
    const double* scale = (const double*)scale_;
    cvt_64f((const _Ts*)src_, sstep, (_Td*)dst_, dstep, size, scale[0], scale[1]);
}

template<typename _Ts, typename _Tw>
static void cvtScaleToBoolKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                                 uchar* dst, size_t dstep, Size size, void* scale_)
{
    const _Ts* src = (const _Ts*)src_;
    const double* scale = (const double*)scale_;
    _Tw a = (_Tw)scale[0], b = (_Tw)scale[1];
    sstep /= sizeof(src[0]);
    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
        for( int j = 0; j < size.width; j++ )
            dst[j] = (bool)((_Tw)src[j]*a + b != 0);
}

template<typename _Td, typename _Tw>
static void cvtScaleBoolToKernel(const uchar* src, size_t sstep, const uchar*, size_t,
                                 uchar* dst_, size_t dstep, Size size, void* scale_)
{
    _Td* dst = (_Td*)dst_;
    const double* scale = (const double*)scale_;
    _Tw a = (_Tw)scale[0], b = (_Tw)scale[1];
    _Td v0 = saturate_cast<_Td>(b), v1 = saturate_cast<_Td>(a + b);
    dstep /= sizeof(dst[0]);
    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
        for( int j = 0; j < size.width; j++ )
            dst[j] = src[j] != 0 ? v1 : v0;
}

template<typename _Ts, typename _Td, typename _Tw>
static void cvtScaleScalarKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                                 uchar* dst_, size_t dstep, Size size, void* scale_)
{
    const _Ts* src = (const _Ts*)src_;
    _Td* dst = (_Td*)dst_;
    const double* scale = (const double*)scale_;
    _Tw a = (_Tw)scale[0], b = (_Tw)scale[1];
    sstep /= sizeof(src[0]);
    dstep /= sizeof(dst[0]);
    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
        for( int j = 0; j < size.width; j++ )
            dst[j] = saturate_cast<_Td>((_Tw)src[j]*a + b);
}

// convertTo(dst, depth, alpha, beta) path -- real quantization. Reuses convert.hpp's fast path.
// Double precision here matches the scalar reference (wtype)x*a+b bit-for-bit.
template<int bias, bool fnuz> static void
cvtScaleF32ToFp8(const uchar* src_, size_t sstep, const uchar*, size_t,
                 uchar* dst, size_t dstep, Size size, void* scale_)
{
    CV_INSTRUMENT_REGION();
    const float* src = (const float*)src_;
    const double* scale = (const double*)scale_;
    double a = scale[0], b = scale[1];
    sstep /= sizeof(src[0]);

    for (int i = 0; i < size.height; i++, src += sstep, dst += dstep)
    {
        int j = 0;
#if (CV_SIMD_64F || CV_SIMD_SCALABLE_64F)
        v_float64 va = vx_setall_f64(a), vb = vx_setall_f64(b);
        const int LANES32 = VTraits<v_float32>::vlanes();
        const int VECSZ = LANES32 * 4;
        float scaled[VTraits<v_float32>::max_nlanes * 4];
        for (; j <= size.width - VECSZ; j += VECSZ)
        {
            v_float32 vf0, vf1, vf2, vf3;
            v_float64 d0, d1;

            vx_load_pair_as(src + j + 0 * LANES32, d0, d1);
            d0 = v_add(v_mul(d0, va), vb);
            d1 = v_add(v_mul(d1, va), vb);
            vf0 = v_cvt_f32(d0, d1);
            v_store(scaled + 0 * LANES32, vf0);

            vx_load_pair_as(src + j + 1 * LANES32, d0, d1);
            d0 = v_add(v_mul(d0, va), vb);
            d1 = v_add(v_mul(d1, va), vb);
            vf1 = v_cvt_f32(d0, d1);
            v_store(scaled + 1 * LANES32, vf1);

            vx_load_pair_as(src + j + 2 * LANES32, d0, d1);
            d0 = v_add(v_mul(d0, va), vb);
            d1 = v_add(v_mul(d1, va), vb);
            vf2 = v_cvt_f32(d0, d1);
            v_store(scaled + 2 * LANES32, vf2);

            vx_load_pair_as(src + j + 3 * LANES32, d0, d1);
            d0 = v_add(v_mul(d0, va), vb);
            d1 = v_add(v_mul(d1, va), vb);
            vf3 = v_cvt_f32(d0, d1);
            v_store(scaled + 3 * LANES32, vf3);

            encodeFp8Vec4<bias, fnuz>(vf0, vf1, vf2, vf3, scaled, VECSZ, dst + j);
        }
        vx_cleanup();
#endif
        for (; j < size.width; j++)
            dst[j] = fp8_detail::encodeE4M3((float)((double)src[j]*a + b), bias, fnuz);
    }
}

// Compile-time selector for cv::convertScaleAbs (S -> CV_8U):
// FP8 inputs decode via scalar LUT; all other depths use the vectorized f32 loop.
template<int S>
static constexpr BinaryFunc getCvtScaleAbsKernel()
{
    using Ts = traits::DepthToType_t<S>;
    if constexpr (S == CV_8F_E4M3FN || S == CV_8F_E4M3FNUZ)
        return &cvtScaleAbsScalarKernel<Ts>;
    else
        return &cvtScaleAbsVecKernel<Ts>;
}

// Compile-time selector for scaled S -> D conversion (dst = saturate_cast<D>(src * alpha + beta)).
template<int S, int D>
static constexpr BinaryFunc getCvtScaleKernel()
{
    using Ts = traits::DepthToType_t<S>;
    using Td = traits::DepthToType_t<D>;
    if constexpr (S == CV_8F_E4M3FN || S == CV_8F_E4M3FNUZ ||
                  D == CV_8F_E4M3FN || D == CV_8F_E4M3FNUZ) {
        // bool is stored as 0/1 byte -> reuse uchar path; f32 -> FP8 has a vectorized encoder;
        // remaining FP8 pairs use scalar double intermediate to match reference rounding.
        if constexpr (S == CV_Bool) return getCvtScaleKernel<CV_8U, D>();
        else if constexpr (S == CV_32F && D == CV_8F_E4M3FN) return &cvtScaleF32ToFp8<7, false>;
        else if constexpr (S == CV_32F && D == CV_8F_E4M3FNUZ) return &cvtScaleF32ToFp8<8, true>;
        else return &cvtScaleScalarKernel<Ts, Td, double>;
    } else if constexpr (S == CV_Bool) {
        // Bool source only takes 0/1 -> precompute beta and alpha+beta in float or double.
        if constexpr (D == CV_64U || D == CV_64S || D == CV_64F)
            return &cvtScaleBoolToKernel<Td, double>;
        else
            return &cvtScaleBoolToKernel<Td, float>;
    } else if constexpr (D == CV_Bool) {
        return &cvtScaleToBoolKernel<Ts, float>;
    } else if constexpr (D == CV_64F || D == CV_64U || D == CV_64S ||
                          (S == CV_32S && (D == CV_32U || D == CV_32S)) ||
                          (S == CV_64F && (D == CV_32U || D == CV_32S || D == CV_32F))) {
        // 64-bit dsts, 32S -> 32U/32S, and 64F -> 32-bit require double arithmetic to preserve
        // integer exactness and 64-bit dynamic range.
        return &cvtScale64fKernel<Ts, Td>;
    } else if constexpr (D == CV_16F || D == CV_16BF ||
                          ((S == CV_16F || S == CV_16BF) && D != CV_8U && D != CV_8S)) {
        // Single-vector f32 loop for 16-bit floats (except 16F/16BF -> 8U/8S which uses pair loop).
        return &cvtScale1_32fKernel<Ts, Td>;
    } else {
        // Default pair-unrolled f32 SIMD scaling kernel.
        return &cvtScale32fKernel<Ts, Td>;
    }
}

// Build 1D (convertScaleAbs) and 2D (convertScale) constexpr dispatch tables over 0..CV_DEPTH_CURR_MAX-1.
template<int... Ss>
static constexpr std::array<BinaryFunc, CV_DEPTH_CURR_MAX>
makeCvtScaleAbsTable(std::integer_sequence<int, Ss...>)
{
    return { getCvtScaleAbsKernel<Ss>()... };
}

template <int D, int S>
struct CvtScaleKernelOf { static constexpr BinaryFunc value = getCvtScaleKernel<S, D>(); };

BinaryFunc getCvtScaleAbsFunc(int depth)
{
    static constexpr auto tab =
        makeCvtScaleAbsTable(std::make_integer_sequence<int, CV_DEPTH_CURR_MAX>{});
    BinaryFunc func = ((unsigned)depth < CV_DEPTH_CURR_MAX) ? tab[depth] : nullptr;
    CV_Assert(func != 0);
    return func;
}

BinaryFunc getConvertScaleFunc(int sdepth_, int ddepth_)
{
    BinaryFunc func = cv::detail::lookupTable2D<BinaryFunc, CV_DEPTH_CURR_MAX, CV_DEPTH_CURR_MAX, CvtScaleKernelOf>(
        CV_MAT_DEPTH(ddepth_), CV_MAT_DEPTH(sdepth_));
    CV_Assert(func != 0);
    return func;
}

template <int StaticD>
BinaryFunc getCvtScaleAbsFunc(int depth_)
{
    CV_UNUSED(depth_);
    BinaryFunc func = nullptr;
    if constexpr (StaticD >= 0 && StaticD < CV_DEPTH_CURR_MAX)
        func = getCvtScaleAbsKernel<StaticD>();
    CV_Assert(func != 0);
    return func;
}

#define CV_INST_CSA_SIMD_(D, _) template BinaryFunc getCvtScaleAbsFunc<D>(int);
CV_FOR_EACH_STATIC_DEPTH_(CV_INST_CSA_SIMD_, 0)
#undef CV_INST_CSA_SIMD_

template <typename Spec>
BinaryFunc getConvertScaleFunc(int sdepth_, int ddepth_)
{
    BinaryFunc func = cv::detail::lookupTable2D<BinaryFunc, CV_DEPTH_CURR_MAX, CV_DEPTH_CURR_MAX, CvtScaleKernelOf, Spec::kD, Spec::kS>(
        CV_MAT_DEPTH(ddepth_), CV_MAT_DEPTH(sdepth_));
    CV_Assert(func != 0);
    return func;
}

#define CV_INST_CVTS_SIMD_(D, S) \
  template BinaryFunc getConvertScaleFunc<cv::detail::StaticSpec<S, D>>(int, int);
CV_FOR_EACH_STATIC_DEPTH_PAIR_(CV_INST_CVTS_SIMD_)
#undef CV_INST_CVTS_SIMD_

#endif

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace
