// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "precomp.hpp"
#include "convert.hpp"
#include "opencv2/core/private/static_pruning_inst.hpp"

#if !defined(OPENCV_SUPRESS_WARNING_AVX2_WITHOUT_FP16C) && \
    (defined(__GNUC__) && defined(__AVX2__) && !defined(__F16C__))
#warning "Non-optimal compiler flags: AVX2 without FP16. Generated code is very slow. Consider adding '-mf16c' compiler option."
#endif

namespace cv {
namespace hal {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

void cvt16f32f(const hfloat* src, float* dst, int len);
void cvt32f16f(const float* src, hfloat* dst, int len);
void cvt16bf32f(const bfloat* src, float* dst, int len);
void cvt32f16bf(const float* src, bfloat* dst, int len);
void addRNGBias32f(float* arr, const float* scaleBiasPairs, int len, int cn);
void addRNGBias64f(double* arr, const double* scaleBiasPairs, int len, int cn);

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv::hal

CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

BinaryFunc getConvertFunc(int sdepth, int ddepth);
template <typename Spec>
BinaryFunc getConvertFunc(int sdepth, int ddepth);

CV_CPU_OPTIMIZATION_NAMESPACE_END

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

namespace hal {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

BinaryFunc getConvertFunc(int sdepth, int ddepth);

void cvt16f32f( const hfloat* src, float* dst, int len )
{
    CV_INSTRUMENT_REGION();
    int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_float32>::vlanes();
    for( ; j < len; j += VECSZ )
    {
        if( j > len - VECSZ )
        {
            if( j == 0 )
                break;
            j = len - VECSZ;
        }
        v_store(dst + j, vx_load_expand(src + j));
    }
#endif
    for( ; j < len; j++ )
        dst[j] = (float)src[j];
}

void cvt32f16f( const float* src, hfloat* dst, int len )
{
    CV_INSTRUMENT_REGION();
    int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_float32>::vlanes();
    for( ; j < len; j += VECSZ )
    {
        if( j > len - VECSZ )
        {
            if( j == 0 )
                break;
            j = len - VECSZ;
        }
        v_pack_store(dst + j, vx_load(src + j));
    }
#endif
    for( ; j < len; j++ )
        dst[j] = hfloat(src[j]);
}

void cvt32f16bf( const float* src, bfloat* dst, int len )
{
    CV_INSTRUMENT_REGION();
    int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int VECSZ = VTraits<v_float32>::vlanes();
    for( ; j < len; j += VECSZ )
    {
        if( j > len - VECSZ )
        {
            if( j == 0 )
                break;
            j = len - VECSZ;
        }
        v_pack_store(dst + j, vx_load(src + j));
    }
#endif
    for( ; j < len; j++ )
        dst[j] = bfloat(src[j]);
}

void addRNGBias32f( float* arr, const float* scaleBiasPairs, int len, int cn )
{
    CV_INSTRUMENT_REGION();
    if (cn == 1) {
        float bias = scaleBiasPairs[1];
        for( int i = 0; i < len; i++ ) {
            arr[i] += bias;
        }
    } else {
        int k = 0;
        len *= cn;
        cn--;
        for( int i = 0; i < len; i++ ) {
            arr[i] += scaleBiasPairs[k*2 + 1];
            k = (k + 1) & ((k >= cn) - 1);
        }
    }
}

void addRNGBias64f( double* arr, const double* scaleBiasPairs, int len, int cn )
{
    CV_INSTRUMENT_REGION();
    if (cn == 1) {
        double bias = scaleBiasPairs[1];
        for( int i = 0; i < len; i++ ) {
            arr[i] += bias;
        }
    } else {
        int k = 0;
        len *= cn;
        cn--;
        for( int i = 0; i < len; i++ ) {
            arr[i] += scaleBiasPairs[k*2 + 1];
            k = (k + 1) & ((k >= cn) - 1);
        }
    }
}

CV_CPU_OPTIMIZATION_NAMESPACE_END
} // namespace cv::hal

// cv::
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

template<typename _Ts, typename _Td, typename _Twvec> static inline void
cvt_( const _Ts* src, size_t sstep, _Td* dst, size_t dstep, Size size )
{
    sstep /= sizeof(src[0]);
    dstep /= sizeof(dst[0]);

    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
    {
        int j = 0;
// Excluding GNU in CV_SIMD_SCALABLE because of "opencv/issues/26936"
#if (CV_SIMD || (CV_SIMD_SCALABLE && !(defined(__GNUC__) && !defined(__clang__))) )
        const int VECSZ = VTraits<_Twvec>::vlanes()*2;
        for( ; j < size.width; j += VECSZ )
        {
            if( j > size.width - VECSZ )
            {
                if( j == 0 || src == (_Ts*)dst )
                    break;
                j = size.width - VECSZ;
            }
            _Twvec v0, v1;
            vx_load_pair_as(src + j, v0, v1);
            v_store_pair_as(dst + j, v0, v1);
        }
#endif
        for( ; j < size.width; j++ )
            dst[j] = saturate_cast<_Td>(src[j]);
    }
}

template<typename _Ts, typename _Td, typename dummy> static inline void
cvt_64f( const _Ts* src, size_t sstep, _Td* dst, size_t dstep, Size size )
{
    sstep /= sizeof(src[0]);
    dstep /= sizeof(dst[0]);

    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
    {
        int j = 0;
#if (CV_SIMD_64F || CV_SIMD_SCALABLE_64F)
        const int VECSZ = VTraits<v_float64>::vlanes()*2;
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
            v_store_pair_as(dst + j, v0, v1);
        }
#endif
        for( ; j < size.width; j++ )
            dst[j] = saturate_cast<_Td>(src[j]);
    }
}

// in order to reduce the code size, for (16f <-> ...) conversions
// we add a conversion function without loop unrolling
template<typename _Ts, typename _Td, typename _Twvec> static inline void
cvt1_( const _Ts* src, size_t sstep, _Td* dst, size_t dstep, Size size )
{
    sstep /= sizeof(src[0]);
    dstep /= sizeof(dst[0]);

    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
    {
        int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
        const int VECSZ = VTraits<_Twvec>::vlanes();
        for( ; j < size.width; j += VECSZ )
        {
            if( j > size.width - VECSZ )
            {
                if( j == 0 || src == (_Ts*)dst )
                    break;
                j = size.width - VECSZ;
            }
            _Twvec v;
            vx_load_as(src + j, v);
            v_store_as(dst + j, v);
        }
        vx_cleanup();
#endif
        for( ; j < size.width; j++ )
            dst[j] = saturate_cast<_Td>(src[j]);
    }
}

static void cvtCopy( const uchar* src, size_t sstep,
                     uchar* dst, size_t dstep, Size size, size_t elemsize)
{
    size_t len = size.width*elemsize;
    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
    {
        memcpy( dst, src, len );
    }
}

template<typename _Ts, typename _Td, typename _Twvec>
static void cvtVecKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                         uchar* dst_, size_t dstep, Size size, void*)
{
    CV_INSTRUMENT_REGION();
    cvt_<_Ts, _Td, _Twvec>((const _Ts*)src_, sstep, (_Td*)dst_, dstep, size);
}

template<typename _Ts, typename _Td, typename _Twvec>
static void cvtVec1Kernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                          uchar* dst_, size_t dstep, Size size, void*)
{
    CV_INSTRUMENT_REGION();
    cvt1_<_Ts, _Td, _Twvec>((const _Ts*)src_, sstep, (_Td*)dst_, dstep, size);
}

template<typename _Ts, typename _Td>
static void cvt64fKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                         uchar* dst_, size_t dstep, Size size, void*)
{
    CV_INSTRUMENT_REGION();
    cvt_64f<_Ts, _Td, void>((const _Ts*)src_, sstep, (_Td*)dst_, dstep, size);
}

template<typename _Ts, int Shift>
static void cvtToBoolKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                            uchar* dst, size_t dstep, Size size, void*)
{
    CV_INSTRUMENT_REGION();
    const _Ts* src = (const _Ts*)src_;
    sstep /= sizeof(src[0]);
    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
        for( int j = 0; j < size.width; j++ )
            dst[j] = (_Ts)(src[j] << Shift) != 0;
}

template<typename _Td, unsigned Scale>
static void cvtBoolToKernel(const uchar* src, size_t sstep, const uchar*, size_t,
                            uchar* dst_, size_t dstep, Size size, void*)
{
    CV_INSTRUMENT_REGION();
    _Td* dst = (_Td*)dst_;
    dstep /= sizeof(dst[0]);
    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
        for( int j = 0; j < size.width; j++ )
            dst[j] = (_Td)((src[j] != 0) * Scale);
}

template<typename _Ts, typename _Td>
static void cvtScalarKernel(const uchar* src_, size_t sstep, const uchar*, size_t,
                            uchar* dst_, size_t dstep, Size size, void*)
{
    CV_INSTRUMENT_REGION();
    const _Ts* src = (const _Ts*)src_;
    _Td* dst = (_Td*)dst_;
    sstep /= sizeof(src[0]);
    dstep /= sizeof(dst[0]);
    for( int i = 0; i < size.height; i++, src += sstep, dst += dstep )
        for( int j = 0; j < size.width; j++ )
            dst[j] = saturate_cast<_Td>(src[j]);
}

template<size_t ElemSize>
static void cvtCopyKernel(const uchar* src, size_t sstep, const uchar*, size_t,
                          uchar* dst, size_t dstep, Size size, void*)
{
    CV_INSTRUMENT_REGION();
    cvtCopy(src, sstep, dst, dstep, size, ElemSize);
}

// float32 -> FP8 encode via the shared building blocks in convert.hpp.
template<int bias, bool fnuz> static void
cvtF32ToFp8(const uchar* src_, size_t sstep, const uchar*, size_t,
            uchar* dst, size_t dstep, Size size, void*)
{
    CV_INSTRUMENT_REGION();
    const float* src = (const float*)src_;
    sstep /= sizeof(src[0]);

    for (int i = 0; i < size.height; i++, src += sstep, dst += dstep)
    {
        int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
        const int LANES32 = VTraits<v_int32>::vlanes();
        const int VECSZ = LANES32 * 4;
        for (; j <= size.width - VECSZ; j += VECSZ)
        {
            v_float32 vf0 = vx_load(src + j);
            v_float32 vf1 = vx_load(src + j + LANES32);
            v_float32 vf2 = vx_load(src + j + 2 * LANES32);
            v_float32 vf3 = vx_load(src + j + 3 * LANES32);
            encodeFp8Vec4<bias, fnuz>(vf0, vf1, vf2, vf3, src + j, VECSZ, dst + j);
        }
        vx_cleanup();
#endif
        for (; j < size.width; j++)
            dst[j] = fp8_detail::encodeE4M3(src[j], bias, fnuz);
    }
}

// FP8 -> float32: 256-entry decode table gathered via universal intrinsics (same table as scalar)
template<typename FP8>
static void cvtFp8ToF32(const uchar* src, size_t sstep, const uchar*, size_t,
                        uchar* dst_, size_t dstep, Size size, void*)
{
    CV_INSTRUMENT_REGION();
    float* dst = (float*)dst_;
    const float* tab = FP8::decodeLUT();
    dstep /= sizeof(dst[0]);
    for (int i = 0; i < size.height; i++, src += sstep, dst += dstep)
    {
        int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
        const int VECSZ = VTraits<v_float32>::vlanes();
        for (; j <= size.width - VECSZ; j += VECSZ)
            v_store(dst + j, v_lut(tab, v_reinterpret_as_s32(vx_load_expand_q(src + j))));
#endif
        for (; j < size.width; j++) dst[j] = tab[src[j]];
    }
}

// Compile-time selector for the unscaled S -> D conversion kernel.
// Ordered from specialized fast paths (copy, unsigned widening aliases, FP8, bool)
// down to generic SIMD kernels grouped by intermediate work-vector type.
template<int S, int D>
static constexpr BinaryFunc getCvtKernel()
{
    using Ts = traits::DepthToType_t<S>;
    using Td = traits::DepthToType_t<D>;
    if constexpr (S == D) {
        // Same-depth conversion is a pure element-width copy.
        return &cvtCopyKernel<sizeof(Ts)>;
    } else if constexpr (S == CV_8U && D == CV_16U) {
        // Unsigned widening to a strictly wider unsigned type never overflows the
        // matching signed type, so reuse the signed destination kernel to cut code size.
        return getCvtKernel<CV_8U, CV_16S>();
    } else if constexpr ((S == CV_8U || S == CV_16U) && D == CV_32U) {
        return getCvtKernel<S, CV_32S>();
    } else if constexpr ((S == CV_8U || S == CV_16U || S == CV_32U) && D == CV_64U) {
        return getCvtKernel<S, CV_64S>();
    } else if constexpr (S == CV_8F_E4M3FN || S == CV_8F_E4M3FNUZ ||
                          D == CV_8F_E4M3FN || D == CV_8F_E4M3FNUZ) {
        // FP8 conversions: bool is stored as 0/1 bytes (reuse CV_8U); f32 <-> FP8 has
        // dedicated SIMD encode / LUT decode paths; all other pairs use scalar saturate_cast.
        if constexpr (S == CV_Bool) return getCvtKernel<CV_8U, D>();
        else if constexpr (S == CV_32F && D == CV_8F_E4M3FN) return &cvtF32ToFp8<7, false>;
        else if constexpr (S == CV_32F && D == CV_8F_E4M3FNUZ) return &cvtF32ToFp8<8, true>;
        else if constexpr (S == CV_8F_E4M3FN && D == CV_32F) return &cvtFp8ToF32<fp8_t>;
        else if constexpr (S == CV_8F_E4M3FNUZ && D == CV_32F) return &cvtFp8ToF32<fp8a_t>;
        else return &cvtScalarKernel<Ts, Td>;
    } else if constexpr (S == CV_Bool) {
        // Bool -> numeric: map non-zero bytes to 1 (0x3c00 for IEEE FP16, 0x3f80 for BF16).
        if constexpr (D == CV_8U || D == CV_8S) return &cvtBoolToKernel<uchar, 1>;
        else if constexpr (D == CV_16U || D == CV_16S) return &cvtBoolToKernel<short, 1>;
        else if constexpr (D == CV_32U || D == CV_32S) return &cvtBoolToKernel<int, 1>;
        else if constexpr (D == CV_64U || D == CV_64S) return &cvtBoolToKernel<int64_t, 1>;
        else if constexpr (D == CV_32F) return &cvtBoolToKernel<float, 1>;
        else if constexpr (D == CV_64F) return &cvtBoolToKernel<double, 1>;
        else if constexpr (D == CV_16F) return &cvtBoolToKernel<uint16_t, 0x3c00>;
        else return &cvtBoolToKernel<uint16_t, 0x3f80>;
    } else if constexpr (D == CV_Bool) {
        // Numeric -> bool: integer depths test raw bits != 0 (is_float=0);
        // floating-point depths also mask out the sign bit so -0.0 maps to false (is_float=1).
        if constexpr (S == CV_8U || S == CV_8S) return &cvtToBoolKernel<uchar, 0>;
        else if constexpr (S == CV_16U || S == CV_16S) return &cvtToBoolKernel<short, 0>;
        else if constexpr (S == CV_32U || S == CV_32S) return &cvtToBoolKernel<int, 0>;
        else if constexpr (S == CV_64U || S == CV_64S) return &cvtToBoolKernel<int64_t, 0>;
        else if constexpr (S == CV_16F || S == CV_16BF) return &cvtToBoolKernel<ushort, 1>;
        else if constexpr (S == CV_32F) return &cvtToBoolKernel<int, 1>;
        else return &cvtToBoolKernel<int64_t, 1>;
    } else if constexpr ((S == CV_8U || S == CV_16U || S == CV_32U || S == CV_64U) &&
                          (D == CV_64S || (S == CV_32U && D == CV_32S))) {
        // Unsigned -> CV_64S and CV_32U -> CV_32S lack universal saturating pack intrinsics.
        return &cvtScalarKernel<Ts, Td>;
    } else if constexpr (D == CV_16F || D == CV_16BF) {
        // 16-bit float destinations convert through single-vector f32 SIMD.
        return &cvtVec1Kernel<Ts, Td, v_float32>;
    } else if constexpr (S == CV_16F || S == CV_16BF) {
        // 16-bit float -> 8-bit integer uses the pair-unrolled f32 path; wider dsts use single-vector.
        if constexpr (D == CV_8U || D == CV_8S) return &cvtVecKernel<Ts, Td, v_float32>;
        else return &cvtVec1Kernel<Ts, Td, v_float32>;
    } else if constexpr ((S == CV_32U && D == CV_64F) ||
                          ((S == CV_32F || S == CV_64F) && (D == CV_64U || D == CV_64S)) ||
                          (S == CV_64F && D == CV_32U) ||
                          ((S == CV_64S || S == CV_64U) && (D == CV_32F || D == CV_64F))) {
        // Pairs involving 32U/64U/64S and 32F/64F need double precision (24-bit float would lose bits).
        return &cvt64fKernel<Ts, Td>;
    } else if constexpr (S == CV_32F || D == CV_32F) {
        return &cvtVecKernel<Ts, Td, v_float32>;
    } else if constexpr (S == CV_64S && D == CV_64U) {
        return &cvtVecKernel<Ts, Td, v_uint64>;
    } else if constexpr (((S == CV_8S || S == CV_16S || S == CV_32S || S == CV_64S || S == CV_64U) &&
                           (D == CV_32U || D == CV_64U)) ||
                          (S == CV_32U && (D == CV_8U || D == CV_16U))) {
        // Remaining integer conversions select the narrowest SIMD work vector that preserves
        // signedness and range without premature clamping.
        return &cvtVecKernel<Ts, Td, v_uint32>;
    } else if constexpr ((S == CV_8S && D == CV_16U) ||
                          (S == CV_16U && (D == CV_8U || D == CV_8S))) {
        return &cvtVecKernel<Ts, Td, v_uint16>;
    } else if constexpr ((S == CV_8U || S == CV_8S || S == CV_16S) &&
                          (D == CV_8U || D == CV_8S || D == CV_16S)) {
        return &cvtVecKernel<Ts, Td, v_int16>;
    } else {
        return &cvtVecKernel<Ts, Td, v_int32>;
    }
}

// Build the full CV_DEPTH_CURR_MAX x CV_DEPTH_CURR_MAX dispatch table at compile time
// (depth constants 0..CV_DEPTH_CURR_MAX-1 are contiguous) for O(1) lookup below.
template <int D, int S>
struct CvtKernelOf { static constexpr BinaryFunc value = getCvtKernel<S, D>(); };

BinaryFunc getConvertFunc(int sdepth_, int ddepth_)
{
    BinaryFunc func = cv::detail::lookupTable2D<BinaryFunc, CV_DEPTH_CURR_MAX, CV_DEPTH_CURR_MAX, CvtKernelOf>(
        CV_MAT_DEPTH(ddepth_), CV_MAT_DEPTH(sdepth_));
    CV_Assert(func != 0);
    return func;
}

template <typename Spec>
BinaryFunc getConvertFunc(int sdepth_, int ddepth_)
{
    BinaryFunc func = cv::detail::lookupTable2D<BinaryFunc, CV_DEPTH_CURR_MAX, CV_DEPTH_CURR_MAX, CvtKernelOf, Spec::kD, Spec::kS>(
        CV_MAT_DEPTH(ddepth_), CV_MAT_DEPTH(sdepth_));
    CV_Assert(func != 0);
    return func;
}

#define CV_INST_CVT_SIMD_(D, S) \
  template BinaryFunc getConvertFunc<cv::detail::StaticSpec<S, D>>(int, int);
CV_FOR_EACH_STATIC_DEPTH_PAIR_(CV_INST_CVT_SIMD_)
#undef CV_INST_CVT_SIMD_

CV_CPU_OPTIMIZATION_NAMESPACE_END
#endif
} // namespace
