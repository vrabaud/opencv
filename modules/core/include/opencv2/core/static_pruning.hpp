// Redirect direct includes through core.hpp so these overloads are always
// parsed after OpenCV's canonical cv:: declarations.
#ifndef OPENCV_CORE_HPP
#include "opencv2/core.hpp"
#else
#ifndef OPENCV_CORE_STATIC_PRUNING_HPP
#define OPENCV_CORE_STATIC_PRUNING_HPP

// Static-pruning dispatch layer for core operations (element-wise arithmetic,
// bitwise ops, convertScaleAbs, norm, and reduce). Out-of-line cv::detail::
// templates are explicitly instantiated in core/src/*.cpp and paired with
// SFINAE overloads in namespace cv that leave upstream CV_EXPORTS ABI intact.

namespace cv::detail {

// Mirror private function-pointer aliases in core/src/ (redeclared identically
// inside namespace cv::detail in the .cpp files) to avoid including precomp.hpp.
using CvtScaleAbsGetter = ConvertBinaryFunc (*)(int);
using NormFunc = int (*)(const uchar*, const uchar*, uchar*, int, int);
using NormDiffFunc = int (*)(const uchar*, const uchar*, const uchar*, uchar*,
                             int, int);
using NormFuncGetter = NormFunc (*)(int, int);
using NormDiffFuncGetter = NormDiffFunc (*)(int, int);
using NormHamming1Fn = double (*)(const Mat&, const Mat&, int);
using NormHamming2Fn = double (*)(const Mat&, const Mat&, const Mat&, int);

CV_EXPORTS void add_unmasked(InputArray src1, InputArray src2, OutputArray dst,
                             int dtype);
CV_EXPORTS void subtract_unmasked(InputArray src1, InputArray src2,
                                  OutputArray dst, int dtype);
CV_EXPORTS void bitwise_and_unmasked(InputArray src1, InputArray src2,
                                     OutputArray dst);
CV_EXPORTS void bitwise_or_unmasked(InputArray src1, InputArray src2,
                                    OutputArray dst);
CV_EXPORTS void bitwise_xor_unmasked(InputArray src1, InputArray src2,
                                     OutputArray dst);
CV_EXPORTS void bitwise_not_unmasked(InputArray src, OutputArray dst);

template <int Depth>
CV_EXPORTS void add_unmasked(InputArray src1, InputArray src2, OutputArray dst,
                             int dtype);
template <int Depth>
CV_EXPORTS void subtract_unmasked(InputArray src1, InputArray src2,
                                  OutputArray dst, int dtype);
template <int Depth>
CV_EXPORTS void multiply(InputArray src1, InputArray src2, OutputArray dst,
                         double scale, int dtype);
template <int Depth>
CV_EXPORTS void divide(InputArray src1, InputArray src2, OutputArray dst,
                       double scale, int dtype);
template <int Depth>
CV_EXPORTS void addWeighted(InputArray src1, double alpha, InputArray src2,
                            double beta, double gamma, OutputArray dst,
                            int dtype);
template <int Depth>
CV_EXPORTS void absdiff(InputArray src1, InputArray src2, OutputArray dst);
template <int Depth>
CV_EXPORTS void compare(InputArray src1, InputArray src2, OutputArray dst,
                        int cmpop);
template <int Depth>
CV_EXPORTS void min(InputArray src1, InputArray src2, OutputArray dst);
template <int Depth>
CV_EXPORTS void max(InputArray src1, InputArray src2, OutputArray dst);

template <int ElemSize>
CV_EXPORTS void bitwise_and(InputArray a, InputArray b, OutputArray c);
template <int ElemSize>
CV_EXPORTS void bitwise_or(InputArray a, InputArray b, OutputArray c);
template <int ElemSize>
CV_EXPORTS void bitwise_xor(InputArray a, InputArray b, OutputArray c);
template <int ElemSize>
CV_EXPORTS void bitwise_not(InputArray a, OutputArray c);

template <int Depth>
CV_EXPORTS ConvertBinaryFunc getCvtScaleAbsFunc(int depth);
CV_EXPORTS void convertScaleAbsImpl(InputArray src, OutputArray dst,
                                    double alpha, double beta,
                                    CvtScaleAbsGetter getFunc);

template <int NormIdx, int Depth, bool Unmasked>
CV_EXPORTS NormFunc getNormFunc(int normIdx, int depth);
template <int NormIdx, int Depth, bool Unmasked>
CV_EXPORTS NormDiffFunc getNormDiffFunc(int normIdx, int depth);
CV_EXPORTS double normHamming1Unmasked(const Mat& src, const Mat& mask,
                                       int normType);
CV_EXPORTS double normHamming2Unmasked(const Mat& src1, const Mat& src2,
                                       const Mat& mask, int normType);
CV_EXPORTS double normImpl(InputArray src1, int normType, InputArray mask,
                           NormFuncGetter getFunc, NormHamming1Fn hammingFn);
CV_EXPORTS double normDiffImpl(InputArray src1, InputArray src2, int normType,
                               InputArray mask, NormDiffFuncGetter getDiffFunc,
                               NormFuncGetter getSingleFunc,
                               NormHamming2Fn hamming2Fn,
                               NormHamming1Fn hamming1Fn);

template <int Op>
CV_EXPORTS void reduce(InputArray src, OutputArray dst, int dim, int rtype,
                       int dtype);
template <int Op>
CV_EXPORTS void reduce(InputArray src, OutputArray dst,
                       const ReduceParams& params);

using Norm1TypeSeq =
    std::integer_sequence<int, NORM_INF, NORM_L1, NORM_L2, NORM_L2SQR>;
using ReduceOpSeq = std::integer_sequence<int, REDUCE_SUM, REDUCE_AVG,
                                          REDUCE_MAX, REDUCE_MIN, REDUCE_SUM2>;

template <typename Src1, typename Src2>
inline constexpr uint32_t kBinaryDepthMask_ =
    StaticMatTraits<Src1>::kDepthMask & StaticMatTraits<Src2>::kDepthMask;

template <typename Src1, typename Src2>
inline constexpr bool kIsPrunableBinary_ =
    (kIsPrunableSrc<Src1> || kIsPrunableSrc<Src2>) &&
    std::is_convertible_v<const Src1&, InputArray> &&
    std::is_convertible_v<const Src2&, InputArray>;

template <typename Src1, typename Src2>
inline constexpr bool kIsTypedBinary_ =
    (kIsTypedSrc<Src1> || kIsTypedSrc<Src2>) &&
    std::is_convertible_v<const Src1&, InputArray> &&
    std::is_convertible_v<const Src2&, InputArray>;

CV_ALWAYS_INLINE bool isConstantNoneMask_(InputArray mask) {
  const int mf = mask.getFlags();
  return CV_IS_COMPILE_TIME_CONSTANT(mf) &&
         (mf & _InputArray::KIND_MASK) == _InputArray::NONE;
}

// Reads Mat::depth() directly when KIND_MASK == MAT to avoid referencing
// _InputArray::depth(); returns -1 if two Mat inputs have different depths.
CV_ALWAYS_INLINE int fastBinaryInputDepth_(InputArray src1, InputArray src2) {
  const int f1 = src1.getFlags();
  const int f2 = src2.getFlags();
  if ((f1 & _InputArray::KIND_MASK) == _InputArray::MAT) {
    const int d1 = static_cast<const Mat*>(src1.getObj())->depth();
    if ((f2 & _InputArray::KIND_MASK) == _InputArray::MAT) {
      const int d2 = static_cast<const Mat*>(src2.getObj())->depth();
      if (d1 != d2) return -1;
    }
    return d1;
  }
  if ((f2 & _InputArray::KIND_MASK) == _InputArray::MAT) {
    return static_cast<const Mat*>(src2.getObj())->depth();
  }
  return src1.depth();
}

// Controls when a matrix-plus-scalar call may target arithm.cpp's single-depth
// resolveStatic_ entry point (which serves only the same-depth kernel and does
// not provide OP_CAST lowering):
//   kNever:     always fall back (addWeighted).
//   kFloatOnly: specialize float depths; keep integer scalar handling dynamic.
//   kAlways:    specialize all supported depths (min, max, compare).
enum class BinaryScalarPolicy {
  kNever,
  kFloatOnly,
  kAlways,
};

// For Scalar_<_Tp> (at most 4 lanes), only specialize Mat_ inputs with <= 4
// channels; plain arithmetic scalars apply to any channel count.
template <typename Src1, typename Src2>
constexpr int staticBinaryScalarDepth_() {
  constexpr bool kMat1Scalar2 =
      StaticMatTraits<Src1>::kIsStaticMat && kIsScalarOperand<Src2> &&
      (std::is_arithmetic_v<std::decay_t<Src2>> ||
       StaticMatTraits<Src1>::kChannels <= 4);
  constexpr bool kScalar1Mat2 =
      kIsScalarOperand<Src1> && StaticMatTraits<Src2>::kIsStaticMat &&
      (std::is_arithmetic_v<std::decay_t<Src1>> ||
       StaticMatTraits<Src2>::kChannels <= 4);
  if constexpr (kMat1Scalar2) return StaticMatTraits<Src1>::kDepth;
  if constexpr (kScalar1Mat2) return StaticMatTraits<Src2>::kDepth;
  return -1;
}

template <typename Src1, typename Src2, bool IsCompare,
          BinaryScalarPolicy ScalarPolicy, typename CallT,
          typename CallFallback>
CV_ALWAYS_INLINE void dispatchBinaryArithmImpl_(
    InputArray s1, InputArray s2, const Src1& src1, const Src2& src2,
    OutputArray dst, int dtype, CallT&& callT, CallFallback&& callFallback) {
  constexpr bool kHasScalar =
      kIsScalarOperand<Src1> || kIsScalarOperand<Src2>;
  if constexpr (StaticMatTraits<Src1>::kIsInputArrayList ||
                StaticMatTraits<Src2>::kIsInputArrayList) {
    validateInputArray_(src1);
    validateInputArray_(src2);
    constexpr uint32_t kDM = kBinaryDepthMask_<Src1, Src2>;
    static_assert(kDM != 0u && (kDM & ~kSupportedArithmDepthMask) == 0u,
                  "Unsupported depth in cv::InputArray_<...> binary operation");
    if constexpr (kHasScalar && ScalarPolicy == BinaryScalarPolicy::kNever) {
      callFallback(s1, s2);
      return;
    } else {
      const int rd = fastBinaryInputDepth_(s1, s2);
      if (rd < 0 || (!IsCompare && dtype >= 0 && CV_MAT_DEPTH(dtype) != rd)) {
        CV_Error(
            Error::StsUnsupportedFormat,
            "Binary arithmetic depth/dtype mismatch for cv::InputArray_<...>");
      }
      if constexpr (kHasScalar &&
                    ScalarPolicy == BinaryScalarPolicy::kFloatOnly) {
        constexpr uint32_t kFloatDM = kDM & kFloatDepthMask;
        if constexpr (kFloatDM != 0u) {
          if (dispatchBitMask32<kFloatDM>(rd, StaticDepthSeq{},
                                          [&](auto d) CV_LAMBDA_ALWAYS_INLINE {
                                            callT(d, s1, s2);
                                          })) {
            return;
          }
        }
        if constexpr ((kDM & ~kFloatDepthMask) != 0u) {
          if (((kDM >> rd) & 1u) != 0u) {
            callFallback(s1, s2);
            return;
          }
        }
        rejectInputArrayType();
      } else {
        if (!dispatchBitMask32<kDM>(rd, StaticDepthSeq{},
                                    [&](auto d) CV_LAMBDA_ALWAYS_INLINE {
                                      callT(d, s1, s2);
                                    })) {
          rejectInputArrayType();
        }
        return;
      }
    }
  }
  if constexpr (StaticMatTraits<Src1>::kIsStaticMat &&
                StaticMatTraits<Src2>::kIsStaticMat) {
    constexpr uint32_t kDM = kBinaryDepthMask_<Src1, Src2>;
    if constexpr (kDM != 0u && (kDM & kSupportedArithmDepthMask) != 0u) {
      constexpr int kD = singleBitIndex32(kDM);
      const bool dst_ok = IsCompare
                              ? outputMatchesDepth_(dst, CV_8U)
                              : (dtype < 0 ? outputMatchesDepth_(dst, kD)
                                           : (CV_MAT_DEPTH(dtype) == kD));
      if (dst_ok) {
        callT(std::integral_constant<int, kD>{}, s1, s2);
        return;
      }
    }
  }
  if constexpr (ScalarPolicy != BinaryScalarPolicy::kNever) {
    constexpr int kD = staticBinaryScalarDepth_<Src1, Src2>();
    if constexpr (kD >= 0 && kD < 32 &&
                  ((uint32_t{1} << kD) & kSupportedArithmDepthMask) != 0u &&
                  (ScalarPolicy == BinaryScalarPolicy::kAlways ||
                   ((uint32_t{1} << kD) & kFloatDepthMask) != 0u)) {
      const bool dst_ok = IsCompare
                              ? outputMatchesDepth_(dst, CV_8U)
                              : (dtype < 0 ? outputMatchesDepth_(dst, kD)
                                           : (CV_MAT_DEPTH(dtype) == kD));
      if (dst_ok) {
        callT(std::integral_constant<int, kD>{}, s1, s2);
        return;
      }
    }
  }
  callFallback(s1, s2);
}

// Thin wrapper ensuring forwardInputArray_() materializes any scalar
// conversion temporaries once for the full lifetime of the callee.
template <typename Src1, typename Src2, bool IsCompare,
          BinaryScalarPolicy ScalarPolicy, typename CallT,
          typename CallFallback>
CV_ALWAYS_INLINE void dispatchBinaryArithm_(const Src1& src1, const Src2& src2,
                                            OutputArray dst, int dtype,
                                            CallT&& callT,
                                            CallFallback&& callFallback) {
  dispatchBinaryArithmImpl_<Src1, Src2, IsCompare, ScalarPolicy>(
      forwardInputArray_(src1), forwardInputArray_(src2), src1, src2, dst,
      dtype, std::forward<CallT>(callT),
      std::forward<CallFallback>(callFallback));
}

// Bitwise kernels depend only on per-channel byte width (1, 2, 4, or 8), not
// depth signedness or float encoding, so dispatch indexes by elemSize1.
template <typename Src1, typename Src2, typename CallE, typename CallUnmasked,
          typename CallMasked>
CV_ALWAYS_INLINE void dispatchBitwiseBinaryImpl_(
    InputArray s1, InputArray s2, const Src1& src1, const Src2& src2,
    OutputArray dst, InputArray mask, CallE&& callE,
    CallUnmasked&& callUnmasked, CallMasked&& callMasked) {
  if (isConstantNoneMask_(mask)) {
    if constexpr (StaticMatTraits<Src1>::kIsInputArrayList ||
                  StaticMatTraits<Src2>::kIsInputArrayList) {
      validateInputArray_(src1);
      validateInputArray_(src2);
      constexpr uint32_t kEM =
          elemSizeMaskFromDepthMask(kBinaryDepthMask_<Src1, Src2>);
      dispatchStaticMask32_<kEM>(
          [&]() CV_LAMBDA_ALWAYS_INLINE -> int {
            const int rd = fastBinaryInputDepth_(s1, s2);
            return rd >= 0 ? CV_ELEM_SIZE1(rd) : -1;
          },
          StaticElemSizeSeq{},
          [&](auto e) CV_LAMBDA_ALWAYS_INLINE { callE(e, s1, s2); });
      return;
    }
    if constexpr (StaticMatTraits<Src1>::kIsStaticMat &&
                  StaticMatTraits<Src2>::kIsStaticMat) {
      constexpr uint32_t kDM = kBinaryDepthMask_<Src1, Src2>;
      if constexpr (kDM != 0u && (kDM & kSupportedArithmDepthMask) != 0u) {
        constexpr int kD = singleBitIndex32(kDM);
        if (outputMatchesDepth_(dst, kD)) {
          callE(std::integral_constant<int, CV_ELEM_SIZE1(kD)>{}, s1, s2);
          return;
        }
      }
    }
    constexpr int kD = staticBinaryScalarDepth_<Src1, Src2>();
    if constexpr (kD >= 0 && kD < 32 &&
                  ((uint32_t{1} << kD) & kSupportedArithmDepthMask) != 0u) {
      if (outputMatchesDepth_(dst, kD)) {
        callE(std::integral_constant<int, CV_ELEM_SIZE1(kD)>{}, s1, s2);
        return;
      }
    }
    callUnmasked(s1, s2);
    return;
  }
  callMasked(s1, s2);
}

// Thin wrapper ensuring forwardInputArray_() materializes any scalar
// conversion temporaries once for the full lifetime of the callee.
template <typename Src1, typename Src2, typename CallE, typename CallUnmasked,
          typename CallMasked>
CV_ALWAYS_INLINE void dispatchBitwiseBinary_(const Src1& src1, const Src2& src2,
                                             OutputArray dst, InputArray mask,
                                             CallE&& callE,
                                             CallUnmasked&& callUnmasked,
                                             CallMasked&& callMasked) {
  dispatchBitwiseBinaryImpl_(
      forwardInputArray_(src1), forwardInputArray_(src2), src1, src2, dst, mask,
      std::forward<CallE>(callE), std::forward<CallUnmasked>(callUnmasked),
      std::forward<CallMasked>(callMasked));
}

// Hamming norms apply only to CV_8U; passing nullptr whenever NormIdx fixes a
// non-Hamming norm (>= 0) or Depth != CV_8U lets the linker drop
// hal::normHamming and its masked bitwise helpers.
template <int NormIdx, int Depth, bool Unmasked>
CV_ALWAYS_INLINE double callNorm1_(InputArray s, int normType,
                                   InputArray mask) {
  constexpr NormHamming1Fn kHam =
      (NormIdx >= 0 || (Depth >= 0 && Depth != CV_8U))
          ? nullptr
          : (Unmasked ? &normHamming1Unmasked : nullptr);
  if constexpr (NormIdx < 0 && !Unmasked && (Depth < 0 || Depth == CV_8U)) {
    // Nothing can be pruned; reuse cv::norm instead of referencing normImpl.
    return cv::norm(s, normType, mask);
  } else {
    return normImpl(s, normType, mask, &getNormFunc<NormIdx, Depth, Unmasked>,
                    kHam);
  }
}

template <int NormIdx, int Depth, bool Unmasked>
CV_ALWAYS_INLINE double callNorm2_(InputArray s1, InputArray s2, int normType,
                                   InputArray mask) {
  if constexpr (NormIdx >= 0) {
    if (normType & NORM_RELATIVE) {
      const int base = normType & ~NORM_RELATIVE;
      return normDiffImpl(s1, s2, base, mask,
                          &getNormDiffFunc<NormIdx, Depth, Unmasked>, nullptr,
                          nullptr, nullptr) /
             (normImpl(s2, base, mask, &getNormFunc<NormIdx, Depth, Unmasked>,
                       nullptr) +
              DBL_EPSILON);
    }
    return normDiffImpl(s1, s2, normType, mask,
                        &getNormDiffFunc<NormIdx, Depth, Unmasked>, nullptr,
                        nullptr, nullptr);
  } else if constexpr (Unmasked) {
    constexpr bool kAllowHam = (Depth < 0 || Depth == CV_8U);
    return normDiffImpl(s1, s2, normType, mask,
                        &getNormDiffFunc<-1, Depth, true>,
                        &getNormFunc<-1, Depth, true>,
                        kAllowHam ? &normHamming2Unmasked : nullptr,
                        kAllowHam ? &normHamming1Unmasked : nullptr);
  } else if constexpr (Depth >= 0 && Depth != CV_8U) {
    return normDiffImpl(s1, s2, normType, mask,
                        &getNormDiffFunc<-1, Depth, false>,
                        &getNormFunc<-1, Depth, false>, nullptr, nullptr);
  } else {
    return cv::norm(s1, s2, normType, mask);
  }
}

template <typename CallFn>
CV_ALWAYS_INLINE double dispatchNorm_(int nt, bool const_nt, bool unm,
                                      CallFn&& call) {
  auto run_unm = [&](auto unm_tag) CV_LAMBDA_ALWAYS_INLINE -> double {
    if (const_nt) {
      double out = 0.0;
      if (dispatchSeq(nt, Norm1TypeSeq{}, [&](auto n) CV_LAMBDA_ALWAYS_INLINE {
            // Maps NORM_INF (1)->0, NORM_L1 (2)->1, NORM_L2 (4)/NORM_L2SQR (5)->2.
            out = call(std::integral_constant<int, (decltype(n)::value >> 1)>{},
                       unm_tag);
          })) {
        return out;
      }
    }
    return call(std::integral_constant<int, -1>{}, unm_tag);
  };
  return unm ? run_unm(std::true_type{}) : run_unm(std::false_type{});
}

template <int Depth>
CV_ALWAYS_INLINE double dispatchNorm1Depth_(InputArray s, int normType,
                                            InputArray mask) {
  return dispatchNorm_(
      normType & NORM_TYPE_MASK, CV_IS_COMPILE_TIME_CONSTANT(normType),
      isConstantNoneMask_(mask),
      [&](auto idx, auto unm) CV_LAMBDA_ALWAYS_INLINE -> double {
        return callNorm1_<decltype(idx)::value, Depth, decltype(unm)::value>(
            s, normType, mask);
      });
}

template <int Depth>
CV_ALWAYS_INLINE double dispatchNorm2Depth_(InputArray s1, InputArray s2,
                                            int normType, InputArray mask) {
  return dispatchNorm_(
      normType & ~NORM_RELATIVE, CV_IS_COMPILE_TIME_CONSTANT(normType),
      isConstantNoneMask_(mask),
      [&](auto idx, auto unm) CV_LAMBDA_ALWAYS_INLINE -> double {
        return callNorm2_<decltype(idx)::value, Depth, decltype(unm)::value>(
            s1, s2, normType, mask);
      });
}

}  // namespace cv::detail

namespace cv {

// --- Unified C++17 / C++20 SFINAE overloads preserving upstream ABI ---

#define CV_DEFINE_STATIC_MASKED_ARITHM_(NAME)                                 \
  template <typename Src1, typename Src2,                                     \
            typename = std::enable_if_t<detail::kIsPrunableBinary_<Src1,      \
                                                                   Src2>>>    \
  CV_ALWAYS_INLINE void NAME(const Src1& src1, const Src2& src2,              \
                             OutputArray dst, InputArray mask = _InputArray(),\
                             int dtype = -1) {                                \
    if (detail::isConstantNoneMask_(mask)) {                                  \
      detail::dispatchBinaryArithm_<Src1, Src2, false,                        \
                                    detail::BinaryScalarPolicy::kFloatOnly>(  \
          src1, src2, dst, dtype,                                             \
          [&](auto d, InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {       \
            detail::NAME##_unmasked<decltype(d)::value>(s1, s2, dst, dtype);  \
          },                                                                  \
          [&](InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {               \
            detail::NAME##_unmasked(s1, s2, dst, dtype);                      \
          });                                                                 \
      return;                                                                 \
    }                                                                         \
    ([&](InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {                    \
      cv::NAME(s1, s2, dst, mask, dtype);                                     \
    })(detail::forwardInputArray_(src1), detail::forwardInputArray_(src2));   \
  }

CV_DEFINE_STATIC_MASKED_ARITHM_(add)
CV_DEFINE_STATIC_MASKED_ARITHM_(subtract)
#undef CV_DEFINE_STATIC_MASKED_ARITHM_

template <typename Src1, typename Src2,
          typename = std::enable_if_t<detail::kIsTypedBinary_<Src1, Src2>>>
CV_ALWAYS_INLINE void multiply(const Src1& src1, const Src2& src2,
                               OutputArray dst, double scale = 1,
                               int dtype = -1) {
  detail::dispatchBinaryArithm_<Src1, Src2, false,
                                detail::BinaryScalarPolicy::kFloatOnly>(
      src1, src2, dst, dtype,
      [&](auto d, InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {
        detail::multiply<decltype(d)::value>(s1, s2, dst, scale, dtype);
      },
      [&](InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {
        cv::multiply(s1, s2, dst, scale, dtype);
      });
}

// Exclude arithmetic Src1 so cv::divide(double scale, src2, dst, dtype) wins.
template <typename Src1, typename Src2,
          typename = std::enable_if_t<detail::kIsTypedBinary_<Src1, Src2> &&
                                      !std::is_arithmetic_v<Src1>>>
CV_ALWAYS_INLINE void divide(const Src1& src1, const Src2& src2,
                             OutputArray dst, double scale = 1,
                             int dtype = -1) {
  detail::dispatchBinaryArithm_<Src1, Src2, false,
                                detail::BinaryScalarPolicy::kFloatOnly>(
      src1, src2, dst, dtype,
      [&](auto d, InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {
        detail::divide<decltype(d)::value>(s1, s2, dst, scale, dtype);
      },
      [&](InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {
        cv::divide(s1, s2, dst, scale, dtype);
      });
}

template <typename Src1, typename Src2,
          typename = std::enable_if_t<detail::kIsTypedBinary_<Src1, Src2>>>
CV_ALWAYS_INLINE void addWeighted(const Src1& src1, double alpha,
                                  const Src2& src2, double beta, double gamma,
                                  OutputArray dst, int dtype = -1) {
  detail::dispatchBinaryArithm_<Src1, Src2, false,
                                detail::BinaryScalarPolicy::kNever>(
      src1, src2, dst, dtype,
      [&](auto d, InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {
        detail::addWeighted<decltype(d)::value>(s1, alpha, s2, beta, gamma, dst,
                                                dtype);
      },
      [&](InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {
        cv::addWeighted(s1, alpha, s2, beta, gamma, dst, dtype);
      });
}

#define CV_DEFINE_STATIC_BINARY3_OP_(NAME, SCALAR_POLICY)                     \
  template <typename Src1, typename Src2,                                     \
            typename = std::enable_if_t<detail::kIsTypedBinary_<Src1,         \
                                                                Src2>>>       \
  CV_ALWAYS_INLINE void NAME(const Src1& src1, const Src2& src2,              \
                             OutputArray dst) {                               \
    detail::dispatchBinaryArithm_<Src1, Src2, false,                          \
                                  detail::BinaryScalarPolicy::SCALAR_POLICY>( \
        src1, src2, dst, -1,                                                  \
        [&](auto d, InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {         \
          detail::NAME<decltype(d)::value>(s1, s2, dst);                      \
        },                                                                    \
        [&](InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {                 \
          cv::NAME(s1, s2, dst);                                              \
        });                                                                   \
  }

CV_DEFINE_STATIC_BINARY3_OP_(absdiff, kFloatOnly)
CV_DEFINE_STATIC_BINARY3_OP_(min, kAlways)
CV_DEFINE_STATIC_BINARY3_OP_(max, kAlways)
#undef CV_DEFINE_STATIC_BINARY3_OP_

template <typename Src1, typename Src2,
          typename = std::enable_if_t<detail::kIsTypedBinary_<Src1, Src2>>>
CV_ALWAYS_INLINE void compare(const Src1& src1, const Src2& src2,
                              OutputArray dst, int cmpop) {
  detail::dispatchBinaryArithm_<Src1, Src2, true,
                                detail::BinaryScalarPolicy::kAlways>(
      src1, src2, dst, CV_8U,
      [&](auto d, InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {
        detail::compare<decltype(d)::value>(s1, s2, dst, cmpop);
      },
      [&](InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {
        cv::compare(s1, s2, dst, cmpop);
      });
}

#define CV_DEFINE_STATIC_BITWISE_OP_(NAME)                                    \
  template <typename Src1, typename Src2,                                     \
            typename = std::enable_if_t<detail::kIsPrunableBinary_<Src1,      \
                                                                   Src2>>>    \
  CV_ALWAYS_INLINE void NAME(const Src1& src1, const Src2& src2,              \
                             OutputArray dst,                                 \
                             InputArray mask = _InputArray()) {               \
    detail::dispatchBitwiseBinary_(                                           \
        src1, src2, dst, mask,                                                \
        [&](auto e, InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {         \
          detail::NAME<decltype(e)::value>(s1, s2, dst);                      \
        },                                                                    \
        [&](InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {                 \
          detail::NAME##_unmasked(s1, s2, dst);                               \
        },                                                                    \
        [&](InputArray s1, InputArray s2) CV_LAMBDA_ALWAYS_INLINE {                 \
          cv::NAME(s1, s2, dst, mask);                                        \
        });                                                                   \
  }

CV_DEFINE_STATIC_BITWISE_OP_(bitwise_and)
CV_DEFINE_STATIC_BITWISE_OP_(bitwise_or)
CV_DEFINE_STATIC_BITWISE_OP_(bitwise_xor)
#undef CV_DEFINE_STATIC_BITWISE_OP_

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE void bitwise_not(const Src& src, OutputArray dst,
                                  InputArray mask = _InputArray()) {
  const _InputArray s(detail::unwrapMat_(src));
  if (detail::isConstantNoneMask_(mask)) {
    if constexpr (detail::StaticMatTraits<Src>::kIsInputArrayList) {
      detail::validateInputArray_(src);
      constexpr uint32_t kEM = detail::elemSizeMaskFromDepthMask(
          detail::StaticMatTraits<Src>::kDepthMask);
      detail::dispatchStaticMask32_<kEM>(
          static_cast<int>(src.mat().elemSize1()), detail::StaticElemSizeSeq{},
          [&](auto e) CV_LAMBDA_ALWAYS_INLINE {
            detail::bitwise_not<decltype(e)::value>(s, dst);
          });
      return;
    }
    constexpr int kD = detail::staticDepthOf_<Src>();
    if constexpr (kD >= 0) {
      if (detail::outputMatchesDepth_(dst, kD)) {
        detail::bitwise_not<CV_ELEM_SIZE1(kD)>(s, dst);
        return;
      }
    }
    detail::bitwise_not_unmasked(s, dst);
    return;
  }
  cv::bitwise_not(s, dst, mask);
}

template <typename Src, typename = std::enable_if_t<detail::kIsTypedSrc<Src>>>
CV_ALWAYS_INLINE void convertScaleAbs(const Src& src, OutputArray dst,
                                      double alpha = 1, double beta = 0) {
  const _InputArray s(detail::unwrapMat_(src));
  constexpr uint32_t kDM = detail::StaticMatTraits<Src>::kDepthMask;
  if constexpr (detail::StaticMatTraits<Src>::kIsInputArrayList) {
    detail::validateInputArray_(src);
    static_assert(kDM != 0u && (kDM & ~detail::kSupportedArithmDepthMask) == 0u,
                  "Unsupported depth in cv::InputArray_<...> convertScaleAbs");
    detail::dispatchStaticMask32_<kDM>(
        src.mat().depth(), detail::StaticDepthSeq{},
        [&](auto d) CV_LAMBDA_ALWAYS_INLINE {
          detail::convertScaleAbsImpl(
              s, dst, alpha, beta,
              &detail::getCvtScaleAbsFunc<decltype(d)::value>);
        });
    return;
  }
  constexpr int kD = detail::staticDepthOf_<Src>();
  if constexpr (kD >= 0) {
    detail::convertScaleAbsImpl(s, dst, alpha, beta,
                                &detail::getCvtScaleAbsFunc<kD>);
    return;
  }
  cv::convertScaleAbs(s, dst, alpha, beta);
}

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE double norm(const Src& src1, int normType = NORM_L2,
                             InputArray mask = _InputArray()) {
  const _InputArray s(detail::unwrapMat_(src1));
  if constexpr (detail::StaticMatTraits<Src>::kIsInputArrayList) {
    detail::validateInputArray_(src1);
    constexpr uint32_t kDM = detail::StaticMatTraits<Src>::kDepthMask;
    static_assert(kDM != 0u && (kDM & ~detail::kSupportedArithmDepthMask) == 0u,
                  "Unsupported depth in cv::InputArray_<...> norm");
    double out = 0.0;
    detail::dispatchStaticMask32_<kDM>(
        src1.mat().depth(), detail::StaticDepthSeq{},
        [&](auto d) CV_LAMBDA_ALWAYS_INLINE {
          out = detail::dispatchNorm1Depth_<decltype(d)::value>(s, normType,
                                                                mask);
        });
    return out;
  }
  return detail::dispatchNorm1Depth_<detail::staticDepthOf_<Src>()>(s, normType,
                                                                    mask);
}

namespace detail {

template <typename Src1, typename Src2>
CV_ALWAYS_INLINE double dispatchNorm2Impl_(InputArray s1, InputArray s2,
                                           const Src1& src1, const Src2& src2,
                                           int normType, InputArray mask) {
  if constexpr (StaticMatTraits<Src1>::kIsInputArrayList ||
                StaticMatTraits<Src2>::kIsInputArrayList) {
    validateInputArray_(src1);
    validateInputArray_(src2);
    constexpr uint32_t kDM = kBinaryDepthMask_<Src1, Src2>;
    static_assert(kDM != 0u && (kDM & ~kSupportedArithmDepthMask) == 0u,
                  "Unsupported depth in cv::InputArray_<...> norm");
    double out = 0.0;
    dispatchStaticMask32_<kDM>(
        [&]() CV_LAMBDA_ALWAYS_INLINE -> int {
          return fastBinaryInputDepth_(s1, s2);
        },
        StaticDepthSeq{},
        [&](auto d) CV_LAMBDA_ALWAYS_INLINE {
          out = dispatchNorm2Depth_<decltype(d)::value>(s1, s2, normType, mask);
        });
    return out;
  }
  return dispatchNorm2Depth_<staticDepthOf_<Src1>()>(s1, s2, normType, mask);
}

}  // namespace detail

// Exclude arithmetic/enum Src2 so this overload cannot shadow 1-input
// cv::norm(src1, normType, mask).
template <typename Src1, typename Src2,
          typename = std::enable_if_t<detail::kIsPrunableBinary_<Src1, Src2> &&
                                      !std::is_arithmetic_v<Src2> &&
                                      !std::is_enum_v<Src2>>>
CV_ALWAYS_INLINE double norm(const Src1& src1, const Src2& src2,
                             int normType = NORM_L2,
                             InputArray mask = _InputArray()) {
  return detail::dispatchNorm2Impl_(detail::forwardInputArray_(src1),
                                    detail::forwardInputArray_(src2), src1,
                                    src2, normType, mask);
}

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE void reduce(const Src& src, OutputArray dst, int dim,
                             int rtype, int dtype = -1) {
  detail::validateInputArray_(src);
  const _InputArray s(detail::unwrapMat_(src));
  if (CV_IS_COMPILE_TIME_CONSTANT(rtype) &&
      detail::dispatchSeq(
          rtype, detail::ReduceOpSeq{}, [&](auto op) CV_LAMBDA_ALWAYS_INLINE {
            detail::reduce<decltype(op)::value>(s, dst, dim, rtype, dtype);
          })) {
    return;
  }
  cv::reduce(s, dst, dim, rtype, dtype);
}

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE void reduce(const Src& src, OutputArray dst,
                             const ReduceParams& params) {
  detail::validateInputArray_(src);
  const _InputArray s(detail::unwrapMat_(src));
  const int rt = params.rtype;
  if (CV_IS_COMPILE_TIME_CONSTANT(rt) &&
      detail::dispatchSeq(rt, detail::ReduceOpSeq{},
                          [&](auto op) CV_LAMBDA_ALWAYS_INLINE {
                            detail::reduce<decltype(op)::value>(s, dst, params);
                          })) {
    return;
  }
  cv::reduce(s, dst, params);
}

}  // namespace cv

#endif  // OPENCV_CORE_STATIC_PRUNING_HPP
#endif  // OPENCV_CORE_HPP
