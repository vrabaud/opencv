// Redirect direct includes through core/mat.hpp so these overloads are always
// parsed after Mat and Mat_ are declared.
#ifndef OPENCV_CORE_MAT_HPP
#include "opencv2/core/mat.hpp"
#else
#ifndef OPENCV_CORE_MAT_STATIC_PRUNING_HPP
#define OPENCV_CORE_MAT_STATIC_PRUNING_HPP

// Core traits, cv::InputArray_<Types...>, bitmask dispatch helpers, and
// Mat/Mat_ copyTo/convertTo/comparison overloads for link-time pruning.
// Call sites with statically known matrix types or constant arguments route to
// narrow, explicitly instantiated cv::detail:: symbols so --gc-sections and
// ThinLTO strip unreachable kernels while preserving upstream CV_EXPORTS ABI.

#include <cstdint>
#include <type_traits>
#include <utility>

// Evaluated inside CV_ALWAYS_INLINE helpers (with CV_LAMBDA_ALWAYS_INLINE on
// nested lambdas) so GCC/Clang fold dead branches even under -Oz before
// emitting kernel relocations. Other compilers fall back to dynamic dispatch.
#ifndef CV_IS_COMPILE_TIME_CONSTANT
#if defined(__GNUC__) || defined(__clang__)
#define CV_IS_COMPILE_TIME_CONSTANT(x) __builtin_constant_p(x)
#else
#define CV_IS_COMPILE_TIME_CONSTANT(x) 0
#endif
#endif

namespace cv::detail {

// Bundles multiple non-type template parameters into a single type argument
// because OpenCV's CV_CPU_DISPATCH macro splits unparenthesized commas in <...>.
template <int... Vs>
struct StaticSpec {};

template <int S, int D>
struct StaticSpec<S, D> {
  static constexpr int kS = S;
  static constexpr int kD = D;
};

template <int A, int B, int C>
struct StaticSpec<A, B, C> {
  static constexpr int k0 = A;
  static constexpr int k1 = B;
  static constexpr int k2 = C;
};

using StaticDepthSeq =
    std::integer_sequence<int, CV_8U, CV_8S, CV_16U, CV_16S, CV_32S, CV_32F,
                          CV_64F, CV_16F>;
using FilterDepthSeq =
    std::integer_sequence<int, CV_8U, CV_16U, CV_16S, CV_32F, CV_64F>;
using BoxFilterDepthSeq =
    std::integer_sequence<int, CV_8U, CV_16U, CV_16S, CV_32S, CV_32F, CV_64F>;
using StaticElemSizeSeq = std::integer_sequence<int, 1, 2, 4, 8>;
using StaticMatTypeSeq = std::integer_sequence<
    int, CV_8UC1, CV_8UC2, CV_8UC3, CV_8UC4, CV_8SC1, CV_8SC2, CV_8SC3, CV_8SC4,
    CV_16UC1, CV_16UC2, CV_16UC3, CV_16UC4, CV_16SC1, CV_16SC2, CV_16SC3,
    CV_16SC4, CV_32SC1, CV_32SC2, CV_32SC3, CV_32SC4, CV_32FC1, CV_32FC2,
    CV_32FC3, CV_32FC4, CV_64FC1, CV_64FC2, CV_64FC3, CV_64FC4, CV_16FC1,
    CV_16FC2, CV_16FC3, CV_16FC4>;

// Folds over Vs... so that a __builtin_constant_p `val` collapses to a single
// fn(integral_constant<int, V>{}) call and drops all other symbol references.
template <typename Fn, int... Vs>
CV_ALWAYS_INLINE bool dispatchSeq(int val, std::integer_sequence<int, Vs...>,
                                  Fn&& fn) {
  bool matched = false;
  (void)((val == Vs ? (fn(std::integral_constant<int, Vs>{}), matched = true)
                    : false) ||
         ...);
  return matched;
}

// Gates each candidate with `if constexpr` on kMask so only allowed values are
// instantiated and referenced in the caller's object file.
template <uint32_t kMask, typename Fn, int... Vs>
CV_ALWAYS_INLINE bool dispatchBitMask32(int val,
                                        std::integer_sequence<int, Vs...>,
                                        Fn&& fn) {
  bool matched = false;
  auto try_one = [&](auto tag) CV_LAMBDA_ALWAYS_INLINE -> bool {
    constexpr int kV = decltype(tag)::value;
    if constexpr (((kMask >> kV) & 1u) != 0u) {
      if (val == kV) {
        fn(tag);
        matched = true;
        return true;
      }
    }
    return false;
  };
  (void)(try_one(std::integral_constant<int, Vs>{}) || ...);
  return matched;
}

template <uint64_t kMask, typename Fn, int... Vs>
CV_ALWAYS_INLINE bool dispatchBitMask64(int val,
                                        std::integer_sequence<int, Vs...>,
                                        Fn&& fn) {
  bool matched = false;
  auto try_one = [&](auto tag) CV_LAMBDA_ALWAYS_INLINE -> bool {
    constexpr int kV = decltype(tag)::value;
    constexpr int kBit = (CV_MAT_CN(kV) - 1) * 8 + CV_MAT_DEPTH(kV);
    if constexpr (((kMask >> kBit) & 1ULL) != 0ULL) {
      if (val == kV) {
        fn(tag);
        matched = true;
        return true;
      }
    }
    return false;
  };
  (void)(try_one(std::integral_constant<int, Vs>{}) || ...);
  return matched;
}

constexpr bool isValidInputArrayTypeTag(int t) {
  const int d = CV_MAT_DEPTH(t);
  const int cn = CV_MAT_CN(t);
  return d >= CV_8U && d <= CV_16F && cn >= 1 && cn <= 4 &&
         t == CV_MAKETYPE(d, cn);
}

// Packs CV_* type tags for depths CV_8U..CV_16F (0..7) and 1..4 channels into
// bits [0, 31]: bit = (cn - 1) * 8 + depth (low byte holds all 1-channel tags).
constexpr int staticTypeBitIndex(int t) {
  return isValidInputArrayTypeTag(t)
             ? ((CV_MAT_CN(t) - 1) * 8 + CV_MAT_DEPTH(t))
             : -1;
}

template <int T>
inline constexpr uint64_t kStaticTypeBitMask =
    isValidInputArrayTypeTag(T) ? (uint64_t{1} << staticTypeBitIndex(T))
                                : uint64_t{0};

constexpr uint32_t depthMaskFromTypeMask(uint64_t type_mask) {
  uint32_t dm = 0;
  for (int cn = 0; cn < 4; ++cn) {
    dm |= static_cast<uint32_t>((type_mask >> (cn * 8)) & 0xFFULL);
  }
  return dm;
}

constexpr uint32_t elemSizeMaskFromDepthMask(uint32_t depth_mask) {
  uint32_t em = 0;
  for (int d = CV_8U; d <= CV_16F; ++d) {
    if (((depth_mask >> d) & 1u) != 0u) {
      em |= (uint32_t{1} << CV_ELEM_SIZE1(d));
    }
  }
  return em;
}

// Precondition: mask is a nonzero power of two. Returns its 0-based bit index.
constexpr int singleBitIndex32(uint32_t mask) {
  int i = 0;
  while (mask > 1u) {
    mask >>= 1u;
    ++i;
  }
  return i;
}

constexpr int singleBitIndex64(uint64_t mask) {
  int i = 0;
  while (mask > 1ULL) {
    mask >>= 1ULL;
    ++i;
  }
  return i;
}

// _OutputArray(const Mat&) and _OutputArray(const UMat&) set FIXED_TYPE with
// CV_MAT_TYPE(flags) == 0 (the real type lives on the Mat/UMat object at
// runtime). Only treat CV_MAT_TYPE(df) as a compile-time type when it cannot
// collide with those constructors.
constexpr CV_ALWAYS_INLINE bool hasCompileTimeOutputType_(int df) {
  if (!(df & static_cast<int>(_InputArray::FIXED_TYPE))) return false;
  const int k = df & static_cast<int>(_InputArray::KIND_MASK);
  if (k == static_cast<int>(_InputArray::UMAT)) return false;
  if (k == static_cast<int>(_InputArray::MAT) &&
      (df & static_cast<int>(_InputArray::FIXED_SIZE)) &&
      CV_MAT_TYPE(df) == 0) {
    return false;
  }
  return true;
}

// Returns true when dst can accept expected_depth without conversion; returns
// false conservatively for runtime-typed non-Mat outputs (e.g. UMat) so callers
// fall back to OpenCV's dynamic entry point.
CV_ALWAYS_INLINE bool outputMatchesDepth_(OutputArray dst, int expected_depth) {
  const int df = dst.getFlags();
  if (!(df & _InputArray::FIXED_TYPE)) return true;
  if (hasCompileTimeOutputType_(df)) return CV_MAT_DEPTH(df) == expected_depth;
  if ((df & _InputArray::KIND_MASK) == _InputArray::MAT) {
    return static_cast<const Mat*>(dst.getObj())->depth() == expected_depth;
  }
  return false;
}

inline constexpr uint32_t kSupportedArithmDepthMask =
    (1u << CV_8U) | (1u << CV_8S) | (1u << CV_16U) | (1u << CV_16S) |
    (1u << CV_32S) | (1u << CV_32F) | (1u << CV_64F) | (1u << CV_16F);
inline constexpr uint32_t kFloatDepthMask =
    (1u << CV_32F) | (1u << CV_64F) | (1u << CV_16F);
inline constexpr uint32_t kSupportedFilterDepthMask =
    (1u << CV_8U) | (1u << CV_16U) | (1u << CV_16S) | (1u << CV_32F) |
    (1u << CV_64F);
inline constexpr uint32_t kSupportedBoxFilterDepthMask =
    kSupportedFilterDepthMask | (1u << CV_32S);

template <int Depth>
CV_EXPORTS MatExpr makeCmpExpr(int cmpop, const Mat& a, const Mat& b);
template <int Depth>
CV_EXPORTS MatExpr makeCmpExpr(int cmpop, const Mat& a, double s);

// Matches OpenCV's private cv::BinaryFunc signature without exposing precomp.hpp.
using ConvertBinaryFunc = void (*)(const uchar*, size_t, const uchar*, size_t,
                                   uchar*, size_t, Size, void*);
using ConvertFuncGetter = ConvertBinaryFunc (*)(int, int);

[[noreturn]] CV_EXPORTS void rejectInputArrayType();

// Skips runtime checks (and leaves lazy callable `val` unevaluated) when kMask
// contains a single bit; otherwise dispatches matching bits or throws
// (StsUnsupportedFormat) via rejectInputArrayType().
template <uint32_t kMask, typename Val, typename Fn, int... Vs>
CV_ALWAYS_INLINE void dispatchStaticMask32_(
    Val&& val, std::integer_sequence<int, Vs...> seq, Fn&& fn) {
  if constexpr (kMask != 0u && (kMask & (kMask - 1u)) == 0u) {
    fn(std::integral_constant<int, singleBitIndex32(kMask)>{});
  } else {
    const int v = [&]() CV_LAMBDA_ALWAYS_INLINE -> int {
      if constexpr (std::is_invocable_v<Val>) {
        return val();
      } else {
        return val;
      }
    }();
    if (v < 0 || !dispatchBitMask32<kMask>(v, seq, std::forward<Fn>(fn))) {
      rejectInputArrayType();
    }
  }
}

CV_EXPORTS void copyToSameType(const Mat& src, OutputArray dst);
CV_EXPORTS void convertToImpl(const Mat& src, OutputArray dst, int rtype,
                              double alpha, double beta,
                              ConvertFuncGetter getNoScale,
                              ConvertFuncGetter getScale);
template <int StaticS, int StaticD>
CV_EXPORTS ConvertBinaryFunc getConvertFunc(int sdepth, int ddepth);
template <int StaticS, int StaticD>
CV_EXPORTS ConvertBinaryFunc getConvertScaleFunc(int sdepth, int ddepth);

// Passes nullptr for whichever of getNoScale / getScale is provably dead using
// Mat::convertTo's 1e-15 tolerance, avoiding a relocation to the unused table.
template <int SD, int DD>
CV_ALWAYS_INLINE void dispatchConvertToScale_(const Mat& src, OutputArray dst,
                                              int rtype, double alpha,
                                              double beta) {
  if (CV_IS_COMPILE_TIME_CONSTANT(alpha) && CV_IS_COMPILE_TIME_CONSTANT(beta) &&
      alpha == 1.0 && beta == 0.0) {
    convertToImpl(src, dst, rtype, alpha, beta, &getConvertFunc<SD, DD>,
                  nullptr);
    return;
  }
  if ((CV_IS_COMPILE_TIME_CONSTANT(alpha) &&
       (alpha < 1.0 - 1e-15 || alpha > 1.0 + 1e-15)) ||
      (CV_IS_COMPILE_TIME_CONSTANT(beta) && (beta < -1e-15 || beta > 1e-15))) {
    convertToImpl(src, dst, rtype, alpha, beta, nullptr,
                  &getConvertScaleFunc<SD, DD>);
    return;
  }
  if constexpr (SD >= 0 || DD >= 0) {
    convertToImpl(src, dst, rtype, alpha, beta, &getConvertFunc<SD, DD>,
                  &getConvertScaleFunc<SD, DD>);
  } else {
    src.convertTo(dst, rtype, alpha, beta);
  }
}

// Resolves a compile-time destination depth `dd` (-1 when runtime-dependent)
// from rtype, dst's _InputArray flags, and StaticSDepth before invoking
// dispatchConvertToScale_.
template <int StaticSDepth>
CV_ALWAYS_INLINE void dispatchConvertTo(const Mat& src, OutputArray dst,
                                        int rtype, double alpha, double beta) {
  const int df = dst.getFlags();
  const bool df_const = CV_IS_COMPILE_TIME_CONSTANT(df);
  int dd = -1;
  if (CV_IS_COMPILE_TIME_CONSTANT(rtype)) {
    if (rtype >= 0) {
      dd = CV_MAT_DEPTH(rtype);
      const bool known_scaled =
          (CV_IS_COMPILE_TIME_CONSTANT(alpha) &&
           (alpha < 1.0 - 1e-15 || alpha > 1.0 + 1e-15)) ||
          (CV_IS_COMPILE_TIME_CONSTANT(beta) &&
           (beta < -1e-15 || beta > 1e-15));
      if (df_const && (df & _InputArray::FIXED_TYPE)) {
        if (hasCompileTimeOutputType_(df)) {
          if (CV_MAT_DEPTH(df) != dd) {
            if constexpr (StaticSDepth >= 0) {
              // Matches Mat::convertTo: unscaled sdepth == rtype routes through
              // copyTo, which converts straight to a mismatched fixed-type dst.
              if (dd == StaticSDepth && CV_IS_COMPILE_TIME_CONSTANT(alpha) &&
                  CV_IS_COMPILE_TIME_CONSTANT(beta) && alpha == 1.0 &&
                  beta == 0.0) {
                dd = CV_MAT_DEPTH(df);
              } else {
                dd = -1;
              }
            } else {
              dd = -1;
            }
          }
        } else if (!known_scaled && (StaticSDepth < 0 || dd == StaticSDepth)) {
          // OutputArray(const Mat&) / OutputArray(const UMat&): fixed-type dst
          // depth is only known at runtime; if rtype == sdepth && noScale,
          // convertToImpl rewrites ddepth to dst.depth().
          dd = -1;
        }
      } else if (!df_const && !known_scaled &&
                 (StaticSDepth < 0 || dd == StaticSDepth)) {
        dd = -1;
      }
    } else if (df_const && hasCompileTimeOutputType_(df)) {
      dd = CV_MAT_DEPTH(df);
    } else if constexpr (StaticSDepth >= 0) {
      if (df_const && !(df & _InputArray::FIXED_TYPE)) {
        dd = StaticSDepth;
      }
    }
  }
  if (CV_IS_COMPILE_TIME_CONSTANT(dd) && dd >= 0) {
    if (dispatchSeq(dd, StaticDepthSeq{}, [&](auto d) CV_LAMBDA_ALWAYS_INLINE {
          dispatchConvertToScale_<StaticSDepth, decltype(d)::value>(
              src, dst, rtype, alpha, beta);
        })) {
      return;
    }
  }
  dispatchConvertToScale_<StaticSDepth, -1>(src, dst, rtype, alpha, beta);
}

}  // namespace cv::detail

namespace cv {

#define CV_HAS_STATIC_INPUT_ARRAY 1

// Non-owning wrapper tagging a runtime cv::Mat with the exhaustive set of CV_*
// types (CV_8U..CV_16F, 1..4 channels) a call site permits. Inherits
// _InputArray so unspecialized OpenCV APIs accept it transparently; prunable
// overloads instantiate kernels only for listed types and throw
// (StsUnsupportedFormat) via rejectInputArrayType() on a runtime mismatch.
//
// On GCC/Clang, validation is deferred to validate_() inside each prunable
// overload (where callers are expected to pass InputArray_); other compilers
// validate eagerly in the constructor because __builtin_constant_p is disabled.
template <int Type0, int... MoreTypes>
class InputArray_ : public _InputArray {
 public:
  static constexpr uint64_t kTypeMask =
      detail::kStaticTypeBitMask<Type0> |
      (detail::kStaticTypeBitMask<MoreTypes> | ... | uint64_t{0});
  static_assert(detail::isValidInputArrayTypeTag(Type0) &&
                    (detail::isValidInputArrayTypeTag(MoreTypes) && ...),
                "Unsupported matrix type in cv::InputArray_<...>");

  CV_ALWAYS_INLINE explicit InputArray_(const Mat& m) : _InputArray(m) {
#if !defined(__GNUC__) && !defined(__clang__)
    const int bit = detail::staticTypeBitIndex(m.type());
    if (bit < 0 || ((kTypeMask >> bit) & 1ULL) == 0ULL) {
      detail::rejectInputArrayType();
    }
#endif
  }

  CV_ALWAYS_INLINE const Mat& mat() const {
    return *static_cast<const Mat*>(this->obj);
  }

  CV_ALWAYS_INLINE void validate_() const {
    const int bit = detail::staticTypeBitIndex(mat().type());
    if (bit < 0 || ((kTypeMask >> bit) & 1ULL) == 0ULL) {
      detail::rejectInputArrayType();
    }
  }

  CV_ALWAYS_INLINE void convertTo(OutputArray m, int rtype, double alpha = 1,
                                  double beta = 0) const {
    validate_();
    const Mat& src = mat();
    constexpr uint32_t kDMask = detail::depthMaskFromTypeMask(kTypeMask);
    detail::dispatchStaticMask32_<kDMask>(
        src.depth(), detail::StaticDepthSeq{},
        [&](auto d) CV_LAMBDA_ALWAYS_INLINE {
          detail::dispatchConvertTo<decltype(d)::value>(src, m, rtype, alpha,
                                                        beta);
        });
  }
};

namespace detail {

// Defaults kDepthMask to all-ones so intersecting two operands in
// kBinaryDepthMask_ preserves the constrained operand's mask when paired with
// an untyped Mat or scalar.
template <typename T>
struct StaticMatTraits {
  static constexpr bool kIsMat = false;
  static constexpr bool kIsStaticMat = false;
  static constexpr bool kIsInputArrayList = false;
  static constexpr uint64_t kTypeMask = 0ULL;
  static constexpr uint32_t kDepthMask = 0xFFFFFFFFu;
  static constexpr int kType = -1;
  static constexpr int kDepth = -1;
  static constexpr int kChannels = 0;
};

template <>
struct StaticMatTraits<Mat> {
  static constexpr bool kIsMat = true;
  static constexpr bool kIsStaticMat = false;
  static constexpr bool kIsInputArrayList = false;
  static constexpr uint64_t kTypeMask = 0ULL;
  static constexpr uint32_t kDepthMask = 0xFFFFFFFFu;
  static constexpr int kType = -1;
  static constexpr int kDepth = -1;
  static constexpr int kChannels = 0;
};

template <typename _Tp>
struct StaticMatTraits<Mat_<_Tp>> {
  static constexpr bool kIsMat = true;
  static constexpr bool kIsStaticMat = true;
  static constexpr bool kIsInputArrayList = false;
  static constexpr int kType = traits::Type<_Tp>::value;
  static constexpr int kDepth = traits::Depth<_Tp>::value;
  static constexpr int kChannels = DataType<_Tp>::channels;
  static constexpr uint64_t kTypeMask = kStaticTypeBitMask<kType>;
  static constexpr uint32_t kDepthMask = uint32_t{1} << kDepth;
};

template <int Type0, int... MoreTypes>
struct StaticMatTraits<InputArray_<Type0, MoreTypes...>> {
  static constexpr bool kIsMat = false;
  static constexpr bool kIsStaticMat = false;
  static constexpr bool kIsInputArrayList = true;
  static constexpr uint64_t kTypeMask =
      InputArray_<Type0, MoreTypes...>::kTypeMask;
  static constexpr uint32_t kDepthMask = depthMaskFromTypeMask(kTypeMask);
  static constexpr int kType = -1;
  static constexpr int kDepth = -1;
  static constexpr int kChannels = 0;
};

// kIsPrunableSrc includes untyped cv::Mat for ops that can still prune on
// compile-time flags (e.g. omitted mask, normType, interpolation, cvtColor
// code). kIsTypedSrc is restricted to operands with static depth constraints.
template <typename T>
inline constexpr bool kIsPrunableSrc =
    StaticMatTraits<T>::kIsMat || StaticMatTraits<T>::kIsInputArrayList;

template <typename T>
inline constexpr bool kIsTypedSrc =
    StaticMatTraits<T>::kIsStaticMat || StaticMatTraits<T>::kIsInputArrayList;

template <typename Src, uint32_t kAllowedMask = kSupportedArithmDepthMask>
constexpr int staticDepthOf_() {
  if constexpr (StaticMatTraits<Src>::kIsStaticMat &&
                (StaticMatTraits<Src>::kDepthMask & kAllowedMask) != 0u) {
    return singleBitIndex32(StaticMatTraits<Src>::kDepthMask);
  }
  return -1;
}

template <typename T>
struct IsScalarOperand : std::is_arithmetic<T> {};

template <typename _Tp>
struct IsScalarOperand<Scalar_<_Tp>> : std::true_type {};

template <typename T>
inline constexpr bool kIsScalarOperand =
    IsScalarOperand<std::decay_t<T>>::value;

template <typename _Tp>
inline constexpr bool kHasStaticCmp_ =
    traits::Depth<_Tp>::value >= 0 && traits::Depth<_Tp>::value < 32 &&
    ((uint32_t{1} << traits::Depth<_Tp>::value) & kSupportedArithmDepthMask) !=
        0u;

template <typename T>
CV_ALWAYS_INLINE const Mat& unwrapMat_(const T& src) {
  if constexpr (StaticMatTraits<T>::kIsInputArrayList) {
    return src.mat();
  } else {
    return src;
  }
}

// Returns a reference without constructing an _InputArray temporary, so callers
// forwarding to an InputArray parameter keep conversion temporaries (e.g.
// double from int/float) alive for the full duration of the callee.
template <typename T>
CV_ALWAYS_INLINE decltype(auto) forwardInputArray_(const T& src) {
  if constexpr (StaticMatTraits<T>::kIsInputArrayList) {
    return src.mat();
  } else {
    return (src);
  }
}

template <typename T>
CV_ALWAYS_INLINE void validateInputArray_(const T& src) {
  if constexpr (StaticMatTraits<T>::kIsInputArrayList) {
    src.validate_();
  }
}

}  // namespace detail

// Preserves Mat::copyTo's implicit depth conversion into a typed Mat_ of the
// same channel count without pulling in the full dynamic Mat::convertTo table.
template <typename _M, typename>
CV_ALWAYS_INLINE void Mat::copyTo(_M&& m) const {
  using MatT = std::decay_t<_M>;
  if constexpr (detail::StaticMatTraits<MatT>::kIsStaticMat) {
    constexpr int kDType = detail::StaticMatTraits<MatT>::kType;
    constexpr int kDDepth = detail::StaticMatTraits<MatT>::kDepth;
    constexpr int kDCh = detail::StaticMatTraits<MatT>::kChannels;
    if (type() != kDType) {
      CV_Assert(channels() == kDCh);
      if constexpr (kDDepth >= CV_8U && kDDepth <= CV_16F) {
        detail::convertToImpl(*this, OutputArray(static_cast<_M&&>(m)), kDType,
                              1.0, 0.0, &detail::getConvertFunc<-1, kDDepth>,
                              nullptr);
        return;
      }
      convertTo(OutputArray(static_cast<_M&&>(m)), kDType);
      return;
    }
  }
  detail::copyToSameType(*this, OutputArray(static_cast<_M&&>(m)));
}

template <typename _M, typename>
CV_ALWAYS_INLINE void Mat::convertTo(_M&& m, int rtype, double alpha,
                                     double beta) const {
  detail::dispatchConvertTo<-1>(*this, OutputArray(static_cast<_M&&>(m)), rtype,
                                alpha, beta);
}

template <typename _Tp>
CV_ALWAYS_INLINE void Mat_<_Tp>::copyTo(OutputArray m) const {
  const int df = m.getFlags();
  // Keep CUDA_GPU_MAT uploads on Mat::copyTo's dynamic path.
  if (CV_IS_COMPILE_TIME_CONSTANT(df) &&
      (df & _InputArray::KIND_MASK) != _InputArray::CUDA_GPU_MAT) {
    if (!(df & _InputArray::FIXED_TYPE)) {
      detail::copyToSameType(*this, m);
      return;
    }
    auto copy_or_convert = [&](int dt) CV_LAMBDA_ALWAYS_INLINE {
      if (dt == traits::Type<_Tp>::value) {
        detail::copyToSameType(*this, m);
      } else {
        CV_Assert(DataType<_Tp>::channels == CV_MAT_CN(dt));
        convertTo(m, CV_MAT_DEPTH(dt));
      }
    };
    if (detail::hasCompileTimeOutputType_(df)) {
      copy_or_convert(CV_MAT_TYPE(df));
      return;
    }
    if ((df & _InputArray::KIND_MASK) == _InputArray::MAT) {
      copy_or_convert(static_cast<const Mat*>(m.getObj())->type());
      return;
    }
  }
  Mat::copyTo(m);
}

template <typename _Tp>
CV_ALWAYS_INLINE void Mat_<_Tp>::convertTo(OutputArray m, int rtype,
                                           double alpha, double beta) const {
  constexpr int kSDepth = traits::Depth<_Tp>::value;
  if constexpr (kSDepth >= CV_8U && kSDepth <= CV_16F) {
    detail::dispatchConvertTo<kSDepth>(*this, m, rtype, alpha, beta);
    return;
  }
  Mat::convertTo(m, rtype, alpha, beta);
}

// Intercepts Mat_<_Tp> comparisons before OpenCV's untyped Mat operators so
// callers bind to MatOp_Cmp_T<Depth> instead of the multi-depth MatOp_Cmp;
// REV_CMP flips non-symmetric operators when the scalar is on the left.
#define CV_DEFINE_STATIC_CMP_OP_(OP, CMP, REV_CMP)                         \
  template <typename _Tp,                                                  \
            typename = std::enable_if_t<detail::kHasStaticCmp_<_Tp>>>      \
  CV_ALWAYS_INLINE MatExpr operator OP(const Mat_<_Tp>& a,                 \
                                       const Mat_<_Tp>& b) {               \
    return detail::makeCmpExpr<traits::Depth<_Tp>::value>(CMP, a, b);      \
  }                                                                        \
  template <typename _Tp,                                                  \
            typename = std::enable_if_t<detail::kHasStaticCmp_<_Tp>>>      \
  CV_ALWAYS_INLINE MatExpr operator OP(const Mat_<_Tp>& a, double s) {     \
    return detail::makeCmpExpr<traits::Depth<_Tp>::value>(CMP, a, s);      \
  }                                                                        \
  template <typename _Tp,                                                  \
            typename = std::enable_if_t<detail::kHasStaticCmp_<_Tp>>>      \
  CV_ALWAYS_INLINE MatExpr operator OP(double s, const Mat_<_Tp>& a) {     \
    return detail::makeCmpExpr<traits::Depth<_Tp>::value>(REV_CMP, a, s);  \
  }

CV_DEFINE_STATIC_CMP_OP_(<, CMP_LT, CMP_GT)
CV_DEFINE_STATIC_CMP_OP_(<=, CMP_LE, CMP_GE)
CV_DEFINE_STATIC_CMP_OP_(==, CMP_EQ, CMP_EQ)
CV_DEFINE_STATIC_CMP_OP_(!=, CMP_NE, CMP_NE)
CV_DEFINE_STATIC_CMP_OP_(>=, CMP_GE, CMP_LE)
CV_DEFINE_STATIC_CMP_OP_(>, CMP_GT, CMP_LT)
#undef CV_DEFINE_STATIC_CMP_OP_

}  // namespace cv

#endif  // OPENCV_CORE_MAT_STATIC_PRUNING_HPP
#endif  // OPENCV_CORE_MAT_HPP
