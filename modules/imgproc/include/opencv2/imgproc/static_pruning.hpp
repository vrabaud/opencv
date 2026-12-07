// Redirect direct includes through imgproc.hpp so these overloads are always
// parsed after OpenCV's canonical cv:: declarations and detail::CvtFamily.
#ifndef OPENCV_IMGPROC_HPP
#include "opencv2/imgproc.hpp"
#else
#ifndef OPENCV_IMGPROC_STATIC_PRUNING_HPP
#define OPENCV_IMGPROC_STATIC_PRUNING_HPP

// Static-pruning dispatch layer for imgproc operations (blur/box/linear
// filters, morphology, resize, warpAffine/warpPerspective/remap, cvtColor, and
// connectedComponents). Out-of-line cv::detail:: templates are explicitly
// instantiated in imgproc/src/*.cpp without changing upstream CV_EXPORTS ABI.

namespace cv::detail {

// Subset of (algorithm, connectivity, label depth) combinations explicitly
// instantiated in connectedcomponents.cpp; everything else maps to Unknown and
// falls back to dynamic cv::connectedComponents*.
enum class CclVariant : int {
  Bolelli8_32S = 0,
  Bolelli4_32S = 1,
  Bolelli8_16U = 2,
  Bolelli4_16U = 3,
  Grana8_32S = 4,
  Wu_32S = 5,
  Count = 6,
  Unknown = -1,
};

template <int Depth>
CV_EXPORTS void GaussianBlur(InputArray src, OutputArray dst, Size ksize,
                             double sigmaX, double sigmaY, int borderType,
                             AlgorithmHint hint);

template <int SDepth, int DDepth>
CV_EXPORTS void boxFilter(InputArray src, OutputArray dst, int ddepth,
                          Size ksize, Point anchor, bool normalize,
                          int borderType);

template <int Op, int Depth>
CV_EXPORTS void morphOp(InputArray src, OutputArray dst, InputArray kernel,
                        Point anchor, int iterations, int borderType,
                        const Scalar& borderValue);

template <int Depth>
CV_EXPORTS void morphologyEx(InputArray src, OutputArray dst, int op,
                             InputArray kernel, Point anchor, int iterations,
                             int borderType, const Scalar& borderValue);

template <int SDepth, int DDepth>
CV_EXPORTS void filter2D(InputArray src, OutputArray dst, int ddepth,
                         InputArray kernel, Point anchor, double delta,
                         int borderType);

template <int SDepth, int DDepth>
CV_EXPORTS void sepFilter2D(InputArray src, OutputArray dst, int ddepth,
                            InputArray kernelX, InputArray kernelY,
                            Point anchor, double delta, int borderType);

template <int Depth, int Interp>
CV_EXPORTS void resize(InputArray src, OutputArray dst, Size dsize, double fx,
                       double fy, int interpolation);

template <int SrcType, int Interp>
CV_EXPORTS void warpAffine(InputArray src, OutputArray dst, InputArray M,
                           Size dsize, int flags, int borderMode,
                           const Scalar& borderValue, AlgorithmHint hint);

template <int SrcType, int Interp>
CV_EXPORTS void warpPerspective(InputArray src, OutputArray dst, InputArray M,
                                Size dsize, int flags, int borderMode,
                                const Scalar& borderValue, AlgorithmHint hint);

template <int SrcType, int Interp>
CV_EXPORTS void remap(InputArray src, OutputArray dst, InputArray map1,
                      InputArray map2, int interpolation, int borderMode,
                      const Scalar& borderValue, AlgorithmHint hint);

template <CvtFamily Family>
CV_EXPORTS void cvtColor(InputArray src, OutputArray dst, int code, int dstCn,
                         AlgorithmHint hint);

template <CclVariant Var>
CV_EXPORTS int connectedComponents(InputArray image, OutputArray labels,
                                   int connectivity, int ltype, int ccltype);

template <CclVariant Var>
CV_EXPORTS int connectedComponentsWithStats(
    InputArray image, OutputArray labels, OutputArray stats,
    OutputArray centroids, int connectivity, int ltype, int ccltype);

using ResizeInterpSeq =
    std::integer_sequence<int, INTER_NEAREST, INTER_LINEAR, INTER_CUBIC,
                          INTER_AREA, INTER_LANCZOS4, INTER_LINEAR_EXACT,
                          INTER_NEAREST_EXACT>;
using WarpInterpSeq = std::integer_sequence<int, INTER_NEAREST, INTER_LINEAR,
                                            INTER_CUBIC, INTER_LANCZOS4>;
using CclVarSeq =
    std::make_integer_sequence<int, static_cast<int>(CclVariant::Count)>;
using CvtFamilySeq =
    std::make_integer_sequence<int, static_cast<int>(CvtFamily::Count)>;

enum class FilterDDepthMode { kBox, kFilter2D, kSepFilter2D };

// Mirrors the (srcDepth, dstDepth) pairs explicitly instantiated in
// box_filter.dispatch.cpp and filter.dispatch.cpp (mapping ddepth < 0 to SD)
// so unsupported combinations throw without referencing a dynamic fallback.
template <int SD, FilterDDepthMode Mode, typename CallT>
CV_ALWAYS_INLINE void dispatchFilterDDepth_(int ddepth, const char* err_msg,
                                            CallT&& call) {
  const int dd = (ddepth < 0) ? SD : CV_MAT_DEPTH(ddepth);
  auto try_seq = [&](auto seq) CV_LAMBDA_ALWAYS_INLINE -> bool {
    return dispatchSeq(dd, seq, [&](auto d) CV_LAMBDA_ALWAYS_INLINE { call(d); });
  };
  if constexpr (SD == CV_8U) {
    if constexpr (Mode == FilterDDepthMode::kBox) {
      if (try_seq(std::integer_sequence<int, CV_8U, CV_32F, CV_64F>{})) return;
    } else {
      if (try_seq(FilterDepthSeq{})) return;
    }
  } else if constexpr (Mode != FilterDDepthMode::kBox &&
                       (SD == CV_16U || SD == CV_16S)) {
    if (try_seq(std::integer_sequence<int, SD, CV_32F, CV_64F>{})) return;
  } else if constexpr (Mode == FilterDDepthMode::kSepFilter2D && SD == CV_32F) {
    if (try_seq(std::integer_sequence<int, CV_32F, CV_64F>{})) return;
  } else if (dd == SD) {
    call(std::integral_constant<int, SD>{});
    return;
  }
  CV_Error(Error::StsUnsupportedFormat, err_msg);
}

template <typename Src, uint32_t kAllowedMask, typename DepthSeq,
          typename CallT, typename CallFallback>
CV_ALWAYS_INLINE void dispatchTypedFilterDepth_(const Src& src,
                                                DepthSeq depth_seq,
                                                CallT&& callT,
                                                CallFallback&& callFallback) {
  const _InputArray s(unwrapMat_(src));
  constexpr uint32_t kDM = StaticMatTraits<Src>::kDepthMask;
  if constexpr (StaticMatTraits<Src>::kIsInputArrayList) {
    validateInputArray_(src);
    static_assert(kDM != 0u && (kDM & ~kAllowedMask) == 0u,
                  "Unsupported depth in cv::InputArray_<...> filter/morph");
    dispatchStaticMask32_<kDM>(
        src.mat().depth(), depth_seq,
        [&](auto d) CV_LAMBDA_ALWAYS_INLINE { callT(d, s); });
    return;
  }
  constexpr int kD = staticDepthOf_<Src, kAllowedMask>();
  if constexpr (kD >= 0) {
    callT(std::integral_constant<int, kD>{}, s);
    return;
  }
  callFallback(s);
}

template <typename Src, typename CallT, typename CallFallback>
CV_ALWAYS_INLINE void dispatchResize_(const Src& src, int interp,
                                      bool const_interp, CallT&& callT,
                                      CallFallback&& callFallback) {
  const _InputArray s(unwrapMat_(src));
  auto run_depth = [&](auto d_tag) CV_LAMBDA_ALWAYS_INLINE {
    constexpr int kD = decltype(d_tag)::value;
    if (const_interp &&
        dispatchSeq(interp, ResizeInterpSeq{},
                    [&](auto i_tag) CV_LAMBDA_ALWAYS_INLINE {
                      constexpr int kI = decltype(i_tag)::value;
                      if constexpr (kI == INTER_NEAREST ||
                                    kI == INTER_NEAREST_EXACT) {
                        // Nearest-neighbor resize dispatches by element size,
                        // so collapse to StaticDepth = -1 to share one symbol.
                        callT(std::integral_constant<int, -1>{}, i_tag, s);
                      } else {
                        callT(d_tag, i_tag, s);
                      }
                    })) {
      return;
    }
    if constexpr (kD >= 0) {
      callT(d_tag, std::integral_constant<int, -1>{}, s);
    } else {
      callFallback(s);
    }
  };
  if constexpr (StaticMatTraits<Src>::kIsInputArrayList) {
    validateInputArray_(src);
    constexpr uint32_t kDM = StaticMatTraits<Src>::kDepthMask;
    dispatchStaticMask32_<kDM>(src.mat().depth(), StaticDepthSeq{}, run_depth);
    return;
  }
  run_depth(std::integral_constant<int, staticDepthOf_<Src>()>{});
}

template <typename Src, typename CallT, typename CallFallback>
CV_ALWAYS_INLINE void dispatchWarp_(const Src& src, int interp,
                                    bool const_interp, CallT&& callT,
                                    CallFallback&& callFallback) {
  const _InputArray s(unwrapMat_(src));
  // Collapse full CV_* type to channel-agnostic depth unless the call can hit
  // a channel-specialized path (INTER_NEAREST fast path or INTER_CUBIC on
  // kSupportedFilterDepthMask depths).
  auto call_canonical = [&](auto st_tag, auto it_tag) CV_LAMBDA_ALWAYS_INLINE {
    constexpr int kST = decltype(st_tag)::value;
    constexpr int kIT = decltype(it_tag)::value;
    if constexpr (kST >= 0) {
      constexpr int kD = CV_MAT_DEPTH(kST);
      if constexpr (kIT == INTER_LINEAR || kIT == INTER_LANCZOS4 ||
                    ((uint32_t{1} << kD) & kSupportedFilterDepthMask) == 0u) {
        callT(std::integral_constant<int, kD>{}, it_tag, s);
        return;
      }
    }
    callT(st_tag, it_tag, s);
  };
  auto run_type = [&](auto st_tag) CV_LAMBDA_ALWAYS_INLINE {
    constexpr int kST = decltype(st_tag)::value;
    if (const_interp &&
        dispatchSeq(interp, WarpInterpSeq{},
                    [&](auto it_tag) CV_LAMBDA_ALWAYS_INLINE {
                      call_canonical(st_tag, it_tag);
                    })) {
      return;
    }
    if constexpr (kST >= 0) {
      call_canonical(st_tag, std::integral_constant<int, -1>{});
    } else {
      callFallback(s);
    }
  };
  if constexpr (StaticMatTraits<Src>::kIsInputArrayList) {
    validateInputArray_(src);
    constexpr uint64_t kTM = StaticMatTraits<Src>::kTypeMask;
    if constexpr ((kTM & (kTM - 1ULL)) == 0ULL) {
      // Inverse of staticTypeBitIndex(): bit = (cn - 1) * 8 + depth.
      constexpr int kBit = singleBitIndex64(kTM);
      run_type(
          std::integral_constant<int, CV_MAKETYPE(kBit % 8, (kBit / 8) + 1)>{});
    } else if (!dispatchBitMask64<kTM>(src.mat().type(), StaticMatTypeSeq{},
                                       run_type)) {
      rejectInputArrayType();
    }
    return;
  }
  if constexpr (StaticMatTraits<Src>::kIsStaticMat) {
    constexpr uint64_t kTM = StaticMatTraits<Src>::kTypeMask;
    if constexpr (kTM != 0ULL) {
      constexpr int kBit = singleBitIndex64(kTM);
      run_type(
          std::integral_constant<int, CV_MAKETYPE(kBit % 8, (kBit / 8) + 1)>{});
      return;
    }
  }
  run_type(std::integral_constant<int, -1>{});
}

constexpr CV_ALWAYS_INLINE CclVariant cclVariant(int connectivity, int ltype,
                                                 int ccltype) {
  const int ld = CV_MAT_DEPTH(ltype);
  const bool is_bolelli =
      (ccltype == CCL_DEFAULT || ccltype == CCL_SPAGHETTI ||
       ccltype == CCL_BOLELLI);
  if (is_bolelli && connectivity == 8 && ld == CV_32S)
    return CclVariant::Bolelli8_32S;
  if (is_bolelli && connectivity == 4 && ld == CV_32S)
    return CclVariant::Bolelli4_32S;
  if (is_bolelli && connectivity == 8 && ld == CV_16U)
    return CclVariant::Bolelli8_16U;
  if (is_bolelli && connectivity == 4 && ld == CV_16U)
    return CclVariant::Bolelli4_16U;
  if ((ccltype == CCL_BBDT || ccltype == CCL_GRANA) && connectivity == 8 &&
      ld == CV_32S)
    return CclVariant::Grana8_32S;
  // Matches connectedComponents_sub1 in connectedcomponents.cpp, which routes
  // 4-connected BBDT/Grana requests to the Wu/SAUF implementation.
  if ((ccltype == CCL_SAUF || ccltype == CCL_WU ||
       ((ccltype == CCL_BBDT || ccltype == CCL_GRANA) && connectivity == 4)) &&
      (connectivity == 8 || connectivity == 4) && ld == CV_32S)
    return CclVariant::Wu_32S;
  return CclVariant::Unknown;
}

template <typename Src, typename CallT, typename CallFallback>
CV_ALWAYS_INLINE int dispatchCcl_(const Src& image, int v, bool const_v,
                                  CallT&& callT, CallFallback&& callFallback) {
  validateInputArray_(image);
  const _InputArray s(unwrapMat_(image));
  int out = 0;
  if (const_v && v >= 0 &&
      dispatchSeq(v, CclVarSeq{}, [&](auto vt) CV_LAMBDA_ALWAYS_INLINE {
        out = callT(vt, s);
      })) {
    return out;
  }
  return callFallback(s);
}

}  // namespace cv::detail

namespace cv {

// --- Unified C++17 / C++20 SFINAE overloads preserving upstream ABI ---

template <typename Src, typename = std::enable_if_t<detail::kIsTypedSrc<Src>>>
CV_ALWAYS_INLINE void GaussianBlur(const Src& src, OutputArray dst, Size ksize,
                                   double sigmaX, double sigmaY = 0,
                                   int borderType = BORDER_DEFAULT,
                                   AlgorithmHint hint = cv::ALGO_HINT_DEFAULT) {
  detail::dispatchTypedFilterDepth_<Src, detail::kSupportedFilterDepthMask>(
      src, detail::FilterDepthSeq{},
      [&](auto d, InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        detail::GaussianBlur<decltype(d)::value>(s, dst, ksize, sigmaX, sigmaY,
                                                 borderType, hint);
      },
      [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        cv::GaussianBlur(s, dst, ksize, sigmaX, sigmaY, borderType, hint);
      });
}

template <typename Src, typename = std::enable_if_t<detail::kIsTypedSrc<Src>>>
CV_ALWAYS_INLINE void boxFilter(const Src& src, OutputArray dst, int ddepth,
                                Size ksize, Point anchor = Point(-1, -1),
                                bool normalize = true,
                                int borderType = BORDER_DEFAULT) {
  detail::dispatchTypedFilterDepth_<Src, detail::kSupportedBoxFilterDepthMask>(
      src, detail::BoxFilterDepthSeq{},
      [&](auto d, InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        constexpr int kSD = decltype(d)::value;
        detail::dispatchFilterDDepth_<kSD, detail::FilterDDepthMode::kBox>(
            ddepth, "Unsupported ddepth combination in cv::boxFilter",
            [&](auto dd) CV_LAMBDA_ALWAYS_INLINE {
              detail::boxFilter<kSD, decltype(dd)::value>(
                  s, dst, ddepth, ksize, anchor, normalize, borderType);
            });
      },
      [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        cv::boxFilter(s, dst, ddepth, ksize, anchor, normalize, borderType);
      });
}

template <typename Src, typename = std::enable_if_t<detail::kIsTypedSrc<Src>>>
CV_ALWAYS_INLINE void blur(const Src& src, OutputArray dst, Size ksize,
                           Point anchor = Point(-1, -1),
                           int borderType = BORDER_DEFAULT) {
  cv::boxFilter(src, dst, -1, ksize, anchor, true, borderType);
}

#define CV_DEFINE_STATIC_MORPH_OP_(NAME, OP)                                   \
  template <typename Src,                                                      \
            typename = std::enable_if_t<detail::kIsTypedSrc<Src>>>             \
  CV_ALWAYS_INLINE void NAME(                                                  \
      const Src& src, OutputArray dst, InputArray kernel,                      \
      Point anchor = Point(-1, -1), int iterations = 1,                        \
      int borderType = BORDER_CONSTANT,                                        \
      const Scalar& borderValue = morphologyDefaultBorderValue()) {            \
    detail::dispatchTypedFilterDepth_<Src, detail::kSupportedFilterDepthMask>( \
        src, detail::FilterDepthSeq{},                                         \
        [&](auto d, InputArray s) CV_LAMBDA_ALWAYS_INLINE {                          \
          detail::morphOp<OP, decltype(d)::value>(                             \
              s, dst, kernel, anchor, iterations, borderType, borderValue);    \
        },                                                                     \
        [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {                                  \
          cv::NAME(s, dst, kernel, anchor, iterations, borderType,             \
                   borderValue);                                               \
        });                                                                    \
  }

CV_DEFINE_STATIC_MORPH_OP_(erode, MORPH_ERODE)
CV_DEFINE_STATIC_MORPH_OP_(dilate, MORPH_DILATE)
#undef CV_DEFINE_STATIC_MORPH_OP_

template <typename Src, typename = std::enable_if_t<detail::kIsTypedSrc<Src>>>
CV_ALWAYS_INLINE void morphologyEx(
    const Src& src, OutputArray dst, int op, InputArray kernel,
    Point anchor = Point(-1, -1), int iterations = 1,
    int borderType = BORDER_CONSTANT,
    const Scalar& borderValue = morphologyDefaultBorderValue()) {
  detail::dispatchTypedFilterDepth_<Src, detail::kSupportedFilterDepthMask>(
      src, detail::FilterDepthSeq{},
      [&](auto d, InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        detail::morphologyEx<decltype(d)::value>(
            s, dst, op, kernel, anchor, iterations, borderType, borderValue);
      },
      [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        cv::morphologyEx(s, dst, op, kernel, anchor, iterations, borderType,
                         borderValue);
      });
}

template <typename Src, typename = std::enable_if_t<detail::kIsTypedSrc<Src>>>
CV_ALWAYS_INLINE void filter2D(const Src& src, OutputArray dst, int ddepth,
                               InputArray kernel, Point anchor = Point(-1, -1),
                               double delta = 0,
                               int borderType = BORDER_DEFAULT) {
  detail::dispatchTypedFilterDepth_<Src, detail::kSupportedFilterDepthMask>(
      src, detail::FilterDepthSeq{},
      [&](auto d, InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        constexpr int kSD = decltype(d)::value;
        detail::dispatchFilterDDepth_<kSD, detail::FilterDDepthMode::kFilter2D>(
            ddepth, "Unsupported ddepth combination in cv::filter2D",
            [&](auto dd) CV_LAMBDA_ALWAYS_INLINE {
              detail::filter2D<kSD, decltype(dd)::value>(
                  s, dst, ddepth, kernel, anchor, delta, borderType);
            });
      },
      [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        cv::filter2D(s, dst, ddepth, kernel, anchor, delta, borderType);
      });
}

template <typename Src, typename = std::enable_if_t<detail::kIsTypedSrc<Src>>>
CV_ALWAYS_INLINE void sepFilter2D(const Src& src, OutputArray dst, int ddepth,
                                  InputArray kernelX, InputArray kernelY,
                                  Point anchor = Point(-1, -1),
                                  double delta = 0,
                                  int borderType = BORDER_DEFAULT) {
  detail::dispatchTypedFilterDepth_<Src, detail::kSupportedFilterDepthMask>(
      src, detail::FilterDepthSeq{},
      [&](auto d, InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        constexpr int kSD = decltype(d)::value;
        detail::dispatchFilterDDepth_<kSD,
                                      detail::FilterDDepthMode::kSepFilter2D>(
            ddepth, "Unsupported ddepth combination in cv::sepFilter2D",
            [&](auto dd) CV_LAMBDA_ALWAYS_INLINE {
              detail::sepFilter2D<kSD, decltype(dd)::value>(
                  s, dst, ddepth, kernelX, kernelY, anchor, delta, borderType);
            });
      },
      [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        cv::sepFilter2D(s, dst, ddepth, kernelX, kernelY, anchor, delta,
                        borderType);
      });
}

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE void resize(const Src& src, OutputArray dst, Size dsize,
                             double fx = 0, double fy = 0,
                             int interpolation = INTER_LINEAR) {
  detail::dispatchResize_(
      src, interpolation, CV_IS_COMPILE_TIME_CONSTANT(interpolation),
      [&](auto d, auto it, InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        detail::resize<decltype(d)::value, decltype(it)::value>(
            s, dst, dsize, fx, fy, interpolation);
      },
      [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        cv::resize(s, dst, dsize, fx, fy, interpolation);
      });
}

#define CV_DEFINE_STATIC_WARP_MATRIX_OP_(NAME)                                \
  template <typename Src,                                                     \
            typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>         \
  CV_ALWAYS_INLINE void NAME(const Src& src, OutputArray dst, InputArray M,   \
                             Size dsize, int flags = INTER_LINEAR,            \
                             int borderMode = BORDER_CONSTANT,                \
                             const Scalar& borderValue = Scalar(),            \
                             AlgorithmHint hint = cv::ALGO_HINT_DEFAULT) {    \
    /* Strip modifier bits (e.g. WARP_INVERSE_MAP) and alias INTER_AREA to */ \
    /* INTER_LINEAR to match imgwarp.cpp before selecting an instantiation.*/ \
    const int raw = flags & INTER_MAX;                                        \
    const int wi = (raw == INTER_AREA) ? INTER_LINEAR : raw;                  \
    detail::dispatchWarp_(                                                    \
        src, wi, CV_IS_COMPILE_TIME_CONSTANT(flags),                          \
        [&](auto st, auto it, InputArray s) CV_LAMBDA_ALWAYS_INLINE {               \
          detail::NAME<decltype(st)::value, decltype(it)::value>(             \
              s, dst, M, dsize, flags, borderMode, borderValue, hint);        \
        },                                                                    \
        [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {                                 \
          cv::NAME(s, dst, M, dsize, flags, borderMode, borderValue, hint);   \
        });                                                                   \
  }

CV_DEFINE_STATIC_WARP_MATRIX_OP_(warpAffine)
CV_DEFINE_STATIC_WARP_MATRIX_OP_(warpPerspective)
#undef CV_DEFINE_STATIC_WARP_MATRIX_OP_

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE void remap(const Src& src, OutputArray dst, InputArray map1,
                            InputArray map2, int interpolation,
                            int borderMode = BORDER_CONSTANT,
                            const Scalar& borderValue = Scalar(),
                            AlgorithmHint hint = cv::ALGO_HINT_DEFAULT) {
  // Strip WARP_RELATIVE_MAP and alias INTER_AREA to INTER_LINEAR to match
  // imgwarp.cpp before selecting an instantiation.
  const int raw = interpolation & ~WARP_RELATIVE_MAP;
  const int ri = (raw == INTER_AREA) ? INTER_LINEAR : raw;
  detail::dispatchWarp_(
      src, ri, CV_IS_COMPILE_TIME_CONSTANT(interpolation),
      [&](auto st, auto it, InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        detail::remap<decltype(st)::value, decltype(it)::value>(
            s, dst, map1, map2, interpolation, borderMode, borderValue, hint);
      },
      [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        cv::remap(s, dst, map1, map2, interpolation, borderMode, borderValue,
                  hint);
      });
}

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE void cvtColor(const Src& src, OutputArray dst, int code,
                               int dstCn = 0,
                               AlgorithmHint hint = cv::ALGO_HINT_DEFAULT) {
  detail::validateInputArray_(src);
  const _InputArray s(detail::unwrapMat_(src));
  // Low byte of kTypeMask holds all 1-channel tags; cvtColorFamily only checks
  // staticCn == 1 vs. > 1 vs. -1, so 3 stands for "guaranteed multi-channel"
  // (pruning cvtColorGray2BGR on BGR/RGB/BGRA conversions).
  constexpr uint64_t kTM = detail::StaticMatTraits<Src>::kTypeMask;
  constexpr int kScn =
      (kTM == 0ULL) ? -1
                    : (((kTM & ~0xFFULL) == 0ULL)
                           ? 1
                           : (((kTM & 0xFFULL) == 0ULL) ? 3 : -1));
  const int fam = static_cast<int>(detail::cvtColorFamily(code, kScn));
  if (CV_IS_COMPILE_TIME_CONSTANT(fam) && fam >= 0 &&
      detail::dispatchSeq(
          fam, detail::CvtFamilySeq{}, [&](auto f) CV_LAMBDA_ALWAYS_INLINE {
            detail::cvtColor<static_cast<detail::CvtFamily>(decltype(f)::value)>(
                s, dst, code, dstCn, hint);
          })) {
    return;
  }
  cv::cvtColor(s, dst, code, dstCn, hint);
}

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE int connectedComponents(const Src& image, OutputArray labels,
                                         int connectivity, int ltype,
                                         int ccltype) {
  const int v =
      static_cast<int>(detail::cclVariant(connectivity, ltype, ccltype));
  return detail::dispatchCcl_(
      image, v, CV_IS_COMPILE_TIME_CONSTANT(v),
      [&](auto vt, InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        return detail::connectedComponents<static_cast<detail::CclVariant>(
            decltype(vt)::value)>(s, labels, connectivity, ltype, ccltype);
      },
      [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        return cv::connectedComponents(s, labels, connectivity, ltype, ccltype);
      });
}

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE int connectedComponents(const Src& image, OutputArray labels,
                                         int connectivity = 8,
                                         int ltype = CV_32S) {
  return cv::connectedComponents(image, labels, connectivity, ltype,
                                 CCL_DEFAULT);
}

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE int connectedComponentsWithStats(
    const Src& image, OutputArray labels, OutputArray stats,
    OutputArray centroids, int connectivity, int ltype, int ccltype) {
  const int v =
      static_cast<int>(detail::cclVariant(connectivity, ltype, ccltype));
  return detail::dispatchCcl_(
      image, v, CV_IS_COMPILE_TIME_CONSTANT(v),
      [&](auto vt, InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        return detail::connectedComponentsWithStats<
            static_cast<detail::CclVariant>(decltype(vt)::value)>(
            s, labels, stats, centroids, connectivity, ltype, ccltype);
      },
      [&](InputArray s) CV_LAMBDA_ALWAYS_INLINE {
        return cv::connectedComponentsWithStats(s, labels, stats, centroids,
                                                connectivity, ltype, ccltype);
      });
}

template <typename Src,
          typename = std::enable_if_t<detail::kIsPrunableSrc<Src>>>
CV_ALWAYS_INLINE int connectedComponentsWithStats(
    const Src& image, OutputArray labels, OutputArray stats,
    OutputArray centroids, int connectivity = 8, int ltype = CV_32S) {
  return cv::connectedComponentsWithStats(image, labels, stats, centroids,
                                          connectivity, ltype, CCL_DEFAULT);
}

}  // namespace cv

#endif  // OPENCV_IMGPROC_STATIC_PRUNING_HPP
#endif  // OPENCV_IMGPROC_HPP
