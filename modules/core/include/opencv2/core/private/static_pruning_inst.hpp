#ifndef OPENCV_CORE_PRIVATE_STATIC_PRUNING_INST_HPP
#define OPENCV_CORE_PRIVATE_STATIC_PRUNING_INST_HPP

// Internal explicit-instantiation macros shared by core/imgproc .cpp and
// .simd.hpp translation units. Kept out of public headers to avoid leaking
// preprocessor macros to OpenCV callers.

#define CV_FOR_EACH_STATIC_DEPTH_(M, A)                                   \
  M(CV_8U, A) M(CV_8S, A) M(CV_16U, A) M(CV_16S, A) M(CV_32S, A)          \
      M(CV_32F, A) M(CV_64F, A) M(CV_16F, A)

// Separate alias because the C preprocessor inhibits recursive self-expansion
// of CV_FOR_EACH_STATIC_DEPTH_ inside CV_FOR_EACH_STATIC_DEPTH_PAIR_.
#define CV_FOR_EACH_STATIC_DEPTH_2_(M, A)                                 \
  M(CV_8U, A) M(CV_8S, A) M(CV_16U, A) M(CV_16S, A) M(CV_32S, A)          \
      M(CV_32F, A) M(CV_64F, A) M(CV_16F, A)

// Invokes M(D, S) for all 9x9 pairs in {-1, CV_8U..CV_16F}.
#define CV_FOR_EACH_STATIC_DEPTH_ROW_(S, M) \
  M(-1, S) CV_FOR_EACH_STATIC_DEPTH_2_(M, S)

#define CV_FOR_EACH_STATIC_DEPTH_PAIR_(M) \
  CV_FOR_EACH_STATIC_DEPTH_ROW_(-1, M)    \
  CV_FOR_EACH_STATIC_DEPTH_(CV_FOR_EACH_STATIC_DEPTH_ROW_, M)

#endif  // OPENCV_CORE_PRIVATE_STATIC_PRUNING_INST_HPP
