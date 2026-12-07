/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#ifndef OPENCV_IMGPROC_FILTER_HPP
#define OPENCV_IMGPROC_FILTER_HPP

#include <opencv2/core.hpp>
#include <vector>

namespace cv
{


#ifdef HAVE_OPENCL
bool ocl_sepFilter2D(
        InputArray _src, OutputArray _dst, int ddepth,
        InputArray _kernelX, InputArray _kernelY, Point anchor,
        double delta, int borderType
);

bool ocl_sepFilter2D_BitExact(
        InputArray _src, OutputArray _dst, int ddepth,
        const Size& ksize,
        const uint16_t *fkx, const uint16_t *fky,
        Point anchor,
        double delta, int borderType,
        int shift_bits
);
#endif

void preprocess2DKernel(const Mat& kernel, std::vector<Point>& coords, std::vector<uchar>& coeffs);

template <typename ST, typename DT>
static inline void convertFilterKernelRows_(const Mat& src, Mat& dst, int ddepth, double alpha)
{
    const int cn = src.channels(), cols_cn = src.cols * cn;
    dst.create(src.rows, src.cols, CV_MAKETYPE(ddepth, cn));
    for (int r = 0; r < src.rows; ++r)
    {
        const ST* s = src.ptr<ST>(r);
        DT* dptr = dst.ptr<DT>(r);
        for (int x = 0; x < cols_cn; ++x)
        {
            if constexpr (std::is_same_v<ST, hfloat> || std::is_same_v<ST, bfloat> ||
                          std::is_same_v<ST, fp8_t> || std::is_same_v<ST, fp8a_t>)
                dptr[x] = saturate_cast<DT>(float(s[x]) * alpha);
            else if constexpr (std::is_same_v<ST, bool>)
                dptr[x] = saturate_cast<DT>((s[x] ? 1.0 : 0.0) * alpha);
            else
                dptr[x] = saturate_cast<DT>(s[x] * alpha);
        }
    }
}

template <typename DT>
static inline void convertFilterKernel_(const Mat& src, Mat& dst, int ddepth, double alpha = 1.0)
{
    switch (src.depth())
    {
    case CV_8U:          convertFilterKernelRows_<uchar, DT>(src, dst, ddepth, alpha); break;
    case CV_8S:          convertFilterKernelRows_<schar, DT>(src, dst, ddepth, alpha); break;
    case CV_16U:         convertFilterKernelRows_<ushort, DT>(src, dst, ddepth, alpha); break;
    case CV_16S:         convertFilterKernelRows_<short, DT>(src, dst, ddepth, alpha); break;
    case CV_32S:         convertFilterKernelRows_<int, DT>(src, dst, ddepth, alpha); break;
    case CV_32U:         convertFilterKernelRows_<unsigned, DT>(src, dst, ddepth, alpha); break;
    case CV_32F:         convertFilterKernelRows_<float, DT>(src, dst, ddepth, alpha); break;
    case CV_64F:         convertFilterKernelRows_<double, DT>(src, dst, ddepth, alpha); break;
    case CV_64U:         convertFilterKernelRows_<uint64_t, DT>(src, dst, ddepth, alpha); break;
    case CV_64S:         convertFilterKernelRows_<int64_t, DT>(src, dst, ddepth, alpha); break;
    case CV_16F:         convertFilterKernelRows_<hfloat, DT>(src, dst, ddepth, alpha); break;
    case CV_16BF:        convertFilterKernelRows_<bfloat, DT>(src, dst, ddepth, alpha); break;
    case CV_8F_E4M3FN:   convertFilterKernelRows_<fp8_t, DT>(src, dst, ddepth, alpha); break;
    case CV_8F_E4M3FNUZ: convertFilterKernelRows_<fp8a_t, DT>(src, dst, ddepth, alpha); break;
    case CV_Bool:        convertFilterKernelRows_<bool, DT>(src, dst, ddepth, alpha); break;
    default:
        CV_Error(cv::Error::StsUnsupportedFormat, "Unsupported filter kernel depth");
        break;
    }
}

static inline void convertFilterKernelByDepth_(const Mat& src, Mat& dst, int ddepth, double alpha = 1.0)
{
    if (ddepth == CV_32F) convertFilterKernel_<float>(src, dst, CV_32F, alpha);
    else if (ddepth == CV_64F) convertFilterKernel_<double>(src, dst, CV_64F, alpha);
    else if (ddepth == CV_32S) convertFilterKernel_<int>(src, dst, CV_32S, alpha);
    else CV_Error(cv::Error::StsUnsupportedFormat, "Unsupported filter kernel target depth");
}

}  // namespace

#endif

/* End of file. */
