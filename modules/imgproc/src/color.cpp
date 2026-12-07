// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html

#include "precomp.hpp"
#include "opencl_kernels_imgproc.hpp"
#include "color.hpp"

namespace cv
{

#ifdef HAVE_OPENCL

template <detail::CvtFamily Family>
static bool ocl_cvtColor( InputArray _src, OutputArray _dst, int code, int dcn )
{
    using F = detail::CvtFamily;
    CV_UNUSED(_src); CV_UNUSED(_dst); CV_UNUSED(code); CV_UNUSED(dcn);
    switch (Family) {
    case F::BGR2BGR_ANY:
    case F::BGR2BGR_MULTI: {
        bool reverse = !(code == COLOR_BGR2BGRA || code == COLOR_BGRA2BGR);
        return oclCvtColorBGR2BGR(_src, _dst, dcn, reverse);
    }
    case F::X5X52BGR:
        return oclCvtColor5x52BGR(_src, _dst, dcn, swapBlue(code) ? 2 : 0, greenBits(code));
    case F::BGR25X5:
        return oclCvtColorBGR25x5(_src, _dst, swapBlue(code) ? 2 : 0, greenBits(code));
    case F::X5X52GRAY:
        return oclCvtColor5x52Gray(_src, _dst, greenBits(code));
    case F::GRAY25X5:
        return oclCvtColorGray25x5(_src, _dst, greenBits(code));
    case F::BGR2GRAY:
        return oclCvtColorBGR2Gray(_src, _dst, swapBlue(code) ? 2 : 0);
    case F::GRAY2BGR:
        return oclCvtColorGray2BGR(_src, _dst, dcn);
    case F::BGR2YUV: {
        int bidx = swapBlue(code) ? 2 : 0;
        if (code == COLOR_BGR2YCrCb || code == COLOR_RGB2YCrCb)
            return oclCvtColorBGR2YCrCb(_src, _dst, bidx);
        return oclCvtColorBGR2YUV(_src, _dst, bidx);
    }
    case F::YUV2BGR: {
        int bidx = swapBlue(code) ? 2 : 0;
        if (code == COLOR_YCrCb2BGR || code == COLOR_YCrCb2RGB)
            return oclCvtcolorYCrCb2BGR(_src, _dst, dcn, bidx);
        return oclCvtColorYUV2BGR(_src, _dst, dcn, bidx);
    }
    case F::YUV420SP2BGR: {
        int uidx = code == COLOR_YUV2RGBA_NV21 || code == COLOR_YUV2RGB_NV21 ||
                   code == COLOR_YUV2BGRA_NV21 || code == COLOR_YUV2BGR_NV21 ? 1 : 0;
        return oclCvtColorTwoPlaneYUV2BGR(_src, _dst, dcn, swapBlue(code) ? 2 : 0, uidx);
    }
    case F::YUV420P2BGR: {
        int uidx = code == COLOR_YUV2BGRA_YV12 || code == COLOR_YUV2BGR_YV12 ||
                   code == COLOR_YUV2RGBA_YV12 || code == COLOR_YUV2RGB_YV12 ? 1 : 0;
        return oclCvtColorThreePlaneYUV2BGR(_src, _dst, dcn, swapBlue(code) ? 2 : 0, uidx);
    }
    case F::YUV420_2GRAY:
        return oclCvtColorYUV2Gray_420(_src, _dst);
    case F::BGR2YUV420P: {
        int uidx = code == COLOR_RGBA2YUV_YV12 || code == COLOR_RGB2YUV_YV12 ||
                   code == COLOR_BGRA2YUV_YV12 || code == COLOR_BGR2YUV_YV12 ? 1 : 0;
        return oclCvtColorBGR2ThreePlaneYUV(_src, _dst, swapBlue(code) ? 2 : 0, uidx);
    }
    case F::YUV422_2BGR: {
        int yidx = (code == COLOR_YUV2RGB_UYVY || code == COLOR_YUV2RGBA_UYVY ||
                    code == COLOR_YUV2BGR_UYVY || code == COLOR_YUV2BGRA_UYVY) ? 1 : 0;
        int uidx = (code == COLOR_YUV2RGB_YVYU || code == COLOR_YUV2RGBA_YVYU ||
                    code == COLOR_YUV2BGR_YVYU || code == COLOR_YUV2BGRA_YVYU) ? 2 : 0;
        uidx = 1 - yidx + uidx;
        return oclCvtColorOnePlaneYUV2BGR(_src, _dst, dcn, swapBlue(code) ? 2 : 0, uidx, yidx);
    }
    case F::BGR2YUV422: {
        int yidx = (code == COLOR_RGB2YUV_UYVY || code == COLOR_RGBA2YUV_UYVY ||
                    code == COLOR_BGR2YUV_UYVY || code == COLOR_BGRA2YUV_UYVY) ? 1 : 0;
        int uidx = (code == COLOR_RGB2YUV_YVYU || code == COLOR_RGBA2YUV_YVYU ||
                    code == COLOR_BGR2YUV_YVYU || code == COLOR_BGRA2YUV_YVYU) ? 2 : 0;
        uidx = 1 - yidx + uidx;
        return oclCvtColorOnePlaneBGR2YUV(_src, _dst, dcn, swapBlue(code) ? 2 : 0, uidx, yidx);
    }
    case F::BGR2XYZ:
        return oclCvtColorBGR2XYZ(_src, _dst, swapBlue(code) ? 2 : 0);
    case F::XYZ2BGR:
        return oclCvtColorXYZ2BGR(_src, _dst, dcn, swapBlue(code) ? 2 : 0);
    case F::BGR2HSV:
        return oclCvtColorBGR2HSV(_src, _dst, swapBlue(code) ? 2 : 0, isFullRangeHSV(code));
    case F::BGR2HLS:
        return oclCvtColorBGR2HLS(_src, _dst, swapBlue(code) ? 2 : 0, isFullRangeHSV(code));
    case F::HSV2BGR:
        return oclCvtColorHSV2BGR(_src, _dst, dcn, swapBlue(code) ? 2 : 0, isFullRangeHSV(code));
    case F::HLS2BGR:
        return oclCvtColorHLS2BGR(_src, _dst, dcn, swapBlue(code) ? 2 : 0, isFullRangeHSV(code));
    case F::RGBA2MRGBA:
        return oclCvtColorRGBA2mRGBA(_src, _dst);
    case F::MRGBA2RGBA:
        return oclCvtColormRGBA2RGBA(_src, _dst);
    case F::BGR2LAB:
        return oclCvtColorBGR2Lab(_src, _dst, swapBlue(code) ? 2 : 0, is_sRGB(code));
    case F::BGR2LUV:
        return oclCvtColorBGR2Luv(_src, _dst, swapBlue(code) ? 2 : 0, is_sRGB(code));
    case F::LAB2BGR:
        return oclCvtColorLab2BGR(_src, _dst, dcn, swapBlue(code) ? 2 : 0, is_sRGB(code));
    case F::LUV2BGR:
        if (CV_MAT_DEPTH(_src.type()) == CV_8U && (code == COLOR_Luv2BGR || code == COLOR_Luv2RGB))
            return false;
        return oclCvtColorLuv2BGR(_src, _dst, dcn, swapBlue(code) ? 2 : 0, is_sRGB(code));
    default:
        return false;
    }
}

#endif


// helper function for dual-plane modes

void cvtColorTwoPlane( InputArray _ysrc, InputArray _uvsrc, OutputArray _dst, int code, AlgorithmHint hint )
{
    // only YUV420 is currently supported
    switch (code)
    {
        case COLOR_YUV2BGR_NV21:  case COLOR_YUV2RGB_NV21:  case COLOR_YUV2BGR_NV12:  case COLOR_YUV2RGB_NV12:
        case COLOR_YUV2BGRA_NV21: case COLOR_YUV2RGBA_NV21: case COLOR_YUV2BGRA_NV12: case COLOR_YUV2RGBA_NV12:
            break;
        default:
            CV_Error( cv::Error::StsBadFlag, "Unknown/unsupported color conversion code" );
            return;
    }

    cvtColorTwoPlaneYUV2BGRpair(_ysrc, _uvsrc, _dst, hint, dstChannels(code), swapBlue(code), uIndex(code));
}


//////////////////////////////////////////////////////////////////////////////////////////
//                                   The main function                                  //
//////////////////////////////////////////////////////////////////////////////////////////

namespace detail {

static void cvtColorPrep_(InputArray _src, int code, int& dcn, AlgorithmHint& hint)
{
    if (hint == cv::ALGO_HINT_DEFAULT)
        hint = cv::getDefaultAlgorithmHint();
    CV_Assert(!_src.empty());
    if (dcn <= 0)
        dcn = dstChannels(code);
}

template <CvtFamily Family>
void cvtColor(InputArray _src, OutputArray _dst, int code, int dcn, AlgorithmHint hint)
{
    CV_INSTRUMENT_REGION();
    cvtColorPrep_(_src, code, dcn, hint);

    CV_OCL_RUN( _src.dims() <= 2 && _dst.isUMat(),
                ocl_cvtColor<Family>(_src, _dst, code, dcn) )

    switch (Family) {
    case CvtFamily::BGR2BGR_ANY:
        if (_src.channels() == 1) cvtColorGray2BGR(_src, _dst, dcn);
        else cvtColorBGR2BGR(_src, _dst, dcn, swapBlue(code));
        break;
    case CvtFamily::BGR2BGR_MULTI:
        cvtColorBGR2BGR(_src, _dst, dcn, swapBlue(code));
        break;
    case CvtFamily::BGR25X5:
        cvtColorBGR25x5(_src, _dst, swapBlue(code), greenBits(code));
        break;
    case CvtFamily::X5X52BGR:
        cvtColor5x52BGR(_src, _dst, dcn, swapBlue(code), greenBits(code));
        break;
    case CvtFamily::BGR2GRAY:
        cvtColorBGR2Gray(_src, _dst, swapBlue(code));
        break;
    case CvtFamily::X5X52GRAY:
        cvtColor5x52Gray(_src, _dst, greenBits(code));
        break;
    case CvtFamily::GRAY2BGR:
        cvtColorGray2BGR(_src, _dst, dcn);
        break;
    case CvtFamily::GRAY25X5:
        cvtColorGray25x5(_src, _dst, greenBits(code));
        break;
    case CvtFamily::BGR2YUV:
        cvtColorBGR2YUV(_src, _dst, hint, swapBlue(code),
                        code == COLOR_BGR2YCrCb || code == COLOR_RGB2YCrCb);
        break;
    case CvtFamily::YUV2BGR:
        cvtColorYUV2BGR(_src, _dst, hint, dcn, swapBlue(code),
                        code == COLOR_YCrCb2BGR || code == COLOR_YCrCb2RGB);
        break;
    case CvtFamily::BGR2XYZ:
        cvtColorBGR2XYZ(_src, _dst, swapBlue(code));
        break;
    case CvtFamily::XYZ2BGR:
        cvtColorXYZ2BGR(_src, _dst, dcn, swapBlue(code));
        break;
    case CvtFamily::BGR2OKLAB:
        cvtColorBGR2Oklab(_src, _dst, swapBlue(code));
        break;
    case CvtFamily::OKLAB2BGR:
        cvtColorOklab2BGR(_src, _dst, dcn, swapBlue(code));
        break;
    case CvtFamily::BGR2HSV:
        cvtColorBGR2HSV(_src, _dst, swapBlue(code), isFullRangeHSV(code));
        break;
    case CvtFamily::BGR2HLS:
        cvtColorBGR2HLS(_src, _dst, swapBlue(code), isFullRangeHSV(code));
        break;
    case CvtFamily::HSV2BGR:
        cvtColorHSV2BGR(_src, _dst, dcn, swapBlue(code), isFullRangeHSV(code));
        break;
    case CvtFamily::HLS2BGR:
        cvtColorHLS2BGR(_src, _dst, dcn, swapBlue(code), isFullRangeHSV(code));
        break;
    case CvtFamily::BGR2LAB:
        cvtColorBGR2Lab(_src, _dst, swapBlue(code), is_sRGB(code));
        break;
    case CvtFamily::BGR2LUV:
        cvtColorBGR2Luv(_src, _dst, swapBlue(code), is_sRGB(code));
        break;
    case CvtFamily::LAB2BGR:
        cvtColorLab2BGR(_src, _dst, dcn, swapBlue(code), is_sRGB(code));
        break;
    case CvtFamily::LUV2BGR:
        cvtColorLuv2BGR(_src, _dst, dcn, swapBlue(code), is_sRGB(code));
        break;
    case CvtFamily::BAYER: {
        Mat src;
        if (_src.getObj() == _dst.getObj()) // inplace processing (#6653)
            _src.copyTo(src);
        else
            src = _src.getMat();
        demosaicing(src, _dst, code, dcn);
        break;
    }
    case CvtFamily::YUV420SP2BGR:
        cvtColorTwoPlaneYUV2BGR(_src, _dst, hint, dcn, swapBlue(code), uIndex(code));
        break;
    case CvtFamily::YUV420P2BGR:
        cvtColorThreePlaneYUV2BGR(_src, _dst, hint, dcn, swapBlue(code), uIndex(code));
        break;
    case CvtFamily::YUV420_2GRAY:
        cvtColorYUV2Gray_420(_src, _dst);
        break;
    case CvtFamily::BGR2YUV420P:
        cvtColorBGR2ThreePlaneYUV(_src, _dst, hint, swapBlue(code), uIndex(code));
        break;
    case CvtFamily::YUV422_2BGR: {
        int ycn = (code == COLOR_YUV2RGB_UYVY || code == COLOR_YUV2BGR_UYVY ||
                   code == COLOR_YUV2RGBA_UYVY || code == COLOR_YUV2BGRA_UYVY) ? 1 : 0;
        cvtColorOnePlaneYUV2BGR(_src, _dst, hint, dcn, swapBlue(code), uIndex(code), ycn);
        break;
    }
    case CvtFamily::BGR2YUV422: {
        int ycn = (code == COLOR_RGB2YUV_UYVY || code == COLOR_BGR2YUV_UYVY ||
                   code == COLOR_RGBA2YUV_UYVY || code == COLOR_BGRA2YUV_UYVY) ? 1 : 0;
        cvtColorOnePlaneBGR2YUV(_src, _dst, hint, swapBlue(code), uIndex(code), ycn);
        break;
    }
    case CvtFamily::YUV422_2GRAY:
        cvtColorYUV2Gray_ch(_src, _dst, code == COLOR_YUV2GRAY_UYVY ? 1 : 0);
        break;
    case CvtFamily::RGBA2MRGBA:
        cvtColorRGBA2mRGBA(_src, _dst);
        break;
    case CvtFamily::MRGBA2RGBA:
        cvtColormRGBA2RGBA(_src, _dst);
        break;
    default:
        break;
    }
}

#define CV_INST_CVTCOLOR_(F) \
    template CV_EXPORTS_TEMPLATE void cvtColor<CvtFamily::F>(InputArray, OutputArray, int, int, AlgorithmHint);
CV_INST_CVTCOLOR_(BGR2BGR_ANY)   CV_INST_CVTCOLOR_(BGR2BGR_MULTI)
CV_INST_CVTCOLOR_(BGR25X5)       CV_INST_CVTCOLOR_(X5X52BGR)
CV_INST_CVTCOLOR_(BGR2GRAY)      CV_INST_CVTCOLOR_(X5X52GRAY)
CV_INST_CVTCOLOR_(GRAY2BGR)      CV_INST_CVTCOLOR_(GRAY25X5)
CV_INST_CVTCOLOR_(BGR2YUV)       CV_INST_CVTCOLOR_(YUV2BGR)
CV_INST_CVTCOLOR_(BGR2XYZ)       CV_INST_CVTCOLOR_(XYZ2BGR)
CV_INST_CVTCOLOR_(BGR2OKLAB)     CV_INST_CVTCOLOR_(OKLAB2BGR)
CV_INST_CVTCOLOR_(BGR2HSV)       CV_INST_CVTCOLOR_(BGR2HLS)
CV_INST_CVTCOLOR_(HSV2BGR)       CV_INST_CVTCOLOR_(HLS2BGR)
CV_INST_CVTCOLOR_(BGR2LAB)       CV_INST_CVTCOLOR_(BGR2LUV)
CV_INST_CVTCOLOR_(LAB2BGR)       CV_INST_CVTCOLOR_(LUV2BGR)
CV_INST_CVTCOLOR_(BAYER)         CV_INST_CVTCOLOR_(YUV420SP2BGR)
CV_INST_CVTCOLOR_(YUV420P2BGR)   CV_INST_CVTCOLOR_(YUV420_2GRAY)
CV_INST_CVTCOLOR_(BGR2YUV420P)   CV_INST_CVTCOLOR_(YUV422_2BGR)
CV_INST_CVTCOLOR_(BGR2YUV422)    CV_INST_CVTCOLOR_(YUV422_2GRAY)
CV_INST_CVTCOLOR_(RGBA2MRGBA)    CV_INST_CVTCOLOR_(MRGBA2RGBA)
#undef CV_INST_CVTCOLOR_

template <int... Is, typename Fn>
static bool dispatchCvtFamily_(int fam, std::integer_sequence<int, Is...>, Fn&& fn)
{
    bool matched = false;
    (void)((fam == Is ? (fn(std::integral_constant<int, Is>{}), matched = true) : false) || ...);
    return matched;
}

} // namespace detail

void cvtColor( InputArray _src, OutputArray _dst, int code, int dcn, AlgorithmHint hint )
{
    const int fam = static_cast<int>(detail::cvtColorFamily(code, -1));
    if (fam >= 0 && detail::dispatchCvtFamily_(
            fam, std::make_integer_sequence<int, static_cast<int>(detail::CvtFamily::Count)>{},
            [&](auto f) {
                detail::cvtColor<static_cast<detail::CvtFamily>(decltype(f)::value)>(_src, _dst, code, dcn, hint);
            })) {
        return;
    }
    CV_Assert(!_src.empty());
    CV_Error( cv::Error::StsBadFlag, "Unknown/unsupported color conversion code" );
}
} //namespace cv
