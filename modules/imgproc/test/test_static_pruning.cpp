// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {

template <typename MatT>
MatT makeDeterministicImage(int rows, int cols, uchar offset = 7)
{
    MatT img(rows, cols);
    Mat raw = img;
    for (int r = 0; r < rows; ++r)
    {
        uchar* rowPtr = raw.ptr<uchar>(r);
        for (size_t b = 0; b < cols * raw.elemSize(); ++b)
            rowPtr[b] = static_cast<uchar>((r * 37 + b * 13 + offset) & 0x7F);
    }
    return img;
}

void expectMatsBitEqual(const Mat& actual, const Mat& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    ASSERT_EQ(actual.type(), expected.type());
    EXPECT_EQ(cv::norm(actual, expected, NORM_INF), 0.0);
}

TEST(Imgproc_StaticPruning, TypedMatCoreOps)
{
    // Compile-time typed cv::Mat_<T> arguments automatically dispatch to the
    // narrow cv::detail:: specializations without changing call-site syntax.
    const Mat1b a = makeDeterministicImage<Mat1b>(24, 32, 5);
    const Mat1b b = makeDeterministicImage<Mat1b>(24, 32, 29);
    const Mat aDyn = a;
    const Mat bDyn = b;

    Mat1b copied;
    Mat copiedRef;
    a.copyTo(copied);
    aDyn.copyTo(copiedRef);
    expectMatsBitEqual(copied, copiedRef);

    Mat1f converted;
    Mat convertedRef;
    a.convertTo(converted, CV_32F, 0.5, 1.0);
    aDyn.convertTo(convertedRef, CV_32F, 0.5, 1.0);
    expectMatsBitEqual(converted, convertedRef);

    Mat1b scaled;
    Mat scaledRef;
    cv::convertScaleAbs(converted, scaled, 2.0, -0.5);
    cv::convertScaleAbs(convertedRef, scaledRef, 2.0, -0.5);
    expectMatsBitEqual(scaled, scaledRef);

    Mat1b out;
    Mat ref;
    cv::add(a, b, out);
    cv::add(aDyn, bDyn, ref);
    expectMatsBitEqual(out, ref);

    cv::subtract(a, b, out);
    cv::subtract(aDyn, bDyn, ref);
    expectMatsBitEqual(out, ref);

    cv::multiply(a, b, out, 0.25);
    cv::multiply(aDyn, bDyn, ref, 0.25);
    expectMatsBitEqual(out, ref);

    cv::addWeighted(a, 0.6, b, 0.4, 2.0, out);
    cv::addWeighted(aDyn, 0.6, bDyn, 0.4, 2.0, ref);
    expectMatsBitEqual(out, ref);

    cv::absdiff(a, b, out);
    cv::absdiff(aDyn, bDyn, ref);
    expectMatsBitEqual(out, ref);

    cv::compare(a, b, out, CMP_GT);
    cv::compare(aDyn, bDyn, ref, CMP_GT);
    expectMatsBitEqual(out, ref);

    cv::bitwise_and(a, b, out);
    cv::bitwise_and(aDyn, bDyn, ref);
    expectMatsBitEqual(out, ref);

    Mat1f reduced;
    Mat reducedRef;
    cv::reduce(a, reduced, 0, REDUCE_SUM, CV_32F);
    cv::reduce(aDyn, reducedRef, 0, REDUCE_SUM, CV_32F);
    expectMatsBitEqual(reduced, reducedRef);

    EXPECT_DOUBLE_EQ(cv::norm(a, NORM_L2), cv::norm(aDyn, NORM_L2));
    EXPECT_DOUBLE_EQ(cv::norm(a, b, NORM_L1), cv::norm(aDyn, bDyn, NORM_L1));
}

TEST(Imgproc_StaticPruning, TypedMatImgprocOps)
{
    const Mat3b src = makeDeterministicImage<Mat3b>(24, 32);
    const Mat srcDyn = src;

    // Static matrix type paired with compile-time interpolation flags.
    Mat3b resizedLinear, resizedCubic, resizedArea;
    Mat refLinear, refCubic, refArea;
    cv::resize(src, resizedLinear, Size(20, 15), 0, 0, INTER_LINEAR);
    cv::resize(srcDyn, refLinear, Size(20, 15), 0, 0, INTER_LINEAR);
    expectMatsBitEqual(resizedLinear, refLinear);

    cv::resize(src, resizedCubic, Size(20, 15), 0, 0, INTER_CUBIC);
    cv::resize(srcDyn, refCubic, Size(20, 15), 0, 0, INTER_CUBIC);
    expectMatsBitEqual(resizedCubic, refCubic);

    cv::resize(src, resizedArea, Size(16, 12), 0, 0, INTER_AREA);
    cv::resize(srcDyn, refArea, Size(16, 12), 0, 0, INTER_AREA);
    expectMatsBitEqual(resizedArea, refArea);

    const Matx23f affineM(0.9f, -0.1f, 2.0f, 0.1f, 0.85f, -1.0f);
    const Matx33f perspM(1.0f, 0.02f, 1.0f, -0.01f, 0.98f, 0.5f, 0.0002f, 0.0001f, 1.0f);
    Mat3b warped;
    Mat warpedRef;
    cv::warpAffine(src, warped, affineM, Size(28, 20), INTER_LINEAR);
    cv::warpAffine(srcDyn, warpedRef, affineM, Size(28, 20), INTER_LINEAR);
    expectMatsBitEqual(warped, warpedRef);

    cv::warpPerspective(src, warped, perspM, Size(28, 20), INTER_CUBIC);
    cv::warpPerspective(srcDyn, warpedRef, perspM, Size(28, 20), INTER_CUBIC);
    expectMatsBitEqual(warped, warpedRef);

    Mat1f mapX(12, 16), mapY(12, 16);
    for (int r = 0; r < mapX.rows; ++r)
        for (int c = 0; c < mapX.cols; ++c)
        {
            mapX(r, c) = c * 1.5f + 0.25f;
            mapY(r, c) = r * 1.5f + 0.5f;
        }
    Mat3b remapped;
    Mat remappedRef;
    cv::remap(src, remapped, mapX, mapY, INTER_LINEAR);
    cv::remap(srcDyn, remappedRef, mapX, mapY, INTER_LINEAR);
    expectMatsBitEqual(remapped, remappedRef);

    // Compile-time color conversion code selects only the matching conversion family.
    Mat1b gray;
    Mat grayRef;
    cv::cvtColor(src, gray, COLOR_BGR2GRAY);
    cv::cvtColor(srcDyn, grayRef, COLOR_BGR2GRAY);
    expectMatsBitEqual(gray, grayRef);

    // Filtering and morphology with typed source matrices.
    Mat3b filtered;
    Mat filteredRef;
    cv::GaussianBlur(src, filtered, Size(3, 3), 0.8);
    cv::GaussianBlur(srcDyn, filteredRef, Size(3, 3), 0.8);
    expectMatsBitEqual(filtered, filteredRef);

    cv::boxFilter(src, filtered, -1, Size(3, 3));
    cv::boxFilter(srcDyn, filteredRef, -1, Size(3, 3));
    expectMatsBitEqual(filtered, filteredRef);

    const Mat1f kernel2d(Matx33f(0.f, -0.25f, 0.f, -0.25f, 2.f, -0.25f, 0.f, -0.25f, 0.f));
    cv::filter2D(src, filtered, -1, kernel2d);
    cv::filter2D(srcDyn, filteredRef, -1, kernel2d);
    expectMatsBitEqual(filtered, filteredRef);

    const Mat1f kernel1d(Matx<float, 1, 3>(0.25f, 0.5f, 0.25f));
    cv::sepFilter2D(src, filtered, -1, kernel1d, kernel1d);
    cv::sepFilter2D(srcDyn, filteredRef, -1, kernel1d, kernel1d);
    expectMatsBitEqual(filtered, filteredRef);

    const Mat morphKernel = cv::getStructuringElement(MORPH_RECT, Size(3, 3));
    cv::erode(src, filtered, morphKernel);
    cv::erode(srcDyn, filteredRef, morphKernel);
    expectMatsBitEqual(filtered, filteredRef);

    cv::dilate(src, filtered, morphKernel);
    cv::dilate(srcDyn, filteredRef, morphKernel);
    expectMatsBitEqual(filtered, filteredRef);

    cv::morphologyEx(src, filtered, MORPH_OPEN, morphKernel);
    cv::morphologyEx(srcDyn, filteredRef, MORPH_OPEN, morphKernel);
    expectMatsBitEqual(filtered, filteredRef);

    // Connected components with compile-time connectivity, label depth, and algorithm.
    Mat1b binary;
    cv::compare(gray, 64, binary, CMP_GT);
    Mat1i labels;
    Mat labelsRef;
    const int nLabels = cv::connectedComponents(binary, labels, 8, CV_32S, CCL_DEFAULT);
    const int nLabelsRef = cv::connectedComponents(Mat(binary), labelsRef, 8, CV_32S, CCL_DEFAULT);
    EXPECT_EQ(nLabels, nLabelsRef);
    expectMatsBitEqual(labels, labelsRef);
}

TEST(Imgproc_StaticPruning, InputArrayTypeList)
{
    // Wrap runtime-typed cv::Mat inputs in cv::InputArray_<Types...> to restrict
    // instantiation to the exhaustive set of formats permitted at a call site.
    using AllowedTypes = cv::InputArray_<CV_8UC1, CV_8UC3, CV_32FC3>;

    const Mat gray = makeDeterministicImage<Mat1b>(24, 32);
    const Mat bgr = makeDeterministicImage<Mat3b>(24, 32);
    const Mat bgr32f = makeDeterministicImage<Mat3f>(24, 32);

    for (const Mat& src : {gray, bgr, bgr32f})
    {
        Mat resized, resizedRef;
        cv::resize(AllowedTypes(src), resized, Size(16, 12), 0, 0, INTER_LINEAR);
        cv::resize(src, resizedRef, Size(16, 12), 0, 0, INTER_LINEAR);
        expectMatsBitEqual(resized, resizedRef);

        Mat blurred, blurredRef;
        cv::GaussianBlur(AllowedTypes(src), blurred, Size(3, 3), 0.8);
        cv::GaussianBlur(src, blurredRef, Size(3, 3), 0.8);
        expectMatsBitEqual(blurred, blurredRef);

        Mat converted, convertedRef;
        AllowedTypes(src).convertTo(converted, CV_32F);
        src.convertTo(convertedRef, CV_32F);
        expectMatsBitEqual(converted, convertedRef);

        EXPECT_DOUBLE_EQ(cv::norm(AllowedTypes(src), NORM_L2), cv::norm(src, NORM_L2));
    }

    // Writing into a pre-allocated ROI updates the backing buffer in-place.
    Mat canvas = Mat::zeros(20, 24, CV_8UC3);
    const uchar* origData = canvas.data;
    Mat roi = canvas(Rect(2, 3, 16, 12));
    cv::resize(cv::InputArray_<CV_8UC1, CV_8UC3>(bgr), roi, Size(16, 12));
    EXPECT_EQ(canvas.data, origData);
    Mat roiRef;
    cv::resize(bgr, roiRef, Size(16, 12));
    expectMatsBitEqual(roi, roiRef);

    // Runtime types absent from cv::InputArray_<...> throw StsUnsupportedFormat.
    const Mat bgra = makeDeterministicImage<Mat4b>(8, 8);
    Mat dst;
    try
    {
        cv::resize(cv::InputArray_<CV_8UC1, CV_32FC3>(bgra), dst, Size(4, 4));
        FAIL() << "Expected cv::Exception for unlisted cv::InputArray_ type";
    }
    catch (const cv::Exception& e)
    {
        EXPECT_EQ(e.code, Error::StsUnsupportedFormat);
    }
}

}} // namespace opencv_test
