#pragma

#include <tuple>
#include <vector>
#include <fstream>
#include <iostream>
#include <tuple>
#include <opencv2/opencv.hpp>




class preProcess{
    private:
    int src_width_;
    int src_height_;
    




    public:
    void preprocess_gpu(Mat& src){};
    void preprocess_cpu(Mat& src){};










};
void warp_affine_bilinear_and_normalize_plane(uint8_t *src, int src_line_size, int src_width,
                                                     int src_height, float *dst, int dst_width,
                                                     int dst_height,
                                                     uint8_t const_value, const Norm &norm,
                                                    cudaStream_t stream);


