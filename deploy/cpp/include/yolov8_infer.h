#ifndef YOLOV8_INFER_H
#define YOLOV8_INFER_H

#include <iostream>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include "rknn_api.h"

// YOLOv8检测框结构
struct Detection {
    cv::Rect box;       // 检测框坐标
    float confidence;     // 置信度
    int class_id;         // 类别ID
    std::string class_name; // 类别名称
};

// YOLOv8推理类
class YOLOv8Infer {
public:
    YOLOv8Infer();
    ~YOLOv8Infer();

    // 初始化RKNN模型
    bool init(const std::string& model_path);
    
    // 推理（输入图片，输出检测框）
    bool infer(const cv::Mat& image, std::vector<Detection>& detections);
    
    // 销毁RKNN运行时
    void destroy();

private:
    // RKNN上下文
    rknn_context ctx;
    rknn_input_output_num io_num;
    rknn_tensor_attr* input_attrs;
    rknn_tensor_attr* output_attrs;
    
    // 模型参数
    int input_width;
    int input_height;
    int num_classes;
    float conf_threshold;   // 置信度阈值
    float nms_threshold;    // NMS阈值
    
    // 类别名称（COCO 80类）
    std::vector<std::string> class_names;
    
    // 预处理（resize + normalize）
    cv::Mat preprocess(const cv::Mat& image);
    
    // 后处理（解析输出 + NMS）
    void postprocess(float* output, int output_size, 
                   const cv::Size& original_size,
                   std::vector<Detection>& detections);
    
    // 非极大值抑制（NMS）
    void nms(std::vector<Detection>& detections, float nms_thresh);
    
    // 加载类别名称
    bool load_class_names();
};

#endif // YOLOV8_INFER_H
