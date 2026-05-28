#include "yolov8_infer.h"
#include <fstream>
#include <sstream>
#include <cmath>
#include <algorithm>

// 构造函数
YOLOv8Infer::YOLOv8Infer() {
    ctx = nullptr;
    input_width = 640;
    input_height = 640;
    num_classes = 80;  // COCO 80类
    conf_threshold = 0.25f;
    nms_threshold = 0.45f;
    
    // 加载类别名称
    load_class_names();
}

// 析构函数
YOLOv8Infer::~YOLOv8Infer() {
    destroy();
}

// 初始化RKNN模型
bool YOLOv8Infer::init(const std::string& model_path) {
    int ret;
    
    // 创建RKNN上下文
    ret = rknn_create_context(&ctx);
    if (ret < 0) {
        std::cerr << "rknn_create_context failed: " << ret << std::endl;
        return false;
    }
    
    // 加载RKNN模型
    std::ifstream file(model_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "Failed to open model: " << model_path << std::endl;
        return false;
    }
    
    size_t model_size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    char* model_data = new char[model_size];
    file.read(model_data, model_size);
    file.close();
    
    ret = rknn_load_model(ctx, (unsigned char*)model_data, model_size);
    delete[] model_data;
    
    if (ret < 0) {
        std::cerr << "rknn_load_model failed: " << ret << std::endl;
        return false;
    }
    
    // 查询输入输出tensor数量
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret < 0) {
        std::cerr << "rknn_query IN_OUT_NUM failed: " << ret << std::endl;
        return false;
    }
    
    std::cout << "Input num: " << io_num.n_input << ", Output num: " << io_num.n_output << std::endl;
    
    // 查询输入tensor属性
    input_attrs = new rknn_tensor_attr[io_num.n_input];
    for (int i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &input_attrs[i], sizeof(rknn_tensor_attr));
        if (ret < 0) {
            std::cerr << "rknn_query INPUT_ATTR failed: " << ret << std::endl;
            return false;
        }
        std::cout << "Input " << i << ": " << input_attrs[i].name 
                  << ", shape=" << input_attrs[i].dims[0] << "x" 
                  << input_attrs[i].dims[1] << "x" << input_attrs[i].dims[2] 
                  << "x" << input_attrs[i].dims[3] << std::endl;
        
        input_width = input_attrs[i].dims[2];
        input_height = input_attrs[i].dims[3];
    }
    
    // 查询输出tensor属性
    output_attrs = new rknn_tensor_attr[io_num.n_output];
    for (int i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr));
        if (ret < 0) {
            std::cerr << "rknn_query OUTPUT_ATTR failed: " << ret << std::endl;
            return false;
        }
        std::cout << "Output " << i << ": " << output_attrs[i].name 
                  << ", size=" << output_attrs[i].n_elems << std::endl;
    }
    
    std::cout << "✅ RKNN model initialized successfully!" << std::endl;
    return true;
}

// 推理
bool YOLOv8Infer::infer(const cv::Mat& image, std::vector<Detection>& detections) {
    if (ctx == nullptr) {
        std::cerr << "RKNN context not initialized!" << std::endl;
        return false;
    }
    
    // 1. 预处理
    cv::Mat input_blob = preprocess(image);
    
    // 2. 设置输入
    rknn_input inputs[1];
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].buf = input_blob.data;
    inputs[0].size = input_width * input_height * 3;
    
    int ret = rknn_inputs_set(ctx, 1, inputs);
    if (ret < 0) {
        std::cerr << "rknn_inputs_set failed: " << ret << std::endl;
        return false;
    }
    
    // 3. 运行推理
    ret = rknn_run(ctx, nullptr);
    if (ret < 0) {
        std::cerr << "rknn_run failed: " << ret << std::endl;
        return false;
    }
    
    // 4. 获取输出
    rknn_output outputs[io_num.n_output];
    for (int i = 0; i < io_num.n_output; i++) {
        outputs[i].index = i;
        outputs[i].want_float = 1;  // 需要浮点输出
        outputs[i].is_prealloc = 0;
    }
    
    ret = rknn_outputs_get(ctx, io_num.n_output, outputs, nullptr);
    if (ret < 0) {
        std::cerr << "rknn_outputs_get failed: " << ret << std::endl;
        return false;
    }
    
    // 5. 后处理
    int output_size = output_attrs[0].n_elems;
    float* output_data = (float*)outputs[0].buf;
    
    postprocess(output_data, output_size, image.size(), detections);
    
    // 6. 释放输出
    rknn_outputs_release(ctx, io_num.n_output, outputs);
    
    return true;
}

// 预处理（resize + normalize）
cv::Mat YOLOv8Infer::preprocess(const cv::Mat& image) {
    // Resize到模型输入尺寸
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(input_width, input_height));
    
    // BGR → RGB
    cv::Mat rgb;
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    
    // Normalize到[0, 1]
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);
    
    // HWC → NCHW (RKNN需要NHWC，但OpenCV是HWC)
    cv::Mat blob;
    cv::dnn::blobFromImage(rgb, blob, 1.0, cv::Size(), cv::Scalar(), false, false);
    
    return blob;
}

// 后处理（解析输出 + NMS）
void YOLOv8Infer::postprocess(float* output, int output_size, 
                                const cv::Size& original_size,
                                std::vector<Detection>& detections) {
    detections.clear();
    
    // YOLOv8输出格式: [1, 84, 8400] (84 = 4 bbox + 80 classes)
    int num_boxes = output_size / (4 + num_classes);  // 8400
    
    for (int i = 0; i < num_boxes; i++) {
        float* box_ptr = output + i * (4 + num_classes);
        
        // 解析bbox (cx, cy, w, h)
        float cx = box_ptr[0];
        float cy = box_ptr[1];
        float w = box_ptr[2];
        float h = box_ptr[3];
        
        // 解析类别置信度
        float* class_scores = box_ptr + 4;
        int class_id = 0;
        float max_score = class_scores[0];
        
        for (int j = 1; j < num_classes; j++) {
            if (class_scores[j] > max_score) {
                max_score = class_scores[j];
                class_id = j;
            }
        }
        
        // 置信度过滤
        if (max_score < conf_threshold) {
            continue;
        }
        
        // 还原到原图坐标
        float scale_x = (float)original_size.width / input_width;
        float scale_y = (float)original_size.height / input_height;
        
        int x = (int)((cx - w / 2) * scale_x);
        int y = (int)((cy - h / 2) * scale_y);
        int width = (int)(w * scale_x);
        int height = (int)(h * scale_y);
        
        x = std::max(0, std::min(x, original_size.width - 1));
        y = std::max(0, std::min(y, original_size.height - 1));
        width = std::min(width, original_size.width - x);
        height = std::min(height, original_size.height - y);
        
        detections.push_back({
            cv::Rect(x, y, width, height),
            max_score,
            class_id,
            class_names[class_id]
        });
    }
    
    // NMS
    nms(detections, nms_threshold);
}

// 非极大值抑制（NMS）
void YOLOv8Infer::nms(std::vector<Detection>& detections, float nms_thresh) {
    // 按置信度降序排序
    std::sort(detections.begin(), detections.end(), 
              [](const Detection& a, const Detection& b) {
                  return a.confidence > b.confidence;
              });
    
    std::vector<bool> keep(detections.size(), true);
    
    for (size_t i = 0; i < detections.size(); i++) {
        if (!keep[i]) continue;
        
        for (size_t j = i + 1; j < detections.size(); j++) {
            if (!keep[j]) continue;
            
            // 计算IoU
            float iou = compute_iou(detections[i].box, detections[j].box);
            if (iou > nms_thresh) {
                keep[j] = false;
            }
        }
    }
    
    // 保留未被抑制的检测框
    std::vector<Detection> filtered;
    for (size_t i = 0; i < detections.size(); i++) {
        if (keep[i]) {
            filtered.push_back(detections[i]);
        }
    }
    
    detections = filtered;
}

// 计算IoU
float YOLOv8Infer::compute_iou(const cv::Rect& a, const cv::Rect& b) {
    cv::Rect intersection = a & b;
    if (intersection.area() == 0) {
        return 0.0f;
    }
    
    float union_area = a.area() + b.area() - intersection.area();
    return (float)intersection.area() / union_area;
}

// 加载类别名称
bool YOLOv8Infer::load_class_names() {
    // COCO 80类
    class_names = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
        "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
        "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };
    
    return true;
}

// 销毁RKNN运行时
void YOLOv8Infer::destroy() {
    if (ctx != nullptr) {
        rknn_destroy(ctx);
        ctx = nullptr;
    }
    
    if (input_attrs != nullptr) {
        delete[] input_attrs;
        input_attrs = nullptr;
    }
    
    if (output_attrs != nullptr) {
        delete[] output_attrs;
        output_attrs = nullptr;
    }
    
    std::cout << "✅ RKNN context destroyed!" << std::endl;
}
