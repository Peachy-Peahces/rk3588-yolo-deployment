#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include "yolov8_infer.h"
#include "utils.h"

// 绘制检测框
void draw_detections(cv::Mat& image, const std::vector<Detection>& detections) {
    for (const auto& det : detections) {
        // 绘制bbox
        cv::rectangle(image, det.box, cv::Scalar(0, 255, 0), 2);
        
        // 绘制标签
        std::string label = det.class_name + " " + 
                          std::to_string(int(det.confidence * 100)) + "%";
        
        int base_line;
        cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 
                                              0.5, 2, &base_line);
        
        cv::rectangle(image, 
                    cv::Point(det.box.x, det.box.y - label_size.height - 10),
                    cv::Point(det.box.x + label_size.width, det.box.y),
                    cv::Scalar(0, 255, 0), -1);
        
        cv::putText(image, label, 
                   cv::Point(det.box.x, det.box.y - 5),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, 
                   cv::Scalar(255, 255, 255), 2);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <model_path> <image_path> [output_path]" << std::endl;
        std::cerr << "Example: ./" << argv[0] << " ../models/yolov8n_rk3588_int8.rknn ../test_images/test.jpg ../results/result.jpg" << std::endl;
        return -1;
    }
    
    std::string model_path = argv[1];
    std::string image_path = argv[2];
    std::string output_path = (argc > 3) ? argv[3] : "../results/result.jpg";
    
    std::cout << "=== YOLOv8 RK3588 NPU Inference ===" << std::endl;
    std::cout << "Model: " << model_path << std::endl;
    std::cout << "Input: " << image_path << std::endl;
    
    // 1. 初始化YOLOv8推理引擎
    YOLOv8Infer yolov8;
    if (!yolov8.init(model_path)) {
        std::cerr << "Failed to initialize YOLOv8 model!" << std::endl;
        return -1;
    }
    
    // 2. 读取输入图片
    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "Failed to read image: " << image_path << std::endl;
        return -1;
    }
    
    std::cout << "Image size: " << image.cols << "x" << image.rows << std::endl;
    
    // 3. 推理（多次推理取平均时间）
    std::vector<Detection> detections;
    int warmup_runs = 5;
    int benchmark_runs = 100;
    
    std::cout << "\nWarmup (" << warmup_runs << " runs)..." << std::endl;
    for (int i = 0; i < warmup_runs; i++) {
        yolov8.infer(image, detections);
    }
    
    std::cout << "Benchmark (" << benchmark_runs << " runs)..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < benchmark_runs; i++) {
        yolov8.infer(image, detections);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    float avg_latency = (float)duration.count() / benchmark_runs;
    float fps = 1000.0f / avg_latency;
    
    std::cout << "\n=== Performance Results ===" << std::endl;
    std::cout << "Average latency: " << avg_latency << " ms" << std::endl;
    std::cout << "FPS: " << fps << std::endl;
    std::cout << "Detections: " << detections.size() << std::endl;
    
    // 4. 绘制检测结果
    cv::Mat result_image = image.clone();
    draw_detections(result_image, detections);
    
    // 5. 保存结果
    cv::imwrite(output_path, result_image);
    std::cout << "\nResult saved to: " << output_path << std::endl;
    
    // 6. 打印检测框信息
    std::cout << "\n=== Detections ===" << std::endl;
    for (size_t i = 0; i < detections.size(); i++) {
        const auto& det = detections[i];
        std::cout << i + 1 << ". " << det.class_name 
                  << " (" << int(det.confidence * 100) << "%)"
                  << " [x=" << det.box.x << ", y=" << det.box.y 
                  << ", w=" << det.box.width << ", h=" << det.box.height << "]" << std::endl;
    }
    
    // 7. 销毁模型
    yolov8.destroy();
    
    std::cout << "\n=== Done! ===" << std::endl;
    
    return 0;
}
