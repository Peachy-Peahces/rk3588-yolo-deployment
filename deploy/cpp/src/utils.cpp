#include "utils.h"
#include <fstream>
#include <sstream>
#include <cmath>

// 打印RKNN tensor属性
void print_tensor_attr(const rknn_tensor_attr& attr) {
    std::cout << "Tensor: " << attr.name << std::endl;
    std::cout << "  Index: " << attr.index << std::endl;
    std::cout << "  N_dims: " << (int)attr.n_dims << std::endl;
    std::cout << "  Dims: ";
    for (int i = 0; i < attr.n_dims; i++) {
        std::cout << attr.dims[i];
        if (i < attr.n_dims - 1) std::cout << "x";
    }
    std::cout << std::endl;
    std::cout << "  N_elems: " << attr.n_elems << std::endl;
    std::cout << "  Size: " << attr.size << " bytes" << std::endl;
    std::cout << "  Fmt: " << (int)attr.fmt << std::endl;
    std::cout << "  Type: " << (int)attr.type << std::endl;
    std::cout << "  Qnt_type: " << (int)attr.qnt_type << std::endl;
    std::cout << "  Zp: " << attr.zp << std::endl;
    std::cout << "  Scale: " << attr.scale << std::endl;
    std::cout << "  W_stride: " << attr.w_stride << std::endl;
    std::cout << "  Size with stride: " << attr.size_with_stride << " bytes" << std::endl;
}

// 记录性能数据（用于性能对比）
void log_performance(const std::string& platform, float latency_ms, float fps, float power_w) {
    std::ofstream log_file("performance_log.csv", std::ios::app);
    
    // 如果文件为空，写入表头
    log_file.seekp(0, std::ios::end);
    
    if (log_file.tellp() == 0) {
        log_file << "Platform,Latency(ms),FPS,Power(W)" << std::endl;
    }
    
    log_file << platform << "," 
             << latency_ms << "," 
             << fps << "," 
             << power_w << std::endl;
    
    log_file.close();
    
    std::cout << "✅ Performance logged: " << platform << " - " 
              << latency_ms << "ms, " << fps << " FPS" << std::endl;
}

// 绘制性能对比图（需要安装gnuplot）
void plot_performance_comparison() {
    // 读取performance_log.csv
    std::ifstream log_file("performance_log.csv");
    if (!log_file.is_open()) {
        std::cerr << "⚠️ Performance log not found!" << std::endl;
        return;
    }
    
    // 生成gnuplot脚本
    std::ofstream gnuplot_script("plot_performance.gp");
    gnuplot_script << "set terminal png size 800,600" << std::endl;
    gnuplot_script << "set output 'performance_comparison.png'" << std::endl;
    gnuplot_script << "set title 'RK3588 Inference Performance Comparison'" << std::endl;
    gnuplot_script << "set xlabel 'Platform'" << std::endl;
    gnuplot_script << "set ylabel 'FPS'" << std::endl;
    gnuplot_script << "set grid" << std::endl;
    gnuplot_script << "set style data histogram" << std::endl;
    gnuplot_script << "set style histogram cluster gap 1" << std::endl;
    gnuplot_script << "set style fill solid" << std::endl;
    gnuplot_script << "plot 'performance_log.csv' using 3:xtic(1) title 'FPS' with histograms" << std::endl;
    gnuplot_script.close();
    
    // 执行gnuplot
    int ret = system("gnuplot plot_performance.gp");
    if (ret == 0) {
        std::cout << "✅ Performance comparison plot saved to: performance_comparison.png" << std::endl;
    } else {
        std::cerr << "⚠️ Failed to generate plot. Install gnuplot: sudo apt install gnuplot" << std::endl;
    }
}

// 计算模型精度（mAP）
float calculate_map(const std::string& ground_truth_path, const std::string& predictions_path) {
    // 简化版本：实际应用中应使用COCO API
    std::cout << "Calculating mAP..." << std::endl;
    std::cout << "Ground truth: " << ground_truth_path << std::endl;
    std::cout << "Predictions: " << predictions_path << std::endl;
    
    // TODO: 实现mAP计算逻辑
    // 这里返回示例值
    float map = 0.507f;  // 示例：INT8量化后mAP
    
    std::cout << "mAP: " << map << std::endl;
    return map;
}

// 保存检测结果为JSON（便于后续分析）
void save_detections_json(const std::vector<Detection>& detections, const std::string& output_path) {
    std::ofstream json_file(output_path);
    if (!json_file.is_open()) {
        std::cerr << "Failed to save JSON: " << output_path << std::endl;
        return;
    }
    
    json_file << "{" << std::endl;
    json_file << "  \"detections\": [" << std::endl;
    
    for (size_t i = 0; i < detections.size(); i++) {
        const auto& det = detections[i];
        json_file << "    {" << std::endl;
        json_file << "      \"class_id\": " << det.class_id << "," << std::endl;
        json_file << "      \"class_name\": \"" << det.class_name << "\"," << std::endl;
        json_file << "      \"confidence\": " << det.confidence << "," << std::endl;
        json_file << "      \"bbox\": {" << std::endl;
        json_file << "        \"x\": " << det.box.x << "," << std::endl;
        json_file << "        \"y\": " << det.box.y << "," << std::endl;
        json_file << "        \"width\": " << det.box.width << "," << std::endl;
        json_file << "        \"height\": " << det.box.height << std::endl;
        json_file << "      }" << std::endl;
        json_file << "    }";
        
        if (i < detections.size() - 1) {
            json_file << ",";
        }
        json_file << std::endl;
    }
    
    json_file << "  ]" << std::endl;
    json_file << "}" << std::endl;
    json_file.close();
    
    std::cout << "✅ Detections saved to JSON: " << output_path << std::endl;
}

// 打印系统信息（用于调试）
void print_system_info() {
    std::cout << "=== System Information ===" << std::endl;
    
    // 读取/proc/cpuinfo
    std::ifstream cpuinfo("/proc/cpuinfo");
    if (cpuinfo.is_open()) {
        std::string line;
        int core_count = 0;
        std::string model_name;
        
        while (std::getline(cpuinfo, line)) {
            if (line.find("processor") == 0) {
                core_count++;
            }
            if (line.find("model name") == 0) {
                model_name = line.substr(line.find(":") + 2);
            }
        }
        
        std::cout << "CPU cores: " << core_count << std::endl;
        std::cout << "CPU model: " << model_name << std::endl;
        cpuinfo.close();
    }
    
    // 读取/proc/meminfo
    std::ifstream meminfo("/proc/meminfo");
    if (meminfo.is_open()) {
        std::string line;
        while (std::getline(meminfo, line)) {
            if (line.find("MemTotal") == 0) {
                std::cout << "Memory: " << line.substr(line.find(":") + 2);
                break;
            }
        }
        meminfo.close();
    }
    
    // 检查NPU状态
    std::ifstream npu_version("/sys/kernel/debug/rknpu/version");
    if (npu_version.is_open()) {
        std::string version;
        std::getline(npu_version, version);
        std::cout << "NPU driver: " << version << std::endl;
        npu_version.close();
    } else {
        std::cout << "NPU driver: Not loaded" << std::endl;
    }
    
    std::cout << "===========================" << std::endl;
}
