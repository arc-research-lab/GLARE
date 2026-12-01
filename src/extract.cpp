#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <iomanip>
#include <filesystem>
#include <algorithm>
#include <thread>
#include <cstring>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace fs = std::filesystem;

constexpr int IMG_HEIGHT = 480;
constexpr int IMG_WIDTH = 640;
constexpr int PADDED_HEIGHT = 504;
constexpr int PADDED_WIDTH = 672;
constexpr double E_ORIG = 1.0;

const double EMISSIVITIES[4] = {1.00, 0.63, 0.21, 0.10};
float em_LUT[4][256];

struct PlanckConstants {
    double r1 = 0.0;
    double r2 = 0.0;
    double b  = 0.0;
    double f  = 0.0;
    double o  = 0.0;
};

// Dummy padding function placeholder (implement according to your padding specs)
void pad_frame(const float raw_img[IMG_HEIGHT][IMG_WIDTH], float padded_img[PADDED_HEIGHT][PADDED_WIDTH]) {
    for (int i = 0; i < PADDED_HEIGHT; ++i) {
        for (int j = 0; j < PADDED_WIDTH; ++j) {
            if (i < IMG_HEIGHT && j < IMG_WIDTH) {
                padded_img[i][j] = raw_img[i][j];
            } else {
                padded_img[i][j] = 0.0f;
            }
        }
    }
}

// ==========================================
// METADATA & PARSING HELPERS
// ==========================================

// 1. Extract Planck Constants via ExifTool pipe
bool fetch_planck_constants(const std::string& seq_path, PlanckConstants& pc) {
    std::string command = "perl ../../../Image-ExifTool-13.59/exiftool -PlanckR1 -PlanckR2 -PlanckB -PlanckF -PlanckO " + seq_path;
    FILE *pipe = popen(command.c_str(), "r");
    
    if (!pipe) {
        perror("popen failed");
        return false;
    }

    char buffer[256];
    while (fgets(buffer, sizeof(buffer), pipe) != NULL) {
        std::string line(buffer);
        size_t colon_pos = line.find(':');
        if (colon_pos == std::string::npos) continue;

        std::string value_str = line.substr(colon_pos + 1);
        std::stringstream ss(value_str);
        double extracted_val;
        ss >> extracted_val;

        if (line.find("Planck R1") != std::string::npos || line.find("PlanckR1") != std::string::npos) {
            pc.r1 = extracted_val;
        } else if (line.find("Planck R2") != std::string::npos || line.find("PlanckR2") != std::string::npos) {
            pc.r2 = extracted_val;
        } else if (line.find("Planck B") != std::string::npos || line.find("PlanckB") != std::string::npos) {
            pc.b = extracted_val;
        } else if (line.find("Planck F") != std::string::npos || line.find("PlanckF") != std::string::npos) {
            pc.f = extracted_val;
        } else if (line.find("Planck O") != std::string::npos || line.find("PlanckO") != std::string::npos) {
            pc.o = extracted_val;
        }
    }
    pclose(pipe);
    return true;
}

bool extract_layer_bounds(const std::string& metadata_path, double& vmin_out, double& vmax_out) {
    std::ifstream file(metadata_path);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open metadata file: " << metadata_path << std::endl;
        return false;
    }

    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();

    size_t vmin_pos = content.find("\"layer_vmin\":");
    if (vmin_pos == std::string::npos) return false;
    std::string vmin_sub = content.substr(vmin_pos + 13);
    std::stringstream ss_vmin(vmin_sub);
    ss_vmin >> vmin_out;

    size_t vmax_pos = content.find("\"layer_vmax\":");
    if (vmax_pos == std::string::npos) return false;
    std::string vmax_sub = content.substr(vmax_pos + 13);
    std::stringstream ss_vmax(vmax_sub);
    ss_vmax >> vmax_out;

    return true;
}

void initialize_thermal_lut(double PLANCK_R1, double PLANCK_R2, double PLANCK_B, double PLANCK_F, double PLANCK_O,
                            double layer_vmin, double layer_vmax) {
    for (int i = 0; i < 4; i++) {
        double e_new = EMISSIVITIES[i];

        for (int pixel = 0; pixel < 256; pixel++) {
            double normalized = static_cast<double>(pixel) / 256.0;
            double T_celsius = (normalized * (layer_vmax - layer_vmin)) + layer_vmin;
            double T_kelvin = T_celsius + 273.15;

            double emittance = PLANCK_R1 / (PLANCK_R2 * (std::exp(PLANCK_B / T_kelvin) - PLANCK_F)) + PLANCK_O;
            double S_raw = emittance * E_ORIG;
            double modified_em = S_raw / e_new;

            double T_new_kelvin = PLANCK_B / std::log((PLANCK_R1 / (PLANCK_R2 * (modified_em - PLANCK_O))) + PLANCK_F);
            double T_new_celsius = T_new_kelvin - 273.15;

            if (std::isnan(T_new_celsius) || std::isinf(T_new_celsius)) {
                em_LUT[i][pixel] = 0.0f;
            } else {
                em_LUT[i][pixel] = static_cast<float>(T_new_celsius);
            }
        }
    }
}

void generate_layer(const std::string &layer_id,
                    const std::string &layer_dir,
                    double PLANCK_R1, double PLANCK_R2, double PLANCK_B, double PLANCK_F, double PLANCK_O,
                    double layer_vmin, double layer_vmax,
                    const std::string &output_root_dir) {

    initialize_thermal_lut(PLANCK_R1, PLANCK_R2, PLANCK_B, PLANCK_F, PLANCK_O, layer_vmin, layer_vmax);
    fs::create_directories(output_root_dir);

    std::vector<std::string> png_files;
    for (const auto& entry : fs::directory_iterator(layer_dir)) {
        if (entry.path().extension() == ".png") {
            png_files.push_back(entry.path().string());
        }
    }
    std::sort(png_files.begin(), png_files.end());

    int num_frames = png_files.size();
    std::cout << "working on layer: " << layer_id << " | total frames: " << num_frames << std::endl;

    std::vector<std::vector<uint8_t>> all_frames(num_frames, std::vector<uint8_t>(IMG_HEIGHT * IMG_WIDTH));
    for (int f = 0; f < num_frames; f++) {
        int w = 0, h = 0, channels = 0;
        unsigned char* img = stbi_load(png_files[f].c_str(), &w, &h, &channels, 1); // force 1-channel grayscale
        if (!img) {
            std::cerr << "Failed to decode PNG: " << png_files[f] << std::endl;
            continue;
        }
        if (w == IMG_WIDTH && h == IMG_HEIGHT) {
            std::memcpy(all_frames[f].data(), img, IMG_HEIGHT * IMG_WIDTH);
        }
        stbi_image_free(img);
    }

    auto process_em = [&](int em) {
        double em_val = EMISSIVITIES[em];

        std::stringstream ss_unpadded, ss_padded;
        ss_unpadded << output_root_dir << "/" << layer_id << "_em_" << std::fixed << em_val << ".bin";
        ss_padded   << output_root_dir << "/" << layer_id << "_em_" << std::fixed << em_val << "_padded.bin";

        std::vector<float> unpadded_buffer;
        std::vector<float> padded_buffer;
        unpadded_buffer.reserve(num_frames * IMG_HEIGHT * IMG_WIDTH);
        padded_buffer.reserve(num_frames * PADDED_HEIGHT * PADDED_WIDTH);

        float raw_em_image[IMG_HEIGHT][IMG_WIDTH];
        float padded_img[PADDED_HEIGHT][PADDED_WIDTH];

        for (int f = 0; f < num_frames; f++) {
            const auto& frame = all_frames[f];

            for (int i = 0; i < IMG_HEIGHT; i++) {
                for (int j = 0; j < IMG_WIDTH; j++) {
                    uint8_t p_val = frame[i * IMG_WIDTH + j];
                    raw_em_image[i][j] = em_LUT[em][p_val];
                }
            }

            float* ptr = &raw_em_image[0][0];
            unpadded_buffer.insert(unpadded_buffer.end(), ptr, ptr + IMG_HEIGHT * IMG_WIDTH);

            if (em > 0 && em < 3) {
                pad_frame(raw_em_image, padded_img);
                float* pptr = &padded_img[0][0];
                padded_buffer.insert(padded_buffer.end(), pptr, pptr + PADDED_HEIGHT * PADDED_WIDTH);
            }
        }

        std::ofstream unpadded_file(ss_unpadded.str(), std::ios::binary);
        unpadded_file.write(reinterpret_cast<char*>(unpadded_buffer.data()),
                            unpadded_buffer.size() * sizeof(float));

        if (em > 0 && em < 3) {
            std::ofstream padded_file(ss_padded.str(), std::ios::binary);
            padded_file.write(reinterpret_cast<char*>(padded_buffer.data()),
                                padded_buffer.size() * sizeof(float));
        }
    };

    std::vector<std::thread> workers;
    for (int em = 0; em < 4; em++) {
        workers.push_back(std::thread(process_em, em));
    }

    for (int em = 0; em < 4; em++) {
        if (workers[em].joinable()) {
            workers[em].join();
        }
    }
}

int main() {
    PlanckConstants pc;
    std::string seq_file = "../../../Results_For_Sarah/Results_For_Sarah/Videos/Calibration-5-13-26.seq";

    if (!fetch_planck_constants(seq_file, pc)) {
        std::cerr << "Failed to parse Planck constants." << std::endl;
        return 1;
    }

    std::cout << "constants: " << pc.r1 << " " << pc.r2 << " " << pc.b << " " << pc.f << " " << pc.o << std::endl;

    int num_layers = 5;
    std::string output_root = "./preprocessed_dataset";

    for (int i = 0; i < num_layers; i++) {
        std::stringstream ss;
        ss << std::setw(4) << std::setfill('0') << i;
        std::string layer_num_str = ss.str();

        std::string layer_name = "layer_" + layer_num_str;
        std::string base_layer_path = "../../../Results_For_Sarah/Results_For_Sarah/ProcessedFramesByLayer/Layer_" + layer_num_str + "/";
        std::string input_png_folder = base_layer_path + "raw/";
        std::string metadata_file = base_layer_path + "metadata.jsonl";

        double vmin = 51.2;
        double vmax = 1142.7;

        if (extract_layer_bounds(metadata_file, vmin, vmax)) {
            std::cout << "Successfully parsed " << layer_name << " bounds -> vmin: " << vmin << " | vmax: " << vmax << std::endl;
        } else {
            std::cerr << "Warning: Could not extract bounds for " << layer_name << ". Using fallbacks." << std::endl;
        }

        generate_layer(layer_name, input_png_folder, pc.r1, pc.r2, pc.b, pc.f, pc.o, vmin, vmax, output_root);
    }

    return 0;
}