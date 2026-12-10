#ifndef __DATALOADER_H__
#define __DATALOADER_H__

#include <string>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <vector>
#include <random>
#include <numeric>
#include <tbb/parallel_sort.h>
#include <Eigen/Dense>
#include <tinyply.h>
#include <cmath>
#include <filesystem>
#include <limits>
#include <unordered_map>
#include <cctype>
#include <chrono>  // 确保头文件已包含

using namespace tinyply;

// ================= 坐标系转换模式 =================
// 模式1: Z-up (X右, Y前, Z上) -> Y-up (X右, Y上, Z前)   [推荐]
// 模式2: 模式1 + 交换 X 和 Z
// 模式3: 模式1 + 不取反 Z
#define CONVERSION_MODE 1   // 修改这里（1/2/3）选择模式
// ==================================================

struct GaussianData {

    Eigen::MatrixXf xyz;
    Eigen::MatrixXf rot;
    Eigen::MatrixXf scale;
    Eigen::MatrixXf opacity;
    Eigen::MatrixXf sh;

    size_t size() const { return xyz.rows(); }
    int sh_dim() const { return sh.cols(); }

    std::vector<float> flat() const {
        std::vector<float> flat_data;
        flat_data.reserve(size() * (3 + 4 + 3 + 1 + sh_dim()));
        for (int i = 0; i < size(); ++i) {
            for (int j = 0; j < 3; ++j) flat_data.push_back(xyz(i, j));
            for (int j = 0; j < 4; ++j) flat_data.push_back(rot(i, j));
            for (int j = 0; j < 3; ++j) flat_data.push_back(scale(i, j));
            flat_data.push_back(opacity(i));
            for (int j = 0; j < sh_dim(); ++j) flat_data.push_back(sh(i, j));
        }
        return flat_data;
    }

    // 将原始坐标系转换为 Y-up 右手系 (X右, Y上, Z前)
    static void convertToYUp(Eigen::MatrixXf& xyz, Eigen::MatrixXf& rot) {
        if (CONVERSION_MODE == 1) {
            // 模式1：标准 Z-up -> Y-up
            for (int i = 0; i < xyz.rows(); ++i) {
                float x = xyz(i, 0), y = xyz(i, 1), z = xyz(i, 2);
                xyz(i, 0) = x;
                xyz(i, 1) = z;
                xyz(i, 2) = -y;
            }
            Eigen::Quaternionf q_convert(Eigen::AngleAxisf(-M_PI / 2.0f, Eigen::Vector3f::UnitX()));
            for (int i = 0; i < rot.rows(); ++i) {
                Eigen::Quaternionf q(rot(i, 0), rot(i, 1), rot(i, 2), rot(i, 3));
                q = q_convert * q;
                rot(i, 0) = q.w(); rot(i, 1) = q.x(); rot(i, 2) = q.y(); rot(i, 3) = q.z();
                rot.row(i).normalize();
            }
        }
        else if (CONVERSION_MODE == 2) {
            // 模式2：交换 X 和 Z
            for (int i = 0; i < xyz.rows(); ++i) {
                float x = xyz(i, 0), y = xyz(i, 1), z = xyz(i, 2);
                xyz(i, 0) = z;
                xyz(i, 1) = x;
                xyz(i, 2) = -y;
            }
            Eigen::Quaternionf q_convert(Eigen::AngleAxisf(-M_PI / 2.0f, Eigen::Vector3f::UnitX()));
            for (int i = 0; i < rot.rows(); ++i) {
                Eigen::Quaternionf q(rot(i, 0), rot(i, 1), rot(i, 2), rot(i, 3));
                q = q_convert * q;
                rot(i, 0) = q.w(); rot(i, 1) = q.x(); rot(i, 2) = q.y(); rot(i, 3) = q.z();
                rot.row(i).normalize();
            }
        }
        else {
            // 模式3：取消 Z 取反
            for (int i = 0; i < xyz.rows(); ++i) {
                float x = xyz(i, 0), y = xyz(i, 1), z = xyz(i, 2);
                xyz(i, 0) = x;
                xyz(i, 1) = z;
                xyz(i, 2) = y;
            }
            Eigen::Quaternionf q_convert(Eigen::AngleAxisf(-M_PI / 2.0f, Eigen::Vector3f::UnitX()));
            for (int i = 0; i < rot.rows(); ++i) {
                Eigen::Quaternionf q(rot(i, 0), rot(i, 1), rot(i, 2), rot(i, 3));
                q = q_convert * q;
                rot(i, 0) = q.w(); rot(i, 1) = q.x(); rot(i, 2) = q.y(); rot(i, 3) = q.z();
                rot.row(i).normalize();
            }
        }
    }

    // 完整加载 PLY 文件
    static GaussianData load_ply(const char* filename, int max_sh_degree = 3) {
        auto start = std::chrono::high_resolution_clock::now();   // 开始计时

        const auto path=std::filesystem::u8path(filename);
        auto extension=path.extension().u8string();
        std::transform(extension.begin(),extension.end(),extension.begin(),[](unsigned char c){return static_cast<char>(std::tolower(c));});
        if(extension!=".ply")throw std::runtime_error("File is not a .ply file: "+path.u8string());
        std::ifstream ss(path,std::ios::binary);
        if(!ss)throw std::runtime_error("Failed to open file: "+path.u8string());
        std::string magic;std::getline(ss,magic);
        if(!magic.empty() && magic.back()=='\r')magic.pop_back();
        if(magic!="ply")throw std::runtime_error("Invalid PLY signature: "+path.u8string());
        ss.seekg(0);
        PlyFile file;
        if(!file.parse_header(ss))throw std::runtime_error("Invalid PLY header");
        std::unordered_map<std::string,PlyProperty> properties;
        size_t vertexCount=0;
        for(const auto& e:file.get_elements())if(e.name=="vertex") {
            vertexCount=e.size;
            for(const auto& p:e.properties)
                if(!properties.emplace(p.name,p).second)throw std::runtime_error("Duplicate vertex property: "+p.name);
        }
        if(!vertexCount || vertexCount>static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("PLY must contain a nonzero supported vertex count");
        auto floatProperty=[&](const std::string& name) {
            auto it=properties.find(name);
            return it!=properties.end() && !it->second.isList && it->second.propertyType==Type::FLOAT32;
        };
        auto request = [&](const std::string& name) {
            if(!floatProperty(name))throw std::runtime_error("Unsupported 3DGS PLY (compressed or missing float attribute): "+name);
            return file.request_properties_from_element("vertex", { name }, 1);
        };
        int available=0;
        while(floatProperty("f_rest_"+std::to_string(available)))++available;
        int sourceDegree=available>=45?3:available>=24?2:available>=9?1:0;
        int degree=std::min(sourceDegree,std::clamp(max_sh_degree,0,3));
        int sourceRest=(sourceDegree+1)*(sourceDegree+1)-1;
        auto x = request("x");
        auto y = request("y");
        auto z = request("z");
        auto opacity = request("opacity");
        auto rot_w = request("rot_0");
        auto rot_x = request("rot_1");
        auto rot_y = request("rot_2");
        auto rot_z = request("rot_3");
        auto scale_0 = request("scale_0");
        auto scale_1 = request("scale_1");
        auto scale_2 = request("scale_2");
        auto f_dc_0 = request("f_dc_0");
        auto f_dc_1 = request("f_dc_1");
        auto f_dc_2 = request("f_dc_2");

        int sh_coeffs = (degree + 1) * (degree + 1);
        std::vector<std::shared_ptr<PlyData>> f_rest_list;
        for (int i = 0; i < (sh_coeffs - 1); ++i) {
            f_rest_list.push_back(request("f_rest_" + std::to_string(i)));
            f_rest_list.push_back(request("f_rest_" + std::to_string(i + sourceRest)));
            f_rest_list.push_back(request("f_rest_" + std::to_string(i + 2 * sourceRest)));
        }

        file.read(ss);
        if(ss.fail())throw std::runtime_error("Truncated or invalid PLY payload");

        int N = x->count;

        auto load_vec = [](std::shared_ptr<PlyData>& pd, int N) -> Eigen::VectorXf {
            return Eigen::Map<Eigen::VectorXf>(reinterpret_cast<float*>(pd->buffer.get()), N);
        };

        Eigen::MatrixXf xyz(N, 3);
        xyz.col(0) = load_vec(x, N);
        xyz.col(1) = load_vec(y, N);
        xyz.col(2) = load_vec(z, N);

        Eigen::MatrixXf rot(N, 4);
        rot.col(0) = load_vec(rot_w, N);
        rot.col(1) = load_vec(rot_x, N);
        rot.col(2) = load_vec(rot_y, N);
        rot.col(3) = load_vec(rot_z, N);

        for (int i = 0; i < N; ++i) {
            if(!rot.row(i).allFinite() || rot.row(i).squaredNorm()<=0)throw std::runtime_error("Invalid Gaussian quaternion");
            rot.row(i).normalize();
        }

        Eigen::MatrixXf scale(N, 3);
        scale.col(0) = load_vec(scale_0, N).array().exp();
        scale.col(1) = load_vec(scale_1, N).array().exp();
        scale.col(2) = load_vec(scale_2, N).array().exp();

        Eigen::MatrixXf opac = load_vec(opacity, N);
        opac = (1.0f / (1.0f + (-opac.array()).exp())).eval();

        Eigen::MatrixXf sh(N, 3 * sh_coeffs);
        sh.col(0) = load_vec(f_dc_0, N);
        sh.col(1) = load_vec(f_dc_1, N);
        sh.col(2) = load_vec(f_dc_2, N);

        int num_extra = 3 * (sh_coeffs - 1);
        for (int i = 0; i < num_extra; ++i) {
            sh.col(3 + i) = load_vec(f_rest_list[i], N);
        }

        // 坐标系转换：Z-up -> Y-up
        if(!xyz.allFinite() || !scale.allFinite() || !opac.allFinite() || !sh.allFinite())
            throw std::runtime_error("Non-finite Gaussian attributes");
        convertToYUp(xyz, rot);

        // 打印转换后第一个点的信息（便于调试）
        std::cout << "=== After coordinate conversion ===" << std::endl;
        if (N > 0) {
            std::cout << "First vertex (converted): (" << xyz(0, 0) << ", " << xyz(0, 1) << ", " << xyz(0, 2) << ")" << std::endl;
            std::cout << "First rotation (converted): (" << rot(0, 0) << ", " << rot(0, 1) << ", " << rot(0, 2) << ", " << rot(0, 3) << ")" << std::endl;
        }

        //计算加载时间
        auto end = std::chrono::high_resolution_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        std::cout << "Disk I/O + CPU parsing time: " << elapsed.count() << " ms" << std::endl;

        return GaussianData{ xyz, rot, scale, opac, sh };
    }

    // 随机下采样
    static GaussianData downsample_random(const GaussianData& fullData, float ratio) {
        int N = fullData.size();
        int keepCount = std::max(1, static_cast<int>(N * ratio));
        std::vector<int> indices(N);
        std::iota(indices.begin(), indices.end(), 0);
        std::random_device rd;
        std::mt19937 g(rd());
        std::shuffle(indices.begin(), indices.end(), g);
        indices.resize(keepCount);

        Eigen::MatrixXf xyz_down(keepCount, 3);
        Eigen::MatrixXf rot_down(keepCount, 4);
        Eigen::MatrixXf scale_down(keepCount, 3);
        Eigen::MatrixXf opac_down(keepCount, 1);
        Eigen::MatrixXf sh_down(keepCount, fullData.sh.cols());

        for (int i = 0; i < keepCount; ++i) {
            int idx = indices[i];
            xyz_down.row(i) = fullData.xyz.row(idx);
            rot_down.row(i) = fullData.rot.row(idx);
            scale_down.row(i) = fullData.scale.row(idx);
            opac_down(i) = fullData.opacity(idx);
            sh_down.row(i) = fullData.sh.row(idx);
        }
        return GaussianData{ xyz_down, rot_down, scale_down, opac_down, sh_down };
    }

    // 用于测试的简单数据
    static GaussianData naive_data() {
        Eigen::MatrixXf gau_xyz(4, 3);
        gau_xyz << 0, 0, 0,
            1, 0, 0,
            0, 1, 0,
            0, 0, 1;

        Eigen::MatrixXf gau_rot(4, 4);
        gau_rot << 1, 0, 0, 0,
            1, 0, 0, 0,
            1, 0, 0, 0,
            1, 0, 0, 0;

        Eigen::MatrixXf gau_s(4, 3);
        gau_s << 0.03, 0.03, 0.03,
            0.2, 0.03, 0.03,
            0.03, 0.2, 0.03,
            0.03, 0.03, 0.2;

        Eigen::MatrixXf gau_c(4, 3);
        gau_c << 1, 0, 1,
            1, 0, 0,
            0, 1, 0,
            0, 0, 1;
        gau_c = (gau_c.array() - 0.5f) / 0.28209f;

        Eigen::MatrixXf gau_a(4, 1);
        gau_a << 1, 1, 1, 1;

        return GaussianData{ gau_xyz, gau_rot, gau_s, gau_a, gau_c };
    }
};

// 深度排序函数
inline std::vector<int> sort(const GaussianData& data, const Eigen::Matrix4f& P) {
    const size_t N = data.xyz.rows();
    std::vector<int> depth_index(N);
    std::vector<float> depths(N);
    const Eigen::RowVector3f proj_row = P.row(2).head<3>();
    for (size_t i = 0; i < N; ++i) {
        Eigen::Vector3f center = data.xyz.row(i).transpose();
        depths[i] = proj_row.dot(center);
        depth_index[i] = static_cast<int>(i);
    }
    tbb::parallel_sort(depth_index.begin(), depth_index.end(),
        [&](int i, int j) { return depths[i] < depths[j]; });
    return depth_index;
}

#endif // __DATALOADER_H__