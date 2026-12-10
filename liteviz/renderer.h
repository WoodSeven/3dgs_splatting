#ifndef __RENDERER_H__
#define __RENDERER_H__

#include <liteviz/dataloader.h>
#include <liteviz/viewport.h>
#include <liteviz/utils.h>
#include <liteviz/shader.h>
#include <liteviz/filter.h>

struct RenderConfig {
    enum RenderMode {
        COLOR_SH_0,
        COLOR_SH_1,
        COLOR_SH_2,
        COLOR_SH_3,
        DEPTH,
        GAUSS_BALL,
        SURFEL
    };

    RenderMode  render_mode = COLOR_SH_3;
    bool        vsync = false;
    bool        depth_sort = true;
    float       scale_modifier = 1.0f;
    float       fov = 60.0f;                 // 默认视野角度
    size_t      num_primitives = 0;
    size_t      max_sh_dim = 4 * 4 * 3;
};

class Renderer {
public:
    // 构造函数：拷贝一份数据，避免外部引用失效
    Renderer(const GaussianData& data, Shader* shader) : _data(data), _shader(shader) {
        // 用于实例化绘制的四边形顶点
        std::vector<float> _vertices = { -1.0f,  1.0f, 1.0f,  1.0f, 1.0f, -1.0f, -1.0f, -1.0f };
        _config = RenderConfig();
        _config.num_primitives = _data.size();
        _config.max_sh_dim = _data.sh_dim();

        // 创建 VAO 和 VBO
        glGenVertexArrays(1, &_vao);
        glGenBuffers(1, &_vbo);
        glBindVertexArray(_vao);
        glBindBuffer(GL_ARRAY_BUFFER, _vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(float) * 8, _vertices.data(), GL_STATIC_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray(0);

        // 创建高斯点数据 SSBO
        std::vector<float> flatData = _data.flat();
        glGenBuffers(1, &_ssbo_splat);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, _ssbo_splat);
        glBufferData(GL_SHADER_STORAGE_BUFFER, flatData.size() * sizeof(float), flatData.data(), GL_STATIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, _ssbo_splat);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        // 初始排序
        _index = sort(_data, Eigen::Matrix4f::Identity());

        // 保存全量顺序索引（用于重置）
        _filterKeptCount=_data.size();
        _fullIndices.resize(_data.size());
        std::iota(_fullIndices.begin(), _fullIndices.end(), 0);

        // 创建索引缓冲区（只创建一次，避免每帧泄漏）
        glGenBuffers(1, &_ssbo_index);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, _ssbo_index);
        glBufferData(GL_SHADER_STORAGE_BUFFER, _index.size() * sizeof(int), nullptr, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        // OpenGL 状态
        glDisable(GL_CULL_FACE);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

        // 初始化旋转和中心
        _model_quat = Eigen::Quaternionf::Identity();
        _center = Eigen::Vector3f::Zero();
    }

    ~Renderer() {
        glDeleteBuffers(1, &_vbo);
        glDeleteBuffers(1, &_ssbo_splat);
        glDeleteBuffers(1, &_ssbo_index);
        glDeleteVertexArrays(1, &_vao);
    }

    // 手动执行一次深度排序（基于当前视图矩阵）
    // 限制到当前视锥
    void sortOnce(const Viewport& viewport) {
        if (_index.empty()) return;

        Eigen::Matrix4f viewmat = viewport.getViewMatrix();
        const Eigen::RowVector3f proj_row = viewmat.row(2).head<3>();

        // 收集可见点的深度和原始索引
        std::vector<std::pair<float, int>> depth_idx;
        depth_idx.reserve(_index.size());
        for (int idx : _index) {
            Eigen::Vector3f center = _data.xyz.row(idx).transpose();
            float depth = proj_row.dot(center);
            depth_idx.emplace_back(depth, idx);
        }

        // 按深度从小到大排序（近到远）
        tbb::parallel_sort(depth_idx.begin(), depth_idx.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });

        // 更新 _index 为排序后的索引顺序
        for (size_t i = 0; i < _index.size(); ++i) {
            if (_index[i] != depth_idx[i].second) _indexDirty = true;
            _index[i] = depth_idx[i].second;
        }

        // 更新 GPU 索引缓冲区
    }

    void setCenter(const Eigen::Vector3f& center) {
        _center = center;
    }

    void rotateModel(float dx, float dy) {
        float sensitivity = 0.008f;
        Eigen::Quaternionf qY(Eigen::AngleAxisf(dx * sensitivity, Eigen::Vector3f::UnitY()));
        Eigen::Quaternionf qX(Eigen::AngleAxisf(dy * sensitivity, Eigen::Vector3f::UnitX()));
        _model_quat = qY * qX * _model_quat;
        _model_quat.normalize();
    }

    void resetRotation() {
        _model_quat = Eigen::Quaternionf::Identity();
    }

    size_t setFilter(const SceneFilterConfig& filter) {
        if(filter==_filterConfig)return _index.size();
        SceneFilterConfig previous=_filterConfig;
        _filterConfig=filter;
        // OFF -> OFF (including new scene defaults) preserves the old sort order.
        if(!previous.anyActive() && !filter.anyActive())return _index.size();
        previous.showBounds=filter.showBounds;
        if(previous==filter)return _index.size();
        rebuildIndices();return _index.size();
    }
    size_t visibleCount() const {return _index.size();}
    size_t filterKeptCount() const {return _filterKeptCount;}
    const std::vector<int>& activeIndices() const {return _index;}
    GLuint splatBuffer() const {return _ssbo_splat;}

    void render(const Viewport& viewport) {
        if(_index.empty())return;
        _shader->bind(false);
        glEnable(GL_BLEND);
        glDisable(GL_DEPTH_TEST);
        Eigen::Matrix4f projmat = viewport.getProjectionMatrix();
        Eigen::Matrix4f viewmat = viewport.getViewMatrix();
        Eigen::Vector3f cam_pos = viewport.camera.getPosition();
        Eigen::Vector2f tanxy = viewport.getTanXY();
        float focal = viewport.getFocal();

        _shader->set_uniform("projmat", projmat);
        _shader->set_uniform("viewmat", viewmat);
        _shader->set_uniform("cam_pos", cam_pos);
        _shader->set_uniform("focal", focal);
        _shader->set_uniform("tanxy", tanxy);
        _shader->set_uniform("max_sh_dim", _config.max_sh_dim);
        _shader->set_uniform("render_mod", _config.render_mode);
        _shader->set_uniform("scale_modifier", _config.scale_modifier);

        // 四元数转矩阵
        Eigen::Matrix4f model_rot_mat = Eigen::Matrix4f::Identity();
        model_rot_mat.block<3, 3>(0, 0) = _model_quat.toRotationMatrix();
        _shader->set_uniform("u_model_rot", model_rot_mat);
        _shader->set_uniform("u_center", _center);

        //只对当前可见的视锥进行排序
        if (_config.depth_sort) sortOnce(viewport);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, _ssbo_index);
        if (_indexDirty) {
            if (!_index.empty()) glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, _index.size() * sizeof(int), _index.data());
            _indexDirty = false;
        }
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, _ssbo_splat);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, _ssbo_index);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        _shader->bind(false);
        glBindVertexArray(_vao);
        //glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, 4, static_cast<int>(_data.size()));
        glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, 4, static_cast<int>(_index.size()));
    }

    RenderConfig& config() {
        return _config;
    }

    //void cullOnce(const Viewport& viewport);
    //void resetCulling();

    void cullOnce(const Viewport& viewport) {
        std::cout << "cullOnce called" << std::endl;
        if (_data.size() == 0) return;

        // 视图投影矩阵（注意乘法顺序：投影 * 视图）
        Eigen::Matrix4f viewProj = viewport.getProjectionMatrix() * viewport.getViewMatrix();

        std::vector<int> visible;
        visible.reserve(_data.size());

        const Eigen::MatrixXf& xyz = _data.xyz;
        for (int i = 0; i < _data.size(); ++i) {
            Eigen::Vector4f pos(xyz(i, 0), xyz(i, 1), xyz(i, 2), 1.0f);
            Eigen::Vector4f clip = viewProj * pos;
            float w = clip.w();
            if (w <= 0.0f) continue;                     // 相机后方
            if (clip.x() < -w || clip.x() > w) continue;
            if (clip.y() < -w || clip.y() > w) continue;
            if (clip.z() < -w || clip.z() > w) continue;
            visible.push_back(i);
        }

        _frustumIndices=std::move(visible);
        _frustumActive=true;
        rebuildIndices();
    }

    void resetCulling() {
        _frustumActive=false;
        _frustumIndices.clear();
        rebuildIndices();
    }

private:
    void rebuildIndices() {
        std::vector<int> visible;
        visible.reserve(_data.size());
        _filterKeptCount=0;
        const auto filter=_filterConfig.cuda();
        std::vector<unsigned char> frustum;
        if(_frustumActive) {
            frustum.resize(_data.size(),0);
            for(int i:_frustumIndices)frustum[i]=1;
        }
        for(int i:_fullIndices) {
            if(filterActive(filter) && !filterKeeps(filter,_data.xyz(i,0),_data.xyz(i,1),_data.xyz(i,2),
                _data.scale(i,0),_data.scale(i,1),_data.scale(i,2),_data.opacity(i)))continue;
            ++_filterKeptCount;
            if(!_frustumActive || frustum[i])visible.push_back(i);
        }
        _index=std::move(visible);_indexDirty=true;_config.num_primitives=_index.size();
    }
    SceneFilterConfig _filterConfig;
    size_t _filterKeptCount=0;
    bool _frustumActive=false;
    std::vector<int> _frustumIndices;
    GLuint _vao, _vbo, _ssbo_splat, _ssbo_index;
    Shader* _shader;
    RenderConfig _config;
    GaussianData _data;                // 改为值拷贝（原为 const引用）
    std::vector<int> _index;
    Timer _timer;
    bool _indexDirty = true;

    Eigen::Quaternionf _model_quat = Eigen::Quaternionf::Identity();
    Eigen::Vector3f _center;

    std::vector<int> _fullIndices;   // 全量点索引（顺序），用于重置剔除
};

#endif // __RENDERER_H__