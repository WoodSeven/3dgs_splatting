#ifndef __VIEWPORT_H__
#define __VIEWPORT_H__

#include <Eigen/Eigen>
#include <Eigen/Dense>
#include <iostream>
#include <GL/gl.h>
#include <GL/glu.h>
#include <cmath>

class Viewport {

    class CameraMotion {
    public:
        CameraMotion() = default;

        CameraMotion(Viewport* viewport) : viewport(viewport) {
            _center = Eigen::Vector3f::Zero();
            _radius = 3.0f;
            _yaw = 45.0f;
            _pitch = 20.0f;
            _lastRotatePos = Eigen::Vector2f::Zero();
            _rotateSensitivity = 0.1f;
            _translateSensitivity = 1.0f;   // 平移系数（可选）
            _zoomSensitivity = 0.3f;
            _pitchLimit = 85.0f;
        }

        void setRotationCenter(const Eigen::Vector3f& center) { _center = center; }
        void setDistance(float distance) { _radius = distance; }
        void setYawPitch(float yaw, float pitch) {
            _yaw = yaw;
            _pitch = std::clamp(pitch, -_pitchLimit, _pitchLimit);
        }

        // 鼠标按下时调用，重置旋转的上一帧位置
        void initScreenPos(const Eigen::Vector2f& pos) {
            _lastRotatePos = pos;
            // 如果需要平移也重置，可以额外记录，但平移用的是光标回调中的静态变量，不需要这里处理
        }

        void rotate(const Eigen::Vector2f& pos) {
            if (_lastRotatePos.norm() == 0) {
                _lastRotatePos = pos;
                return;
            }
            Eigen::Vector2f offset = (pos - _lastRotatePos) * _rotateSensitivity;
            _lastRotatePos = pos;
            _yaw += offset.x();
            _pitch += offset.y();
            _pitch = std::clamp(_pitch, -_pitchLimit, _pitchLimit);
        }

        // 平移：接收像素偏移量（由光标回调计算）
        void translate(const Eigen::Vector2f& pixelOffset) {
            float distance = _radius;
            float fovRad = viewport->fov * M_PI / 180.0f;
            float tanHalfFov = tan(fovRad * 0.5f);
            float worldHeightAtCenter = 2.0f * distance * tanHalfFov;
            float worldWidthAtCenter = worldHeightAtCenter * (float)viewport->windowSize.x() / viewport->windowSize.y();
            float dx_world = pixelOffset.x() * worldWidthAtCenter / viewport->windowSize.x();
            float dy_world = pixelOffset.y() * worldHeightAtCenter / viewport->windowSize.y();
            Eigen::Vector3f dir = getDirection();
            Eigen::Vector3f right = dir.cross(Eigen::Vector3f::UnitY()).normalized();
            Eigen::Vector3f upDir = right.cross(dir).normalized();
            Eigen::Vector3f delta = right * dx_world + upDir * dy_world;
            _center += delta;
        }

        void zoom(float delta) {
            _radius += delta * _zoomSensitivity;
            if (_radius < 0.1f) _radius = 0.1f;
        }

        Eigen::Vector3f getPosition() const {
            float yawRad = _yaw * M_PI / 180.0f;
            float pitchRad = _pitch * M_PI / 180.0f;
            float cosPitch = std::cos(pitchRad);
            Eigen::Vector3f dir(
                std::cos(yawRad) * cosPitch,
                std::sin(pitchRad),
                std::sin(yawRad) * cosPitch
            );
            return _center + dir * _radius;
        }

        Eigen::Vector3f getCenter() const { return _center; }

        Eigen::Matrix4f getViewMatrix() const {
            Eigen::Vector3f pos = getPosition();
            Eigen::Vector3f f = (_center - pos).normalized();
            Eigen::Vector3f up = Eigen::Vector3f::UnitY();
            if (std::abs(f.dot(up)) > 0.9999f) up = Eigen::Vector3f::UnitZ();
            Eigen::Vector3f s = f.cross(up).normalized();
            Eigen::Vector3f u = s.cross(f);
            Eigen::Matrix4f view = Eigen::Matrix4f::Identity();
            view(0, 0) = s.x(); view(0, 1) = s.y(); view(0, 2) = s.z();
            view(1, 0) = u.x(); view(1, 1) = u.y(); view(1, 2) = u.z();
            view(2, 0) = -f.x(); view(2, 1) = -f.y(); view(2, 2) = -f.z();
            view(0, 3) = -s.dot(pos);
            view(1, 3) = -u.dot(pos);
            view(2, 3) = f.dot(pos);
            return view;
        }

        // 兼容旧接口
        void initTransformation(const Eigen::Matrix4f& /*transform*/) {}
        Eigen::Matrix3f getRotation() const { return Eigen::Matrix3f::Identity(); }
        Eigen::Matrix4f getTransformation() const { return Eigen::Matrix4f::Identity(); }

    private:
        Viewport* viewport = nullptr;
        Eigen::Vector3f _center;
        float _radius;
        float _yaw, _pitch;
        Eigen::Vector2f _lastRotatePos;
        float _rotateSensitivity, _translateSensitivity, _zoomSensitivity, _pitchLimit;

        Eigen::Vector3f getDirection() const {
            float yawRad = _yaw * M_PI / 180.0f;
            float pitchRad = _pitch * M_PI / 180.0f;
            float cosPitch = std::cos(pitchRad);
            return Eigen::Vector3f(
                std::cos(yawRad) * cosPitch,
                std::sin(pitchRad),
                std::sin(yawRad) * cosPitch
            );
        }
    };

public:
    Eigen::Vector2i windowSize;
    Eigen::Vector2i frameBufferSize;
    Eigen::Matrix4f openGLTransform;
    float zNear = 0.2f;
    float zFar = 1.0e2;
    float fov = 60.0f;

    CameraMotion camera;

    Viewport(
        size_t width = 1280,
        size_t height = 720,
        Eigen::Vector3f eye = Eigen::Vector3f(1, 1, 1),
        Eigen::Vector3f center = Eigen::Vector3f(0, 0, 0),
        Eigen::Vector3f up = Eigen::Vector3f(0, 1, 0))
    {
        windowSize = Eigen::Vector2i(width, height);
        frameBufferSize = windowSize;
        camera = CameraMotion(this);
        Eigen::Vector3f dir = eye - center;
        camera.setDistance(dir.norm());
        float yaw = std::atan2(dir.z(), dir.x()) * 180.0f / M_PI;
        float pitch = std::asin(dir.y() / dir.norm()) * 180.0f / M_PI;
        camera.setYawPitch(yaw, pitch);
        camera.setRotationCenter(center);
        openGLTransform = Eigen::Matrix4f::Identity();
        openGLTransform(1, 1) = -1;
        openGLTransform(2, 2) = -1;
    }

    float getFocal() const {
        return frameBufferSize.y() / (tan((fov / 180.0f * M_PI) / 2.0f) * 2.0f);
    }

    Eigen::Vector2f getTanXY() const {
        float tanHalfFov = tan((fov / 180.0 * M_PI) / 2.0f);
        float aspect = static_cast<float>(frameBufferSize.x()) / frameBufferSize.y();
        return Eigen::Vector2f(aspect * tanHalfFov, tanHalfFov);
    }

    Eigen::Vector3f getCameraPosition() const { return camera.getPosition(); }
    Eigen::Matrix3f getCameraRotation() const { return camera.getRotation(); }
    Eigen::Vector2i getFrameBufferSize() const { return frameBufferSize; }

    void getPixelPosition(const Eigen::Vector2f& pos, float& zNDC,
        Eigen::Vector3f& Pw, Eigen::Vector3f& Pc, float default_z)
    {
        Eigen::Vector2i pick_pos = { int(pos.x()), int(windowSize.y() - pos.y()) };
        glReadPixels(pick_pos.x(), pick_pos.y(), 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &zNDC);
        if (zNDC == 1) zNDC = default_z;
        pixelUnproject(pos, zNDC, Pw, Pc);
    }

    void pixelUnproject(const Eigen::Vector2f& pos, const float& zNDC,
        Eigen::Vector3f& Pw, Eigen::Vector3f& Pc)
    {
        Eigen::Vector3d Pc_;
        Eigen::Matrix4d Identity = Eigen::Matrix4d::Identity();
        Eigen::Matrix4d Projmatrix = getProjectionMatrix().cast<double>();
        Eigen::Vector4i Viewport(0, 0, windowSize.x(), windowSize.y());
        Eigen::Vector2i pick_pos = { int(pos.x()), int(windowSize.y() - pos.y()) };
        gluUnProject(pick_pos.x(), pick_pos.y(), zNDC,
            Identity.data(), Projmatrix.data(), Viewport.data(),
            &Pc_.x(), &Pc_.y(), &Pc_.z());
        Pc = Pc_.cast<float>();
        Pw = camera.getRotation() * Pc + camera.getPosition();
    }

    Eigen::Matrix4f getViewMatrix() const { return camera.getViewMatrix(); }

    Eigen::Matrix4f getProjectionMatrix() const {
        float tanHalfFov = tan((fov / 180.0 * M_PI) / 2.0f);
        float aspect = static_cast<float>(frameBufferSize.x()) / frameBufferSize.y();
        Eigen::Matrix4f projmatrix = Eigen::Matrix4f::Zero();
        projmatrix(0, 0) = 1.0f / (aspect * tanHalfFov);
        projmatrix(1, 1) = 1.0f / tanHalfFov;
        projmatrix(2, 2) = -(zFar + zNear) / (zFar - zNear);
        projmatrix(2, 3) = -(2.0f * zFar * zNear) / (zFar - zNear);
        projmatrix(3, 2) = -1.0f;
        return projmatrix;
    }

    void setFoV(float fov) { this->fov = fov; }

    void setViewMatrix(Eigen::Matrix4f pose, float dist) {
        Eigen::Vector3f pos = pose.block<3, 1>(0, 3);
        camera.setDistance(dist);
        Eigen::Vector3f dir = camera.getCenter() - pos;
        camera.setDistance(dir.norm());
        float yaw = std::atan2(dir.z(), dir.x()) * 180.0f / M_PI;
        float pitch = std::asin(dir.y() / dir.norm()) * 180.0f / M_PI;
        camera.setYawPitch(yaw, pitch);
    }

    void setViewMatrix(Eigen::Matrix4f viewmat) {}
    void setProjectionMatrix(float zNear, float zFar, float fov) {
        this->zNear = zNear; this->zFar = zFar; this->fov = fov;
    }
};

#endif // __VIEWPORT_H__