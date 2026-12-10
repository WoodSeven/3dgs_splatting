#pragma once
#include <liteviz/filter.h>
#include <liteviz/shader.h>
#include <liteviz/viewport.h>
#include <memory>
#include <vector>

class BoundsRenderer {
    GLuint vao=0,vbo=0;
    std::unique_ptr<Shader> shader;
public:
    explicit BoundsRenderer(const std::string& directory) {
        shader=std::make_unique<Shader>((directory+"/draw_bounds.vert").c_str(),(directory+"/draw_bounds.frag").c_str(),false);
        std::vector<Eigen::Vector3f> vertices;
        const int edges[24]={0,1,0,2,0,4,1,3,1,5,2,3,2,6,3,7,4,5,4,6,5,7,6,7};
        for(int i:edges)vertices.emplace_back(i&1?1.f:-1.f,i&2?1.f:-1.f,i&4?1.f:-1.f);
        for(int plane=0;plane<3;++plane)for(int i=0;i<64;++i)for(int j=0;j<2;++j) {
            float angle=2.f*3.14159265358979323846f*(i+j)/64;
            Eigen::Vector3f p=Eigen::Vector3f::Zero();p[plane]=std::cos(angle);p[(plane+1)%3]=std::sin(angle);vertices.push_back(p);
        }
        GLint previousVao,previousBuffer;
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING,&previousVao);glGetIntegerv(GL_ARRAY_BUFFER_BINDING,&previousBuffer);
        glGenVertexArrays(1,&vao);glGenBuffers(1,&vbo);glBindVertexArray(vao);glBindBuffer(GL_ARRAY_BUFFER,vbo);
        glBufferData(GL_ARRAY_BUFFER,vertices.size()*3*sizeof(float),vertices.data(),GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,3*sizeof(float),nullptr);
        glBindVertexArray(previousVao);glBindBuffer(GL_ARRAY_BUFFER,previousBuffer);
    }
    ~BoundsRenderer(){glDeleteBuffers(1,&vbo);glDeleteVertexArrays(1,&vao);}
    void draw(const Viewport& view,const SceneFilterConfig& f) {
        GLint program,oldVao,srcRGB,dstRGB,srcAlpha,dstAlpha,eqRGB,eqAlpha;
        GLboolean blend=glIsEnabled(GL_BLEND),depth=glIsEnabled(GL_DEPTH_TEST),depthWrite;
        GLfloat width;glGetFloatv(GL_LINE_WIDTH,&width);glGetBooleanv(GL_DEPTH_WRITEMASK,&depthWrite);
        glGetIntegerv(GL_CURRENT_PROGRAM,&program);glGetIntegerv(GL_VERTEX_ARRAY_BINDING,&oldVao);
        glGetIntegerv(GL_BLEND_SRC_RGB,&srcRGB);glGetIntegerv(GL_BLEND_DST_RGB,&dstRGB);
        glGetIntegerv(GL_BLEND_SRC_ALPHA,&srcAlpha);glGetIntegerv(GL_BLEND_DST_ALPHA,&dstAlpha);
        glGetIntegerv(GL_BLEND_EQUATION_RGB,&eqRGB);glGetIntegerv(GL_BLEND_EQUATION_ALPHA,&eqAlpha);
        glEnable(GL_BLEND);glBlendEquation(GL_FUNC_ADD);glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
        glDisable(GL_DEPTH_TEST);glDepthMask(GL_FALSE);glLineWidth(1.f);
        Eigen::Matrix4f model=Eigen::Matrix4f::Identity();
        model.block<3,1>(0,3)=f.cropCenter;
        model.block<3,3>(0,0)=(f.cropShape==CropShape::Sphere?Eigen::Vector3f::Constant(f.cropRadius):f.cropHalfExtents).asDiagonal();
        Eigen::Matrix4f clip=view.getProjectionMatrix()*view.getViewMatrix()*model;
        shader->bind(false);shader->set_uniform("clipFromUnit",clip);
        shader->set_uniform("lineColor",Eigen::Vector4f(.1f,.9f,1.f,.8f));
        glBindVertexArray(vao);glDrawArrays(GL_LINES,f.cropShape==CropShape::Box?0:24,f.cropShape==CropShape::Box?24:384);
        glUseProgram(program);glBindVertexArray(oldVao);
        glBlendEquationSeparate(eqRGB,eqAlpha);glBlendFuncSeparate(srcRGB,dstRGB,srcAlpha,dstAlpha);
        if(!blend)glDisable(GL_BLEND);if(depth)glEnable(GL_DEPTH_TEST);else glDisable(GL_DEPTH_TEST);
        glDepthMask(depthWrite);glLineWidth(width);
    }
};
