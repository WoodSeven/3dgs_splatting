#pragma once
#include <Eigen/Dense>
#include <liteviz/cuda_backend.h>
#include <algorithm>
#include <cmath>
#include <vector>

enum class CropShape : int { Sphere=0, Box=1 };
struct SceneFilterConfig {
    bool cropEnabled=false;
    CropShape cropShape=CropShape::Sphere;
    Eigen::Vector3f cropCenter=Eigen::Vector3f::Zero();
    float cropRadius=1.f;
    Eigen::Vector3f cropHalfExtents=Eigen::Vector3f::Ones();
    bool showBounds=true;
    bool scaleFilterEnabled=false;
    float maxSplatScale=1.f;
    bool opacityFilterEnabled=false;
    float minOpacity=0.f;
    bool anyActive() const { return cropEnabled || scaleFilterEnabled || opacityFilterEnabled; }
    bool operator==(const SceneFilterConfig& o) const {
        return cropEnabled==o.cropEnabled && cropShape==o.cropShape &&
            (cropCenter.array()==o.cropCenter.array()).all() && cropRadius==o.cropRadius &&
            (cropHalfExtents.array()==o.cropHalfExtents.array()).all() && showBounds==o.showBounds &&
            scaleFilterEnabled==o.scaleFilterEnabled && maxSplatScale==o.maxSplatScale &&
            opacityFilterEnabled==o.opacityFilterEnabled && minOpacity==o.minOpacity;
    }
    bool operator!=(const SceneFilterConfig& o) const { return !(*this==o); }
    CudaFilter cuda() const {
        CudaFilter f{};
        f.cropEnabled=cropEnabled; f.cropShape=static_cast<int>(cropShape);
        for(int j=0;j<3;++j){ f.cropCenter[j]=cropCenter[j]; f.cropHalfExtents[j]=cropHalfExtents[j]; }
        f.cropRadius=cropRadius; f.scaleFilterEnabled=scaleFilterEnabled;
        f.maxSplatScale=maxSplatScale; f.opacityFilterEnabled=opacityFilterEnabled; f.minOpacity=minOpacity;
        return f;
    }
};
inline bool passesFilter(const SceneFilterConfig& f,const Eigen::Vector3f& p,
                         const Eigen::Vector3f& s,float a) {
    return filterKeeps(f.cuda(),p.x(),p.y(),p.z(),s.x(),s.y(),s.z(),a);
}

struct SceneFilterStats {
    Eigen::Vector3f sceneMedian=Eigen::Vector3f::Zero();
    float sceneR50=.1f,sceneR95=1.f,sceneMaxScale99=.1f,absoluteMaxScale=.1f;
    SceneFilterConfig defaults() const {
        SceneFilterConfig f;f.cropCenter=sceneMedian;
        f.cropRadius=std::max(.1f,sceneR50); f.cropHalfExtents.setConstant(f.cropRadius);
        f.maxSplatScale=std::max(1e-3f,sceneMaxScale99);f.minOpacity=.05f;return f;
    }
    static float quantile(std::vector<float> values,float q) {
        if(values.empty()) return 0.f;
        float x=(values.size()-1)*q;size_t lo=static_cast<size_t>(x),hi=std::min(lo+1,values.size()-1);
        std::nth_element(values.begin(),values.begin()+lo,values.end());float a=values[lo];
        std::nth_element(values.begin(),values.begin()+hi,values.end());return a+(values[hi]-a)*(x-lo);
    }
    template<class Data> static SceneFilterStats from(const Data& data) {
        SceneFilterStats s;if(!data.size())return s;
        std::vector<float> values;values.reserve(data.size());
        for(int j=0;j<3;++j){values.clear();for(int i=0;i<data.xyz.rows();++i)values.push_back(data.xyz(i,j));s.sceneMedian[j]=quantile(values,.5f);}
        values.clear();for(int i=0;i<data.xyz.rows();++i)values.push_back((data.xyz.row(i).transpose()-s.sceneMedian).norm());
        s.sceneR50=quantile(values,.5f);s.sceneR95=std::max(1e-3f,quantile(values,.95f));
        values.clear();for(int i=0;i<data.scale.rows();++i)values.push_back(data.scale.row(i).maxCoeff());
        s.sceneMaxScale99=quantile(values,.99f);s.absoluteMaxScale=*std::max_element(values.begin(),values.end());return s;
    }
};
