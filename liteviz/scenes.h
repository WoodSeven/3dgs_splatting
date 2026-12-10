#pragma once
#include <liteviz/filter.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <set>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#endif

struct ViewerOptions {
    SceneFilterConfig filter;
    bool cropSet=false,scaleSet=false,opacitySet=false,noBounds=false,boundsSet=false,sampleSet=false;
    float sampleRatio=.1f;
    bool cameraSet=false,benchmarkBounds=false,verifyFilters=false,verifySwitching=false;
    Eigen::Vector3f cameraTarget=Eigen::Vector3f::Zero();
    float cameraDistance=3.f,cameraYaw=45.f,cameraPitch=20.f;
};
struct SceneEntry {
    std::string name;
    std::filesystem::path path;
    ViewerOptions options;
    bool adHoc=false;
};
inline std::string sceneTrim(const std::string& s) {
    auto a=s.find_first_not_of(" \t\r\n");
    return a==std::string::npos?"":s.substr(a,s.find_last_not_of(" \t\r\n")-a+1);
}
inline std::vector<float> sceneNumbers(const std::string& text,size_t expected) {
    std::stringstream input(text);std::string token;std::vector<float> values;
    while(std::getline(input,token,',')) {
        token=sceneTrim(token);size_t used=0;float v=std::stof(token,&used);
        if(used!=token.size() || !std::isfinite(v))throw std::runtime_error("Expected finite comma-separated numbers: "+text);
        values.push_back(v);
    }
    if(values.size()!=expected || text.empty() || text.back()==',')throw std::runtime_error("Wrong number of values: "+text);
    return values;
}
inline void setSceneOption(ViewerOptions& o,const std::string& key,const std::string& value) {
    if(key=="no_bounds") {
        if(value!="true" && value!="false")throw std::runtime_error("no_bounds must be true or false");
        o.noBounds=value=="true";o.boundsSet=true;return;
    }
    if(key=="crop_sphere" || key=="crop_box") {
        auto v=sceneNumbers(value,key=="crop_sphere"?4:6);
        for(size_t j=3;j<v.size();++j)if(v[j]<0)throw std::runtime_error("Crop radius/half extents must be nonnegative");
        o.cropSet=true;o.filter.cropShape=v.size()==4?CropShape::Sphere:CropShape::Box;
        o.filter.cropCenter=Eigen::Vector3f(v[0],v[1],v[2]);
        if(v.size()==4)o.filter.cropRadius=v[3];else o.filter.cropHalfExtents=Eigen::Vector3f(v[3],v[4],v[5]);
    } else if(key=="camera") {
        auto v=sceneNumbers(value,6);
        if(v[3]<=0 || std::abs(v[5])>85)throw std::runtime_error("Camera distance must be positive and pitch in [-85,85]");
        o.cameraSet=true;o.cameraTarget=Eigen::Vector3f(v[0],v[1],v[2]);o.cameraDistance=v[3];o.cameraYaw=v[4];o.cameraPitch=v[5];
    } else if(key=="max_scale" || key=="min_opacity" || key=="sample_ratio") {
        float v=sceneNumbers(value,1)[0];
        if(key=="max_scale"){if(v<0)throw std::runtime_error("Scale must be nonnegative");o.scaleSet=true;o.filter.maxSplatScale=v;}
        else if(key=="min_opacity"){if(v<0 || v>1)throw std::runtime_error("Opacity must be in [0,1]");o.opacitySet=true;o.filter.minOpacity=v;}
        else {if(v<=0 || v>1)throw std::runtime_error("Sampling ratio must be in (0,1]");o.sampleSet=true;o.sampleRatio=v;}
    } else throw std::runtime_error("Unknown scene option: "+key);
}
inline ViewerOptions overlaySceneOptions(ViewerOptions base,const ViewerOptions& o) {
    if(o.cropSet){base.cropSet=true;base.filter.cropShape=o.filter.cropShape;base.filter.cropCenter=o.filter.cropCenter;
        base.filter.cropRadius=o.filter.cropRadius;base.filter.cropHalfExtents=o.filter.cropHalfExtents;}
    if(o.scaleSet){base.scaleSet=true;base.filter.maxSplatScale=o.filter.maxSplatScale;}
    if(o.opacitySet){base.opacitySet=true;base.filter.minOpacity=o.filter.minOpacity;}
    if(o.boundsSet){base.boundsSet=true;base.noBounds=o.noBounds;}
    if(o.sampleSet){base.sampleSet=true;base.sampleRatio=o.sampleRatio;}
    if(o.cameraSet){base.cameraSet=true;base.cameraTarget=o.cameraTarget;base.cameraDistance=o.cameraDistance;base.cameraYaw=o.cameraYaw;base.cameraPitch=o.cameraPitch;}
    base.benchmarkBounds=o.benchmarkBounds;base.verifyFilters=o.verifyFilters;base.verifySwitching=o.verifySwitching;
    return base;
}
inline SceneFilterConfig sceneFilterOptions(const SceneFilterConfig& defaults,const ViewerOptions& o) {
    auto f=defaults;
    if(o.cropSet){f.cropEnabled=true;f.cropShape=o.filter.cropShape;f.cropCenter=o.filter.cropCenter;
        f.cropRadius=o.filter.cropRadius;f.cropHalfExtents=o.filter.cropHalfExtents;}
    if(o.scaleSet){f.scaleFilterEnabled=true;f.maxSplatScale=o.filter.maxSplatScale;}
    if(o.opacitySet){f.opacityFilterEnabled=true;f.minOpacity=o.filter.minOpacity;}
    if(o.noBounds)f.showBounds=false;
    return f;
}
inline bool isPlyPath(const std::filesystem::path& path) {
    auto ext=path.extension().u8string();std::transform(ext.begin(),ext.end(),ext.begin(),[](unsigned char c){return static_cast<char>(std::tolower(c));});
    return ext==".ply";
}
inline bool sameScenePath(const std::filesystem::path& a,const std::filesystem::path& b) {
    std::error_code ec;auto x=std::filesystem::weakly_canonical(a,ec);
    if(ec)x=std::filesystem::absolute(a).lexically_normal();
    auto y=std::filesystem::weakly_canonical(b,ec);
    if(ec)y=std::filesystem::absolute(b).lexically_normal();
#ifdef _WIN32
    return CompareStringOrdinal(x.c_str(),-1,y.c_str(),-1,TRUE)==CSTR_EQUAL;
#else
    return x==y;
#endif
}
inline std::vector<SceneEntry> readSceneConfig(const std::filesystem::path& path) {
    std::ifstream in(path);if(!in)throw std::runtime_error("Cannot open scene config: "+path.u8string());
    std::vector<SceneEntry> scenes;std::set<std::string> keys;std::string line;size_t number=0;
    auto error=[&](const std::string& message){return std::runtime_error(path.u8string()+":"+std::to_string(number)+" ["+(scenes.empty()?"":scenes.back().name)+"] "+message);};
    auto finish=[&](){if(!scenes.empty() && scenes.back().path.empty())throw error("Missing path");};
    while(std::getline(in,line)) {
        ++number;if(number==1 && line.compare(0,3,"\xef\xbb\xbf")==0)line.erase(0,3);
        line=sceneTrim(line);if(line.empty() || line[0]=='#' || line[0]==';')continue;
        if(line[0]=='[') {
            finish();if(line.back()!=']' || sceneTrim(line.substr(1,line.size()-2)).empty())throw error("Invalid section");
            SceneEntry e;e.name=sceneTrim(line.substr(1,line.size()-2));scenes.push_back(e);keys.clear();continue;
        }
        auto split=line.find('=');if(scenes.empty() || split==std::string::npos)throw error("Expected section and key = value");
        auto key=sceneTrim(line.substr(0,split)),value=sceneTrim(line.substr(split+1));
        if(!keys.insert(key).second)throw error("Duplicate key: "+key);
        try {
            if(key=="path") {
                if(value.empty())throw std::runtime_error("Empty path");
                auto target=std::filesystem::u8path(value);
                scenes.back().path=(target.is_absolute()?target:path.parent_path()/target).lexically_normal();
            } else setSceneOption(scenes.back().options,key,value);
        }catch(const std::exception& e){throw error(e.what());}
    }
    finish();if(scenes.empty())throw error("No scene sections");return scenes;
}
