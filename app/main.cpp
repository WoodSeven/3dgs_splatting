#include <liteviz/viewer.h>

static int viewerMain(const std::vector<std::string>& args) {
    try {
#ifdef _WIN32
        wchar_t executable[32768];DWORD length=GetModuleFileNameW(nullptr,executable,32768);
        Resources::executableDirectory=std::filesystem::path(std::wstring(executable,length)).parent_path();
#else
        Resources::executableDirectory=std::filesystem::absolute(args[0]).parent_path();
#endif
        if(args.size()<2) {
            std::cout<<"Usage: viewer [scene.ply ...] [--scenes playlist.cfg] [--benchmark dir] [--force-staging]\n"
                "  --crop-sphere cx,cy,cz,r | --crop-box cx,cy,cz,hx,hy,hz (Y-up world)\n"
                "  --max-scale s --min-opacity o --no-bounds --sample-ratio r\n"
                "  --camera tx,ty,tz,distance,yaw,pitch --benchmark-bounds --verify-filters --verify-switching\n";
            return 0;
        }
        std::string benchmark;bool staging=false,playlist=false,positionalOnly=false;
        ViewerOptions options;std::vector<SceneEntry> scenes;
        for(size_t i=1;i<args.size();++i) {
            const auto& option=args[i];
            auto value=[&](){if(i+1>=args.size())throw std::runtime_error("Missing value for "+option);return args[++i];};
            if(!positionalOnly && option=="--"){positionalOnly=true;continue;}
            if(!positionalOnly && option.rfind("--",0)==0) {
                if(option=="--benchmark")benchmark=value();
                else if(option=="--force-staging")staging=true;
                else if(option=="--scenes") {
                    auto list=readSceneConfig(std::filesystem::u8path(value()));
                    scenes.insert(scenes.end(),list.begin(),list.end());playlist=true;
                }
                else if(option=="--no-bounds")setSceneOption(options,"no_bounds","true");
                else if(option=="--benchmark-bounds")options.benchmarkBounds=true;
                else if(option=="--verify-filters")options.verifyFilters=true;
                else if(option=="--verify-switching")options.verifySwitching=true;
                else {
                    std::string key=option.substr(2);std::replace(key.begin(),key.end(),'-','_');
                    if(key!="crop_sphere" && key!="crop_box" && key!="max_scale" && key!="min_opacity" && key!="sample_ratio" && key!="camera")
                        throw std::runtime_error("Unknown option: "+option);
                    setSceneOption(options,key,value());
                }
            } else {
                SceneEntry e;e.path=std::filesystem::u8path(option);e.name=e.path.filename().u8string();e.adHoc=true;scenes.push_back(e);
            }
        }
        if(scenes.empty())throw std::runtime_error("Specify a scene.ply or --scenes playlist.cfg");
        if((options.verifyFilters || options.verifySwitching) && benchmark.empty())throw std::runtime_error("Verification flags require --benchmark");
        for(auto& e:scenes)e.options=overlaySceneOptions(e.options,options);
        auto start=std::chrono::steady_clock::now();
        GaussianData data=GaussianData::load_ply(scenes[0].path.u8string().c_str(),3);
        double loadMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        LiteViewer viewer("LiteViz-GS",1280,720);
        viewer.initialize(data,scenes[0].options);
        viewer.setScenes(scenes,loadMs,playlist || scenes.size()>1);
        return viewer.run(benchmark,staging);
    }catch(const std::exception& e){std::cerr<<"LiteViz: "<<e.what()<<'\n';return 1;}
}
#ifdef _WIN32
int wmain(int argc,wchar_t** argv) {
    std::vector<std::string> args;
    for(int i=0;i<argc;++i) {
        int bytes=WideCharToMultiByte(CP_UTF8,0,argv[i],-1,nullptr,0,nullptr,nullptr);
        std::string text(bytes,'\0');WideCharToMultiByte(CP_UTF8,0,argv[i],-1,text.data(),bytes,nullptr,nullptr);
        text.pop_back();args.push_back(std::move(text));
    }
    return viewerMain(args);
}
#else
int main(int argc,char** argv){return viewerMain(std::vector<std::string>(argv,argv+argc));}
#endif
