#include <liteviz/viewer.h>
#include <sstream>

static std::vector<float> numbers(const std::string& text,size_t expected) {
    std::stringstream input(text);std::string token;std::vector<float> values;
    while(std::getline(input,token,',')) {
        size_t used=0;float v=std::stof(token,&used);
        if(used!=token.size() || !std::isfinite(v))throw std::runtime_error("Expected finite comma-separated numbers: "+text);
        values.push_back(v);
    }
    if(values.size()!=expected || text.empty() || text.back()==',')throw std::runtime_error("Wrong number of values: "+text);
    return values;
}
int main(int argc, char** argv) {
    try {
#ifdef _WIN32
        wchar_t executable[32768];
        DWORD length = GetModuleFileNameW(nullptr, executable, 32768);
        Resources::executableDirectory = std::filesystem::path(std::wstring(executable, length)).parent_path();
#else
        Resources::executableDirectory = std::filesystem::absolute(argv[0]).parent_path();
#endif
        if (argc < 2) {
            std::cout << "Usage: viewer <scene.ply> [--benchmark <dir>] [--force-staging]\n"
                "  --crop-sphere cx,cy,cz,r | --crop-box cx,cy,cz,hx,hy,hz (Y-up world)\n"
                "  --max-scale s --min-opacity o --no-bounds --sample-ratio r\n"
                "  --camera tx,ty,tz,distance,yaw,pitch --benchmark-bounds --verify-filters\n";
            return 0;
        }
        std::string benchmark;
        bool staging = false;
        ViewerOptions options;
        for (int i = 2; i < argc; ++i) {
            std::string option = argv[i];
            if (option == "--benchmark" && i+1 < argc) benchmark = argv[++i];
            else if (option == "--force-staging") staging = true;
            else if(option=="--no-bounds")options.noBounds=true;
            else if(option=="--benchmark-bounds")options.benchmarkBounds=true;
            else if(option=="--verify-filters")options.verifyFilters=true;
            else if(option=="--crop-sphere" || option=="--crop-box") {
                if(i+1>=argc)throw std::runtime_error("Missing crop values");
                auto v=numbers(argv[++i],option=="--crop-sphere"?4:6);
                options.cropSet=true;options.filter.cropShape=option=="--crop-sphere"?CropShape::Sphere:CropShape::Box;
                options.filter.cropCenter=Eigen::Vector3f(v[0],v[1],v[2]);
                if(v.size()==4){if(v[3]<0)throw std::runtime_error("Radius must be nonnegative");options.filter.cropRadius=v[3];}
                else {for(int j=3;j<6;++j)if(v[j]<0)throw std::runtime_error("Half extents must be nonnegative");options.filter.cropHalfExtents=Eigen::Vector3f(v[3],v[4],v[5]);}
            }
            else if(option=="--max-scale" || option=="--min-opacity" || option=="--sample-ratio") {
                if(i+1>=argc)throw std::runtime_error("Missing filter/sampling value");
                float value=numbers(argv[++i],1)[0];
                if(option=="--max-scale"){if(value<0)throw std::runtime_error("Scale must be nonnegative");options.scaleSet=true;options.filter.maxSplatScale=value;}
                else if(option=="--min-opacity"){if(value<0 || value>1)throw std::runtime_error("Opacity must be in [0,1]");options.opacitySet=true;options.filter.minOpacity=value;}
                else {if(value<=0 || value>1)throw std::runtime_error("Sampling ratio must be in (0,1]");options.sampleSet=true;options.sampleRatio=value;}
            }
            else if(option=="--camera") {
                if(i+1>=argc)throw std::runtime_error("Missing camera values");auto v=numbers(argv[++i],6);
                if(v[3]<=0 || std::abs(v[5])>85)throw std::runtime_error("Camera distance must be positive and pitch in [-85,85]");
                options.cameraSet=true;options.cameraTarget=Eigen::Vector3f(v[0],v[1],v[2]);options.cameraDistance=v[3];options.cameraYaw=v[4];options.cameraPitch=v[5];
            }
            else throw std::runtime_error("Unknown or incomplete option: " + option);
        }
        if(options.verifyFilters && benchmark.empty())throw std::runtime_error("--verify-filters requires --benchmark");
        GaussianData data = GaussianData::load_ply(argv[1], 3);
        if (data.size() == 0) throw std::runtime_error("PLY contains no Gaussians");
        LiteViewer viewer("LiteViz-GS", 1280, 720);
        viewer.initialize(data,options);
        return viewer.run(benchmark, staging);
    } catch (const std::exception& error) {
        std::cerr << "LiteViz: " << error.what() << "\n";
        return 1;
    }
}
