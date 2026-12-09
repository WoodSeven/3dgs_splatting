#include <liteviz/viewer.h>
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
            std::cout << "Usage: viewer <scene.ply> [--benchmark <output-directory>] [--force-staging]\n";
            return 0;
        }
        std::string benchmark;
        bool staging = false;
        for (int i = 2; i < argc; ++i) {
            std::string option = argv[i];
            if (option == "--benchmark" && i+1 < argc) benchmark = argv[++i];
            else if (option == "--force-staging") staging = true;
            else throw std::runtime_error("Unknown or incomplete option: " + option);
        }
        GaussianData data = GaussianData::load_ply(argv[1], 3);
        if (data.size() == 0) throw std::runtime_error("PLY contains no Gaussians");
        LiteViewer viewer("LiteViz-GS", 1280, 720);
        viewer.initialize(data);
        return viewer.run(benchmark, staging);
    } catch (const std::exception& error) {
        std::cerr << "LiteViz: " << error.what() << "\n";
        return 1;
    }
}
