#include <liteviz/viewer.h>
#include <liteviz/dataloader.h>

int main(int argc, char** argv) {
    /*
    GaussianData data = GaussianData::naive_data();  // 使用内置四点

    std::shared_ptr<LiteViewer> viewer = std::make_shared<LiteViewer>("LiteViz-GS", 1280, 720);
    viewer->initialize(data);
    viewer->run();
    */

    
    //const char* ply_file = "F:/3DGS/Data/te.ply";   // 仙人掌
    const char* ply_file = "F:/3DGS/Data/2026_5_26.ply";   // 喷泉
    //const char* ply_file = "F:/3DGS/Data/clouds.ply";   // 云
    //const char* ply_file = "F:/3DGS/Data/bonsai.ply";   // 盆栽
    //const char* ply_file = "F:/3DGS/Data/Stitch.ply";   // 史迪奇
    //const char* ply_file = "F:/3DGS/Data/Tree.ply";   // 树
     
    // 如果提供了命令行参数，则使用参数中的文件
    if (argc >= 2) {
        ply_file = argv[1];
    }
    else {
        std::cout << "No PLY file specified, using default: " << ply_file << std::endl;
    }

    if (!std::filesystem::exists(ply_file)) {
        std::cerr << "File does not exist: " << ply_file << std::endl;
        return 1;
    }

    std::cout << "Loading Gaussian data from: " << ply_file << std::endl;

    // 加载完整数据（load_ply 现在返回原始完整数据，不下采样）
    GaussianData fullData = GaussianData::load_ply(ply_file, 3);

    // 创建查看器
    auto viewer = std::make_shared<LiteViewer>("LiteViz-GS", 1280, 720);

    // 初始化（传入完整数据，内部会进行初次采样）
    viewer->initialize(fullData);

    // 运行主循环
    viewer->run();
    

    return 0;
}