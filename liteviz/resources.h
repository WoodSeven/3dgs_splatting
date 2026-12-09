#pragma once
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace Resources {
inline std::filesystem::path executableDirectory;
inline std::string locate(const std::string& relative) {
    for (const auto& root : std::vector<std::filesystem::path>{executableDirectory, std::filesystem::current_path(), RESOURCE_DIR}) {
        auto path = root / relative;
        if (std::filesystem::exists(path)) return path.string();
    }
    throw std::runtime_error("Runtime resource not found: " + relative);
}
}
