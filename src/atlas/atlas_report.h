#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace minimalmatching
{
    struct AtlasTemplateGuides
    {
        std::vector<std::vector<std::size_t>> groups;
        std::vector<std::string> labels;
        std::string curveType;
    };

    AtlasTemplateGuides readAtlasGuides(const std::string& dir);
    bool diagnosticAtlas(const std::string& dir, const std::vector<std::string>& names, std::size_t vertices);
}
