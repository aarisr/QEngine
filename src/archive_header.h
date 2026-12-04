#pragma once

#include <cstdint>
#include <cstdio>
#include <vector>

namespace qe_archive_header {

template <typename T>
inline void append(std::vector<char>& out, const T& value) {
    const char* bytes = reinterpret_cast<const char*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

inline void append_subs(std::vector<char>& out, const std::vector<int>& subs, uint32_t workers) {
    append(out, static_cast<uint32_t>(subs.size()));
    for (int pos : subs) append(out, static_cast<int32_t>(pos));
    append(out, workers);
}

inline bool read_subs(FILE* file, uint32_t& count, std::vector<int>& subs, uint32_t max_subs) {
    if (fread(&count, sizeof(count), 1, file) != 1 || count > max_subs) return false;
    subs.resize(count);
    for (int& pos : subs) {
        int32_t value;
        if (fread(&value, sizeof(value), 1, file) != 1) return false;
        pos = value;
    }
    return true;
}

}  // namespace qe_archive_header
