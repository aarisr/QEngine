#include "archive_header.h"

#include <cstdio>
#include <vector>

int main() {
    const std::vector<int> checkpoints{8222, 8192};
    std::vector<char> header;
    qe_archive_header::append_subs(header, checkpoints, 3);

    FILE* file = tmpfile();
    if (!file) return 1;
    const bool wrote = fwrite(header.data(), 1, header.size(), file) == header.size();
    rewind(file);

    uint32_t count = 0, workers = 0;
    std::vector<int> restored;
    const bool read = wrote && qe_archive_header::read_subs(file, count, restored, 2) &&
                      fread(&workers, sizeof(workers), 1, file) == 1;
    fclose(file);
    return read && count == 2 && restored == checkpoints && workers == 3 ? 0 : 1;
}
