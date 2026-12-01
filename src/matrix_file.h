#pragma once

#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hullscout {

template <class T> class MatrixFile {
  public:
    explicit MatrixFile(const std::filesystem::path& path) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("cannot open " + path.string());
        struct stat info{};
        if (fstat(fd, &info) != 0 || info.st_size < 8) {
            close(fd);
            throw std::runtime_error("invalid matrix header " + path.string());
        }
        bytes_ = info.st_size;
        void* p = mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED)
            throw std::runtime_error("cannot map " + path.string());
        std::memcpy(&rows, p, 4);
        std::memcpy(&columns, static_cast<const char*>(p) + 4, 4);
        const size_t items = (bytes_ - 8) / sizeof(T);
        if (rows <= 0 || columns <= 0 || (bytes_ - 8) % sizeof(T) ||
            items / columns != size_t(rows) || items % columns) {
            munmap(p, bytes_);
            throw std::runtime_error("matrix dimensions do not match file size " + path.string());
        }
        mapped_ = p;
        values_ = reinterpret_cast<const T*>(static_cast<const char*>(p) + 8);
    }

    MatrixFile(const MatrixFile&) = delete;
    ~MatrixFile() { munmap(mapped_, bytes_); }
    const T* data() const noexcept { return values_; }
    const T* operator[](int i) const noexcept { return values_ + size_t(i) * columns; }

    int32_t rows = 0, columns = 0;

  private:
    void* mapped_ = nullptr;
    size_t bytes_ = 0;
    const T* values_ = nullptr;
};

} // namespace hullscout
