#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#define IMS_HAS_POSIX_MMAP 1
#else
#define IMS_HAS_POSIX_MMAP 0
#endif

namespace minimalmatching
{
    namespace detail
    {
        inline constexpr size_t kLargeMmapThresholdBytes = 4ULL * 1024ULL * 1024ULL; // 4 MiB

        inline size_t osPageSize()
        {
#if IMS_HAS_POSIX_MMAP
            static const size_t ps = []() {
                long v = sysconf(_SC_PAGESIZE);
                return (v > 0) ? static_cast<size_t>(v) : static_cast<size_t>(4096);
            }();
            return ps;
#else
            return 4096;
#endif
        }

        inline size_t roundUpToPage(size_t bytes)
        {
            const size_t ps = osPageSize();
            return (bytes + ps - 1) & ~(ps - 1);
        }

        inline void* allocateLargeRaw(size_t bytes, size_t alignment, bool& outIsMmap, size_t& outMappedBytes)
        {
            outIsMmap = false;
            outMappedBytes = 0;
            if (bytes == 0) return nullptr;

#if IMS_HAS_POSIX_MMAP
            if (bytes >= kLargeMmapThresholdBytes)
            {
                const size_t mapBytes = roundUpToPage(bytes);
                void* p = mmap(nullptr, mapBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                if (p != MAP_FAILED)
                {
                    outIsMmap = true;
                    outMappedBytes = mapBytes;
                    return p;
                }
            }
#endif
            const size_t effAlign = std::max(alignment, static_cast<size_t>(64));
            void* p = nullptr;
#if IMS_HAS_POSIX_MMAP
            if (posix_memalign(&p, effAlign, bytes) != 0)
            {
                throw std::bad_alloc();
            }
#else
            p = ::operator new(bytes, std::align_val_t{effAlign});
#endif
            return p;
        }

        inline void freeLargeRaw(void* ptr, bool isMmap, size_t mappedBytes, size_t alignment)
        {
            if (ptr == nullptr) return;
#if IMS_HAS_POSIX_MMAP
            if (isMmap)
            {
                munmap(ptr, mappedBytes);
                return;
            }
            (void)alignment;
            std::free(ptr);
#else
            (void)isMmap;
            (void)mappedBytes;
            const size_t effAlign = std::max(alignment, static_cast<size_t>(64));
            ::operator delete(ptr, std::align_val_t{effAlign});
#endif
        }
    } // namespace detail

    // RAII aligned buffer for trivially copyable numeric arrays that uses mmap/munmap
    // for allocations >= 4 MiB on POSIX so macOS/Linux reclaim physical pages immediately
    // on destruction (avoiding macOS libmalloc large-cache Peak RSS accumulation).
    template <typename T>
    class LargeBuffer
    {
        static_assert(std::is_trivially_copyable<T>::value, "LargeBuffer requires trivially copyable T");

    public:
        LargeBuffer() = default;

        explicit LargeBuffer(size_t count, bool zeroInit = false)
        {
            resize(count, zeroInit);
        }

        ~LargeBuffer()
        {
            reset();
        }

        LargeBuffer(const LargeBuffer&) = delete;
        LargeBuffer& operator=(const LargeBuffer&) = delete;

        LargeBuffer(LargeBuffer&& other) noexcept
            : data_(other.data_), size_(other.size_), isMmap_(other.isMmap_), mappedBytes_(other.mappedBytes_)
        {
            other.data_ = nullptr;
            other.size_ = 0;
            other.isMmap_ = false;
            other.mappedBytes_ = 0;
        }

        LargeBuffer& operator=(LargeBuffer&& other) noexcept
        {
            if (this != &other)
            {
                reset();
                data_ = other.data_;
                size_ = other.size_;
                isMmap_ = other.isMmap_;
                mappedBytes_ = other.mappedBytes_;
                other.data_ = nullptr;
                other.size_ = 0;
                other.isMmap_ = false;
                other.mappedBytes_ = 0;
            }
            return *this;
        }

        void reset()
        {
            detail::freeLargeRaw(data_, isMmap_, mappedBytes_, alignof(T));
            data_ = nullptr;
            size_ = 0;
            isMmap_ = false;
            mappedBytes_ = 0;
        }

        void resize(size_t count, bool zeroInit = false)
        {
            if (count == size_)
            {
                if (zeroInit && count > 0)
                {
                    std::memset(data_, 0, count * sizeof(T));
                }
                return;
            }
            reset();
            if (count == 0) return;

            const size_t bytes = count * sizeof(T);
            void* p = detail::allocateLargeRaw(bytes, alignof(T), isMmap_, mappedBytes_);
            data_ = static_cast<T*>(p);
            size_ = count;
            // MAP_ANON pages are already zero-filled by the OS; only memset small heap buffers
            if (zeroInit && !isMmap_)
            {
                std::memset(data_, 0, bytes);
            }
        }

        T* data() noexcept { return data_; }
        const T* data() const noexcept { return data_; }
        size_t size() const noexcept { return size_; }
        bool empty() const noexcept { return size_ == 0; }

        T& operator[](size_t i) noexcept { return data_[i]; }
        const T& operator[](size_t i) const noexcept { return data_[i]; }

    private:
        T* data_ = nullptr;
        size_t size_ = 0;
        bool isMmap_ = false;
        size_t mappedBytes_ = 0;
    };

    // Stateless C++17 allocator for std::vector<T, LargeMmapAllocator<T>> that routes
    // buffers >= 4 MiB through mmap/munmap on POSIX for immediate Peak RSS reclamation.
    template <typename T>
    struct LargeMmapAllocator
    {
        using value_type = T;

        LargeMmapAllocator() noexcept = default;
        template <typename U>
        LargeMmapAllocator(const LargeMmapAllocator<U>&) noexcept {}

        T* allocate(size_t n)
        {
            if (n == 0) return nullptr;
            if (n > std::numeric_limits<size_t>::max() / sizeof(T))
            {
                throw std::bad_array_new_length();
            }
            const size_t bytes = n * sizeof(T);
#if IMS_HAS_POSIX_MMAP
            if (bytes >= detail::kLargeMmapThresholdBytes)
            {
                const size_t mapBytes = detail::roundUpToPage(bytes);
                void* p = mmap(nullptr, mapBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                if (p != MAP_FAILED)
                {
                    return static_cast<T*>(p);
                }
                throw std::bad_alloc();
            }
#endif
            return static_cast<T*>(::operator new(bytes, std::align_val_t{std::max(alignof(T), static_cast<size_t>(16))}));
        }

        void deallocate(T* p, size_t n) noexcept
        {
            if (p == nullptr) return;
            const size_t bytes = n * sizeof(T);
#if IMS_HAS_POSIX_MMAP
            if (bytes >= detail::kLargeMmapThresholdBytes)
            {
                munmap(static_cast<void*>(p), detail::roundUpToPage(bytes));
                return;
            }
#endif
            ::operator delete(static_cast<void*>(p), std::align_val_t{std::max(alignof(T), static_cast<size_t>(16))});
        }

        template <typename U>
        bool operator==(const LargeMmapAllocator<U>&) const noexcept
        {
            return true;
        }
        template <typename U>
        bool operator!=(const LargeMmapAllocator<U>&) const noexcept
        {
            return false;
        }
    };
} // namespace minimalmatching
