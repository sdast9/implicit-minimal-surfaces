#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/evp.h>
#endif

namespace minimalmatching
{
    // Hash precisely the bytes supplied to the SSM1 parser, in the same pass.
    // Reopening the path could bind the scores to a different file after replacement.
    class ModelReader
    {
        std::ifstream stream;
#ifdef __APPLE__
        CC_SHA256_CTX context{};
#else
        std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context{EVP_MD_CTX_new(), EVP_MD_CTX_free};
#endif
        static void check(bool ok)
        {
            if (!ok) throw std::runtime_error("Failed computing atlas file SHA-256");
        }

    public:
        explicit ModelReader(const std::string& path) : stream(path, std::ios::binary)
        {
            if (!stream) throw std::runtime_error("Failed to open atlas file " + path);
#ifdef __APPLE__
            check(CC_SHA256_Init(&context) == 1);
#else
            check(context && EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) == 1);
#endif
        }

        void read(char* dst, std::streamsize bytes)
        {
            if (bytes < 0 || !stream.read(dst, bytes))
                throw std::runtime_error("Truncated atlas file");
#ifdef __APPLE__
            // CommonCrypto takes a 32-bit length, including on 64-bit builds.
            while (bytes > 0)
            {
                const auto n = static_cast<CC_LONG>(std::min<std::streamsize>(bytes, 1 << 30));
                check(CC_SHA256_Update(&context, dst, n) == 1);
                dst += n;
                bytes -= n;
            }
#else
            check(EVP_DigestUpdate(context.get(), dst, static_cast<size_t>(bytes)) == 1);
#endif
        }

        std::string finish()
        {
            if (stream.peek() != std::char_traits<char>::eof() || !stream.eof() || stream.bad())
                throw std::runtime_error("Unexpected trailing bytes or read error in atlas file");
            unsigned char digest[32];
#ifdef __APPLE__
            check(CC_SHA256_Final(digest, &context) == 1);
#else
            unsigned int size = 0;
            check(EVP_DigestFinal_ex(context.get(), digest, &size) == 1 && size == sizeof(digest));
#endif
            std::ostringstream out;
            for (unsigned char byte : digest)
                out << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(byte);
            return out.str();
        }

        static std::string fileDigest(const std::filesystem::path& path)
        {
            ModelReader reader(path.string());
            std::array<char, 65536> buffer;
            for (auto remaining = std::filesystem::file_size(path); remaining; )
            {
                const auto n = std::min<std::uintmax_t>(remaining, buffer.size());
                reader.read(buffer.data(), static_cast<std::streamsize>(n));
                remaining -= n;
            }
            return reader.finish();
        }
    };
}
