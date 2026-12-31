#pragma once

#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <fftw3.h>
#ifdef __linux__
#include <unistd.h>
#endif

namespace wha_internal {

inline std::mutex &fftw_plan_mutex() {
    static std::mutex m;
    return m;
}

inline void preload_fftw_wisdom() {
    static std::once_flag once;
    std::call_once(once, []() {
        auto try_import = [](const char *p) {
            if (p && p[0] != '\0' && std::ifstream(p, std::ios::binary).good()) {
                fftwf_import_wisdom_from_filename(p);
            }
        };
        /* Accumulate wisdom from all available sources so both encoder and
           decoder FFTW plans benefit from FFTW_MEASURE wisdom even if CWD
           only has an encoder-generated fftw_wisdom.dat. */
        try_import(std::getenv("WHA_FFTW_WISDOM"));
        static const char *candidates[] = {
            "fftw_wisdom.dat",
            "coder/fftw_wisdom.dat",
            "decoder/fftw_wisdom.dat",
            "/usr/local/share/wha/fftw_wisdom.dat",
            "/usr/share/wha/fftw_wisdom.dat",
        };
        for (const char *p : candidates)
            try_import(p);
#ifdef __linux__
        char exe[4096];
        const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe));
        if (n > 0 && n < static_cast<ssize_t>(sizeof(exe))) {
            std::string dir(exe, static_cast<size_t>(n));
            const size_t slash = dir.rfind('/');
            if (slash != std::string::npos) {
                dir.resize(slash + 1);
                try_import((dir + "fftw_wisdom.dat").c_str());
            }
        }
#endif
    });
}

} // namespace wha_internal
