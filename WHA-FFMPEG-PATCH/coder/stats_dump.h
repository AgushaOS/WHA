#pragma once
#ifdef WHA_DUMP
#include <cstdio>
#include <cstdlib>
inline FILE* stats_file() {
    static FILE* f = std::fopen(std::getenv("DUMP") ? std::getenv("DUMP") : "stats.txt", "a");
    if (!f) std::abort();
    return f;
}
#endif
