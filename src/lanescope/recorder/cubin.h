#pragma once

#include <cxxabi.h>
#include <elf.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace lanescope {

// Return the output lines of a program that reads `names`, one per line, or none if it fails.
// The files in place of pipes keep the two sides from waiting for each other. The program runs
// without LD_PRELOAD, which would load the recorder into it.
inline std::vector<std::string> ProgramLines(const std::vector<const char*>& command,
                                             const std::vector<std::string>& names) {
    std::vector<std::string> lines;
    FILE* given = std::tmpfile();
    FILE* taken = std::tmpfile();
    if (given != nullptr && taken != nullptr) {
        for (const std::string& name : names) {
            std::fprintf(given, "%s\n", name.c_str());
        }
        std::fflush(given);
        std::rewind(given);
        std::vector<char*> arguments;
        for (const char* argument : command) {
            arguments.push_back(const_cast<char*>(argument));
        }
        arguments.push_back(nullptr);
        std::vector<char*> variables;
        for (char** variable = environ; *variable != nullptr; ++variable) {
            if (std::strncmp(*variable, "LD_PRELOAD=", 11) != 0) {
                variables.push_back(*variable);
            }
        }
        variables.push_back(nullptr);
        posix_spawn_file_actions_t files;
        posix_spawn_file_actions_init(&files);
        posix_spawn_file_actions_adddup2(&files, fileno(given), STDIN_FILENO);
        posix_spawn_file_actions_adddup2(&files, fileno(taken), STDOUT_FILENO);
        posix_spawn_file_actions_addopen(&files, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
        pid_t child = 0;
        int status = -1;
        if (posix_spawnp(&child, arguments[0], &files, nullptr, arguments.data(), variables.data()) == 0) {
            while (waitpid(child, &status, 0) < 0 && errno == EINTR) {
            }
        }
        posix_spawn_file_actions_destroy(&files);
        if (status == 0) {
            std::rewind(taken);
            std::string line;
            for (int c = std::fgetc(taken); c != EOF; c = std::fgetc(taken)) {
                if (c == '\n') {
                    lines.push_back(line);
                    line.clear();
                } else {
                    line += static_cast<char>(c);
                }
            }
        }
    }
    for (FILE* file : {given, taken}) {
        if (file != nullptr) {
            std::fclose(file);
        }
    }
    return lines.size() == names.size() ? lines : std::vector<std::string>();
}

// Return whether the C++ form of one of the mangled names holds `text`, read by the first
// demangler of the machine that knows it. __cxa_demangle of GCC gives up on names longer than
// 1,024 characters, as c++filt does without its option.
inline bool LongNameHolds(const std::vector<std::string>& names, const std::string& text) {
    static const std::vector<const char*> kDemanglers[] = {
        {"c++filt", "--no-recursion-limit"}, {"llvm-cxxfilt"}, {"cu++filt"}};
    for (const auto& command : kDemanglers) {
        const std::vector<std::string> lines = ProgramLines(command, names);
        if (!lines.empty() && lines[0].compare(0, 2, "_Z") != 0) {
            return std::any_of(lines.begin(), lines.end(), [&](const std::string& line) {
                return line.find(text) != std::string::npos;
            });
        }
    }
    return false;
}

// Return whether one of the mangled kernel names, or its C++ form, holds `text`.
inline bool AnyNameHolds(const std::vector<std::string>& names, const std::string& text) {
    std::vector<std::string> refused;
    for (const std::string& name : names) {
        if (name.find(text) != std::string::npos) {
            return true;
        }
        int status = 0;
        char* readable = abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status);
        const bool holds = status == 0 && std::string_view(readable).find(text) != std::string_view::npos;
        std::free(readable);
        if (holds) {
            return true;
        }
        if (status != 0 && name.compare(0, 2, "_Z") == 0) {
            refused.push_back(name);
        }
    }
    return !refused.empty() && LongNameHolds(refused, text);
}

inline bool NameHolds(std::string_view name, const std::string& text) {
    return AnyNameHolds({std::string(name)}, text);
}

// Call `visit` with the name of each function of an ELF cubin. Returns false for a cubin that
// the walk cannot read.
template <typename Visit>
bool ForEachFunctionName(const void* cubin, size_t size, Visit visit) {
    const auto* bytes = static_cast<const unsigned char*>(cubin);
    Elf64_Ehdr header;
    if (bytes == nullptr || size < sizeof(header)) {
        return false;
    }
    std::memcpy(&header, bytes, sizeof(header));
    if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 || header.e_ident[EI_CLASS] != ELFCLASS64 ||
        header.e_shentsize != sizeof(Elf64_Shdr) || header.e_shoff > size ||
        header.e_shnum > (size - header.e_shoff) / sizeof(Elf64_Shdr)) {
        return false;
    }
    std::vector<Elf64_Shdr> sections(header.e_shnum);
    std::memcpy(sections.data(), bytes + header.e_shoff, sections.size() * sizeof(Elf64_Shdr));
    bool walked = false;
    for (const Elf64_Shdr& table : sections) {
        if (table.sh_type != SHT_SYMTAB) {
            continue;
        }
        if (table.sh_entsize != sizeof(Elf64_Sym) || table.sh_link >= sections.size()) {
            return false;
        }
        const Elf64_Shdr& names = sections[table.sh_link];
        if (table.sh_offset > size || table.sh_size > size - table.sh_offset || names.sh_offset > size ||
            names.sh_size > size - names.sh_offset) {
            return false;
        }
        const char* strings = reinterpret_cast<const char*>(bytes + names.sh_offset);
        for (uint64_t at = 0; at + sizeof(Elf64_Sym) <= table.sh_size; at += sizeof(Elf64_Sym)) {
            Elf64_Sym symbol;
            std::memcpy(&symbol, bytes + table.sh_offset + at, sizeof(symbol));
            if (ELF64_ST_TYPE(symbol.st_info) != STT_FUNC || symbol.st_name >= names.sh_size) {
                continue;
            }
            const char* name = strings + symbol.st_name;
            visit(std::string_view(name, strnlen(name, names.sh_size - symbol.st_name)));
        }
        walked = true;
    }
    return walked;
}

// Return whether the name of a function in an ELF cubin, or its C++ form, holds `text`. A
// cubin that the search cannot read counts as one that holds it, which keeps its module patched.
inline bool NamesFunction(const void* cubin, size_t size, const std::string& text) {
    std::vector<std::string> names;
    const bool walked =
        ForEachFunctionName(cubin, size, [&](std::string_view name) { names.emplace_back(name); });
    return !walked || AnyNameHolds(names, text);
}

}  // namespace lanescope
