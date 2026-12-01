// RCJITInject.cpp — single-file injector for RuntimeCompatJIT (Windows x64)
// Build: Visual Studio 2022/2026, Console App, platform x64, Unicode
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include <TlHelp32.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <algorithm>
#include <cstdint>

struct Config {
    std::wstring dllPath;
    std::vector<std::wstring> processNames;
    std::wstring parentName;
    std::wstring launchPath;
    std::wstring cwd;
    DWORD pid = 0;
    DWORD timeoutSec = 120;
    int retryCount = 80;
    int retryMs = 25;
    bool ignoreExisting = false;
    bool waitMode = false;
    bool waitFreeze = false;
    bool launchMode = false;
};

static Config g_cfg;
static FILE* g_log = nullptr;

// Безопасная запись лога (не падает без консоли)
static void Log(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    SYSTEMTIME st{};
    GetLocalTime(&st);
    char line[1200];
    snprintf(line, sizeof(line), "[%02u:%02u:%02u.%03u] %s\n",
        st.wHour, st.wMinute, st.wSecond, st.wMilliseconds, buf);

    // 1. Сначала пишем в файл (чтобы если что-то упадет, мы знали где)
    if (g_log) {
        fputs(line, g_log);
        fflush(g_log);
    }

    // 2. Безопасно пишем в консоль, только если она есть
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut != NULL && hOut != INVALID_HANDLE_VALUE) {
        DWORD written = 0;
        WriteFile(hOut, line, (DWORD)strlen(line), &written, NULL);
    }
}

static std::string LastErrorText(DWORD e) {
    char* msg = nullptr;
    FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, e, 0, reinterpret_cast<LPSTR>(&msg), 0, nullptr);
    std::string out = msg ? msg : "";
    if (msg) LocalFree(msg);
    while (!out.empty() && (out.back() == '\r' || out.back() == '\n' || out.back() == ' ')) out.pop_back();
    return out;
}

static std::wstring ExeDir() {
    wchar_t path[MAX_PATH]{};
    DWORD n = GetModuleFileNameW(nullptr, path, MAX_PATH);
    if (!n || n >= MAX_PATH) return L".\\";
    std::wstring s(path, n);
    size_t pos = s.find_last_of(L"\\/");
    if (pos != std::wstring::npos) return s.substr(0, pos + 1);
    return L".\\";
}

static std::wstring FullPath(const std::wstring& path) {
    wchar_t buf[MAX_PATH]{};
    DWORD n = GetFullPathNameW(path.c_str(), MAX_PATH, buf, nullptr);
    if (!n || n >= MAX_PATH) return path;
    return buf;
}

static bool EnableDebugPrivilege() {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return false;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    if (!LookupPrivilegeValueW(nullptr, SE_DEBUG_NAME, &tp.Privileges[0].Luid)) { CloseHandle(tok); return false; }
    BOOL ok = AdjustTokenPrivileges(tok, FALSE, &tp, sizeof(tp), nullptr, nullptr);
    DWORD err = GetLastError();
    CloseHandle(tok);
    return ok && err != ERROR_NOT_ALL_ASSIGNED;
}

static bool FileExists(const std::wstring& p) {
    return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES;
}

static std::wstring GetIniStr(const wchar_t* ini, const wchar_t* key, const wchar_t* def = L"") {
    wchar_t buf[1024]{};
    GetPrivateProfileStringW(L"inject", key, def, buf, 1024, ini);
    return buf;
}

static int GetIniInt(const wchar_t* ini, const wchar_t* key, int def) {
    return GetPrivateProfileIntW(L"inject", key, def, ini);
}

static std::vector<std::wstring> SplitNames(const std::wstring& s) {
    std::vector<std::wstring> out;
    std::wstring cur;
    for (wchar_t c : s) {
        if (c == L';' || c == L',' || c == L'|') {
            while (!cur.empty() && (cur.back() == L' ' || cur.back() == L'\t')) cur.pop_back();
            size_t i = 0;
            while (i < cur.size() && (cur[i] == L' ' || cur[i] == L'\t')) ++i;
            if (i < cur.size()) out.push_back(cur.substr(i));
            cur.clear();
        }
        else {
            cur.push_back(c);
        }
    }
    while (!cur.empty() && (cur.back() == L' ' || cur.back() == L'\t')) cur.pop_back();
    size_t i = 0;
    while (i < cur.size() && (cur[i] == L' ' || cur[i] == L'\t')) ++i;
    if (i < cur.size()) out.push_back(cur.substr(i));
    return out;
}

static void LoadIniDefaults() {
    std::wstring ini = ExeDir() + L"rcjit_inject.ini";
    if (!FileExists(ini)) return;

    Log("Loading config: rcjit_inject.ini");

    std::wstring dll = GetIniStr(ini.c_str(), L"Dll", L"RuCoJIT.dll");
    if (!dll.empty()) g_cfg.dllPath = dll;

    std::wstring procs = GetIniStr(ini.c_str(), L"Process", L"");
    if (!procs.empty()) g_cfg.processNames = SplitNames(procs);

    g_cfg.parentName = GetIniStr(ini.c_str(), L"ParentName", L"");
    g_cfg.timeoutSec = static_cast<DWORD>(GetIniInt(ini.c_str(), L"TimeoutSec", static_cast<int>(g_cfg.timeoutSec)));
    g_cfg.retryCount = GetIniInt(ini.c_str(), L"RetryCount", g_cfg.retryCount);
    g_cfg.retryMs = GetIniInt(ini.c_str(), L"RetryMs", g_cfg.retryMs);
    g_cfg.ignoreExisting = GetIniInt(ini.c_str(), L"IgnoreExisting", g_cfg.ignoreExisting ? 1 : 0) != 0;
    g_cfg.waitFreeze = GetIniInt(ini.c_str(), L"WaitFreeze", g_cfg.waitFreeze ? 1 : 0) != 0;

    std::wstring launch = GetIniStr(ini.c_str(), L"Launch", L"");
    if (!launch.empty()) {
        g_cfg.launchPath = launch;
        g_cfg.launchMode = true;
    }
    g_cfg.cwd = GetIniStr(ini.c_str(), L"Cwd", L"");

    if (!g_cfg.processNames.empty() && !g_cfg.launchMode && g_cfg.pid == 0)
        g_cfg.waitMode = true;
}

struct ProcInfo {
    DWORD pid = 0;
    DWORD parent = 0;
    std::wstring name;
};

static std::vector<ProcInfo> SnapshotProcesses() {
    std::vector<ProcInfo> list;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return list;
    PROCESSENTRY32W pe{ sizeof(pe) };
    if (Process32FirstW(snap, &pe)) {
        do {
            ProcInfo pi;
            pi.pid = pe.th32ProcessID;
            pi.parent = pe.th32ParentProcessID;
            pi.name = pe.szExeFile;
            list.push_back(std::move(pi));
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    return list;
}

static bool NameMatches(const std::wstring& name, const std::vector<std::wstring>& names) {
    for (const auto& n : names)
        if (_wcsicmp(name.c_str(), n.c_str()) == 0) return true;
    return false;
}

static DWORD FindPid(const std::vector<std::wstring>& names, DWORD ignorePid, const std::wstring& parentName) {
    auto list = SnapshotProcesses();
    for (const auto& p : list) {
        if (ignorePid && p.pid == ignorePid) continue;
        if (!NameMatches(p.name, names)) continue;
        if (!parentName.empty()) {
            std::wstring pn;
            for (const auto& q : list)
                if (q.pid == p.parent) { pn = q.name; break; }
            if (_wcsicmp(pn.c_str(), parentName.c_str()) != 0) continue;
        }
        return p.pid;
    }
    return 0;
}

static bool ModulePresent(DWORD pid, const wchar_t* moduleLeaf) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid);
    if (snap == INVALID_HANDLE_VALUE) return false;
    MODULEENTRY32W me{ sizeof(me) };
    bool found = false;
    if (Module32FirstW(snap, &me)) {
        do {
            if (_wcsicmp(me.szModule, moduleLeaf) == 0) { found = true; break; }
        } while (Module32NextW(snap, &me));
    }
    CloseHandle(snap);
    return found;
}

static HMODULE RemoteModuleBase(DWORD pid, const wchar_t* moduleLeaf) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid);
    if (snap == INVALID_HANDLE_VALUE) return nullptr;
    MODULEENTRY32W me{ sizeof(me) };
    HMODULE base = nullptr;
    if (Module32FirstW(snap, &me)) {
        do {
            if (_wcsicmp(me.szModule, moduleLeaf) == 0) { base = me.hModule; break; }
        } while (Module32NextW(snap, &me));
    }
    CloseHandle(snap);
    return base;
}

static std::wstring LeafName(const std::wstring& path) {
    size_t pos = path.find_last_of(L"\\/");
    return (pos == std::wstring::npos) ? path : path.substr(pos + 1);
}

static bool GetExportRvaFromFile(const std::wstring& dllPath, const char* exportName, DWORD& rvaOut) {
    HANDLE hFile = CreateFileW(dllPath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(hFile, &size) || size.QuadPart < (LONGLONG)sizeof(IMAGE_DOS_HEADER) || size.QuadPart > 0x40000000LL) {
        CloseHandle(hFile); return false;
    }
    std::vector<uint8_t> data(static_cast<size_t>(size.QuadPart));
    DWORD read = 0;
    bool ok = ReadFile(hFile, data.data(), (DWORD)data.size(), &read, nullptr) != FALSE && read == data.size();
    CloseHandle(hFile);
    if (!ok) return false;

    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(data.data());
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    if ((size_t)dos->e_lfanew + sizeof(IMAGE_NT_HEADERS64) > data.size()) return false;
    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(data.data() + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return false;

    const auto& expDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
    if (!expDir.VirtualAddress || !expDir.Size) return false;

    auto rvaToOff = [&](DWORD rva) -> DWORD {
        auto* sec = IMAGE_FIRST_SECTION(nt);
        for (WORD i = 0; i < nt->FileHeader.NumberOfSections; ++i) {
            const DWORD va = sec[i].VirtualAddress;
            const DWORD vs = sec[i].Misc.VirtualSize;
            if (rva >= va && rva < va + vs) {
                const DWORD d = rva - va;
                if (d < sec[i].SizeOfRawData) return sec[i].PointerToRawData + d;
            }
        }
        return 0;
        };

    DWORD expOff = rvaToOff(expDir.VirtualAddress);
    if (!expOff || expOff + sizeof(IMAGE_EXPORT_DIRECTORY) > data.size()) return false;
    auto* exp = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(data.data() + expOff);

    DWORD namesOff = rvaToOff(exp->AddressOfNames);
    DWORD ordsOff = rvaToOff(exp->AddressOfNameOrdinals);
    DWORD funcsOff = rvaToOff(exp->AddressOfFunctions);
    if (!namesOff || !ordsOff || !funcsOff) return false;

    for (DWORD i = 0; i < exp->NumberOfNames; ++i) {
        if (namesOff + (i + 1) * sizeof(DWORD) > data.size() || ordsOff + (i + 1) * sizeof(WORD) > data.size()) return false;
        const DWORD nameRva = *reinterpret_cast<const DWORD*>(data.data() + namesOff + i * sizeof(DWORD));
        const DWORD nameOff = rvaToOff(nameRva);
        if (!nameOff || nameOff >= data.size()) continue;
        const char* name = reinterpret_cast<const char*>(data.data() + nameOff);
        const size_t maxLen = data.size() - nameOff;
        if (strnlen(name, maxLen) >= maxLen) continue;
        if (std::strcmp(name, exportName) != 0) continue;
        const WORD ord = *reinterpret_cast<const WORD*>(data.data() + ordsOff + i * sizeof(WORD));
        if (funcsOff + (size_t)(ord + 1) * sizeof(DWORD) > data.size()) return false;
        rvaOut = *reinterpret_cast<const DWORD*>(data.data() + funcsOff + ord * sizeof(DWORD));
        return true;
    }
    return false;
}

typedef BOOL(WINAPI* IsWow64Process2_t)(HANDLE, USHORT*, USHORT*);

// GetModuleHandleW формально может вернуть NULL, а контракт GetProcAddress требует
// валидный (ненулевой) описатель модуля — поэтому явная проверка.
// На практике NULL здесь невозможен: kernel32.dll статически импортируется этим же
// exe-файлом и всегда отображена в адресное пространство процесса.
static IsWow64Process2_t ResolveIsWow64Process2() {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!k32) return nullptr;
    return reinterpret_cast<IsWow64Process2_t>(GetProcAddress(k32, "IsWow64Process2"));
}

static bool ProcessIsX64(HANDLE hProcess, bool* outX64) {
    // IsWow64Process2 (Win10 1709+) reports the real process/native machine types and is the
    // only reliable way to tell "x64 process" apart from "x64 process emulated on ARM64
    // Windows" - plain IsWow64Process reports the latter as WOW64 too, which would otherwise
    // be misread as "not x64" and refuse to inject on ARM64 machines running the game via xtajit.
    static IsWow64Process2_t pIsWow64Process2 = ResolveIsWow64Process2();
    if (pIsWow64Process2) { // NULL => старая ОС без IsWow64Process2, идём в fallback ниже
        USHORT processMachine = IMAGE_FILE_MACHINE_UNKNOWN, nativeMachine = IMAGE_FILE_MACHINE_UNKNOWN;
        if (!pIsWow64Process2(hProcess, &processMachine, &nativeMachine)) return false;
        const USHORT effective = (processMachine == IMAGE_FILE_MACHINE_UNKNOWN) ? nativeMachine : processMachine;
        *outX64 = (effective == IMAGE_FILE_MACHINE_AMD64);
        return true;
    }
    // Fallback for systems without IsWow64Process2 (older than Windows 10 1709).
    BOOL wow = FALSE;
    if (!IsWow64Process(hProcess, &wow)) return false;
#if defined(_WIN64)
    SYSTEM_INFO si{};
    GetNativeSystemInfo(&si);
    if (si.wProcessorArchitecture != PROCESSOR_ARCHITECTURE_AMD64) { *outX64 = false; return true; }
    *outX64 = !wow;
#else
    *outX64 = false;
#endif
    return true;
}

static bool LocalDllLoadTest(const std::wstring& dllPath) {
    Log("Local export check (PE parse, no DllMain)...");
    DWORD rva = 0;
    if (!GetExportRvaFromFile(dllPath, "RuntimeCompatJIT_Initialize", rva)) {
        Log("Export RuntimeCompatJIT_Initialize NOT FOUND in %ls", dllPath.c_str());
        return false;
    }
    Log("Export RuntimeCompatJIT_Initialize found at RVA 0x%lX.", rva);
    return true;
}

static bool RemoteCallInitialize(HANDLE hProcess, DWORD pid, const std::wstring& dllPath) {
    const std::wstring leaf = LeafName(dllPath);
    HMODULE remoteBase = RemoteModuleBase(pid, leaf.c_str());
    if (!remoteBase) { Log("RemoteCallInitialize: module not listed in target."); return false; }

    DWORD rva = 0;
    if (!GetExportRvaFromFile(dllPath, "RuntimeCompatJIT_Initialize", rva)) {
        Log("Cannot compute export RVA from %ls", dllPath.c_str()); return false;
    }

    auto remoteInit = reinterpret_cast<LPTHREAD_START_ROUTINE>(reinterpret_cast<uintptr_t>(remoteBase) + rva);
    Log("Remote init at %p (base=%p + rva=0x%lX)", (void*)remoteInit, (void*)remoteBase, rva);

    HANDLE th = CreateRemoteThread(hProcess, nullptr, 0, remoteInit, nullptr, 0, nullptr);
    if (!th) {
        DWORD e = GetLastError();
        Log("CreateRemoteThread for init failed (0x%08lX): %s", e, LastErrorText(e).c_str()); return false;
    }
    WaitForSingleObject(th, 15000);
    DWORD code = 0;
    GetExitCodeThread(th, &code);
    CloseHandle(th);
    Log("Remote RuntimeCompatJIT_Initialize returned %lu", code);
    return code != 0;
}

static bool InjectLoadLibrary(HANDLE hProcess, const std::wstring& dllPath) {
    const SIZE_T bytes = (dllPath.size() + 1) * sizeof(wchar_t);
    void* remote = VirtualAllocEx(hProcess, nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!remote) { DWORD e = GetLastError(); Log("VirtualAllocEx failed (0x%08lX): %s", e, LastErrorText(e).c_str()); return false; }

    SIZE_T written = 0;
    if (!WriteProcessMemory(hProcess, remote, dllPath.c_str(), bytes, &written) || written != bytes) {
        DWORD e = GetLastError();
        VirtualFreeEx(hProcess, remote, 0, MEM_RELEASE);
        Log("WriteProcessMemory failed (0x%08lX): %s", e, LastErrorText(e).c_str()); return false;
    }

    // kernel32.dll всегда загружена в процесс, но контракт GetProcAddress (параметр
    // hModule помечен _In_) требует ненулевой описатель — проверяем явно.
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!k32) { VirtualFreeEx(hProcess, remote, 0, MEM_RELEASE); Log("GetModuleHandleW(kernel32.dll) failed"); return false; }

    auto* loadLib = reinterpret_cast<LPTHREAD_START_ROUTINE>(GetProcAddress(k32, "LoadLibraryW"));
    if (!loadLib) { VirtualFreeEx(hProcess, remote, 0, MEM_RELEASE); Log("GetProcAddress(LoadLibraryW) failed"); return false; }

    HANDLE th = CreateRemoteThread(hProcess, nullptr, 0, loadLib, remote, 0, nullptr);
    if (!th) {
        DWORD e = GetLastError();
        VirtualFreeEx(hProcess, remote, 0, MEM_RELEASE);
        Log("CreateRemoteThread failed (0x%08lX): %s", e, LastErrorText(e).c_str()); return false;
    }

    DWORD wait = WaitForSingleObject(th, 20000);
    if (wait != WAIT_OBJECT_0) {
        Log("LoadLibrary remote thread wait timed out / failed (%lu)", wait);
        CloseHandle(th); VirtualFreeEx(hProcess, remote, 0, MEM_RELEASE); return false;
    }

    DWORD code = 0;
    GetExitCodeThread(th, &code);
    CloseHandle(th);
    VirtualFreeEx(hProcess, remote, 0, MEM_RELEASE);

    if (!code) {
        Log("LoadLibraryW returned NULL in target (path / deps / arch mismatch)."); return false;
    }
    Log("LoadLibraryW OK, remote HMODULE=0x%p", reinterpret_cast<void*>(static_cast<uintptr_t>(code)));
    return true;
}

static HANDLE OpenTarget(DWORD pid) {
    return OpenProcess(PROCESS_CREATE_THREAD | PROCESS_QUERY_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION |
        PROCESS_VM_OPERATION | PROCESS_VM_WRITE | PROCESS_VM_READ | PROCESS_SUSPEND_RESUME,
        FALSE, pid);
}

struct FrozenThreads {
    std::vector<HANDLE> handles;
    ~FrozenThreads() { Resume(); }
    void Resume() {
        for (HANDLE h : handles) {
            while (ResumeThread(h) > 1) {}
            CloseHandle(h);
        }
        handles.clear();
    }
};

static int SuspendAllThreads(DWORD pid, FrozenThreads& out) {
    out.Resume();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return 0;

    const DWORD self = GetCurrentThreadId();
    THREADENTRY32 te{ sizeof(te) };
    int n = 0;
    if (Thread32First(snap, &te)) {
        do {
            if (te.th32OwnerProcessID != pid || te.th32ThreadID == self) continue;
            HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_QUERY_INFORMATION, FALSE, te.th32ThreadID);
            if (!th) continue;
            DWORD prev = SuspendThread(th);
            if (prev == static_cast<DWORD>(-1)) { CloseHandle(th); continue; }
            out.handles.push_back(th);
            ++n;
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
    return n;
}

static bool InjectWithRetry(DWORD pid, const std::wstring& dllPath) {
    const std::wstring leaf = LeafName(dllPath);

    if (ModulePresent(pid, leaf.c_str())) {
        Log("Module already present in PID %lu — calling Initialize only.", pid);
        HANDLE h = OpenTarget(pid);
        if (!h) { DWORD e = GetLastError(); Log("OpenProcess failed (0x%08lX): %s", e, LastErrorText(e).c_str()); return false; }
        bool initOk = false;
        for (int attempt = 0; attempt < 10 && !initOk; ++attempt) {
            initOk = RemoteCallInitialize(h, pid, dllPath);
            if (!initOk) { Log("Initialize attempt %d/10 failed, retrying...", attempt + 1); Sleep(50); }
        }
        CloseHandle(h);
        return initOk;
    }

    for (int i = 0; i < g_cfg.retryCount; ++i) {
        HANDLE h = OpenTarget(pid);
        if (!h) {
            const DWORD e = GetLastError(); // LastErrorText() внутри перезаписывает last-error — сохраняем код сразу
            if (i == 0 || (i + 1) % 10 == 0) {
                Log("OpenProcess attempt %d failed (0x%08lX): %s", i + 1, e, LastErrorText(e).c_str());
            }
            Sleep(static_cast<DWORD>(g_cfg.retryMs));
            continue;
        }

        bool x64 = false;
        if (ProcessIsX64(h, &x64) && !x64) { Log("Target process is not x64."); CloseHandle(h); return false; }

        if (!InjectLoadLibrary(h, dllPath)) { CloseHandle(h); Sleep(static_cast<DWORD>(g_cfg.retryMs)); continue; }

        for (int c = 0; c < 20; ++c) { if (ModulePresent(pid, leaf.c_str())) break; Sleep(15); }

        bool initOk = false;
        for (int attempt = 0; attempt < 10 && !initOk; ++attempt) {
            initOk = RemoteCallInitialize(h, pid, dllPath);
            if (!initOk) { Log("Initialize attempt %d/10 failed, retrying...", attempt + 1); Sleep(50); }
        }
        CloseHandle(h);

        if (!initOk) { Log("ERROR: RuntimeCompatJIT_Initialize failed in target after 10 attempts."); return false; }
        Log("RuntimeCompatJIT_Initialize OK.");
        return true;
    }

    Log("Inject failed for PID %lu after %d attempts.", pid, g_cfg.retryCount);
    return false;
}

static DWORD WaitForTarget(DWORD ignorePid) {
    const DWORD timeoutMs = (g_cfg.timeoutSec == 0) ? INFINITE : g_cfg.timeoutSec * 1000u;
    const ULONGLONG start = GetTickCount64();

    std::string names;
    for (size_t i = 0; i < g_cfg.processNames.size(); ++i) {
        if (i) names += ", ";
        char n[260] = { 0 }; // <-- ВАЖНО: зануляем буфер
        if (WideCharToMultiByte(CP_UTF8, 0, g_cfg.processNames[i].c_str(), -1, n, sizeof(n), nullptr, nullptr) > 0) {
            names += n;
        }
    }
    Log("Waiting for process [%s]%s ...", names.c_str(), g_cfg.parentName.empty() ? "" : " (filtered by parent)");

    for (;;) {
        DWORD pid = FindPid(g_cfg.processNames, ignorePid, g_cfg.parentName);
        if (pid) return pid;

        if (timeoutMs != INFINITE) {
            const ULONGLONG elapsed = GetTickCount64() - start;
            if (elapsed >= timeoutMs) return 0;
        }
        // Short poll: the target's main thread can run CPUID-based feature checks within the
        // first instructions after creation, so a coarser interval widens the unprotected window
        // (use --launch / Launch= instead of --wait when you control how the game is started -
        // CREATE_SUSPENDED has no such race at all).
        Sleep(1);
    }
}

static int Usage() {
    Log("RCJITInject — RuntimeCompatJIT loader (x64)\n"
        "  RCJITInject.exe --dll RuCoJIT.dll --launch \"C:\\path\\game.exe\"\n"
        "  RCJITInject.exe --dll RuCoJIT.dll --wait game.exe\n");
    return 1;
}

static bool ParseArgs(int argc, wchar_t** argv) {
    for (int i = 1; i < argc; ++i) {
        if (!_wcsicmp(argv[i], L"--dll") && i + 1 < argc) g_cfg.dllPath = argv[++i];
        else if (!_wcsicmp(argv[i], L"--wait") && i + 1 < argc) { g_cfg.processNames = SplitNames(argv[++i]); g_cfg.waitMode = true; }
        else if (!_wcsicmp(argv[i], L"--wait-freeze") && i + 1 < argc) { g_cfg.processNames = SplitNames(argv[++i]); g_cfg.waitMode = true; g_cfg.waitFreeze = true; }
        else if (!_wcsicmp(argv[i], L"--name") && i + 1 < argc) g_cfg.processNames = SplitNames(argv[++i]);
        else if (!_wcsicmp(argv[i], L"--pid") && i + 1 < argc) g_cfg.pid = static_cast<DWORD>(_wtoi(argv[++i]));
        else if (!_wcsicmp(argv[i], L"--launch") && i + 1 < argc) { g_cfg.launchPath = argv[++i]; g_cfg.launchMode = true; }
        else if (!_wcsicmp(argv[i], L"--cwd") && i + 1 < argc) g_cfg.cwd = argv[++i];
        else if (!_wcsicmp(argv[i], L"--parent-name") && i + 1 < argc) g_cfg.parentName = argv[++i];
        else if (!_wcsicmp(argv[i], L"--timeout") && i + 1 < argc) g_cfg.timeoutSec = static_cast<DWORD>(_wtoi(argv[++i]));
        else if (!_wcsicmp(argv[i], L"--ignore-existing")) g_cfg.ignoreExisting = true;
        else if (!_wcsicmp(argv[i], L"--help") || !_wcsicmp(argv[i], L"-h")) { Usage(); return false; }
        else { Log("Unknown argument"); Usage(); return false; }
    }
    return true;
}

int wmain(int argc, wchar_t** argv) {
#if !defined(_WIN64)
    std::fprintf(stderr, "This injector must be built as x64.\n");
    return 1;
#endif

    {
        std::wstring logPath = ExeDir() + L"rcjit_inject.log";
        g_log = nullptr;
        if (_wfopen_s(&g_log, logPath.c_str(), L"a") != 0) g_log = nullptr;
    }
    Log("=== RCJITInject start ===");

    LoadIniDefaults();
    if (!ParseArgs(argc, argv)) return 1;

    if (g_cfg.dllPath.empty()) g_cfg.dllPath = L"RuCoJIT.dll";

    std::wstring dll = FullPath(g_cfg.dllPath);
    if (!FileExists(dll)) dll = FullPath(ExeDir() + g_cfg.dllPath);
    if (!FileExists(dll)) { Log("DLL not found: %ls", g_cfg.dllPath.c_str()); return 1; }
    g_cfg.dllPath = dll;

    char n[520] = { 0 }; // <-- ВАЖНО: зануляем буфер
    if (WideCharToMultiByte(CP_UTF8, 0, g_cfg.dllPath.c_str(), -1, n, sizeof(n), nullptr, nullptr) == 0) {
        strcpy_s(n, "Encoding Failed");
    }
    Log("DLL: %s", n);

    if (!EnableDebugPrivilege()) Log("WARNING: SeDebugPrivilege not enabled. Run as Administrator!");
    if (!LocalDllLoadTest(g_cfg.dllPath)) return 1;

    if (g_cfg.launchMode) {
        if (g_cfg.launchPath.empty()) return Usage();
        STARTUPINFOW si{ sizeof(si) };
        PROCESS_INFORMATION pi{};
        std::wstring cmd = L"\"" + g_cfg.launchPath + L"\"";
        std::vector<wchar_t> cmdBuf(cmd.begin(), cmd.end());
        cmdBuf.push_back(0);

        const wchar_t* cwd = g_cfg.cwd.empty() ? nullptr : g_cfg.cwd.c_str();
        if (!CreateProcessW(g_cfg.launchPath.c_str(), cmdBuf.data(), nullptr, nullptr, FALSE,
            CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT, nullptr, cwd, &si, &pi)) {
            DWORD e = GetLastError();
            Log("CreateProcessW failed (0x%08lX): %s", e, LastErrorText(e).c_str());
            return 1;
        }
        Log("Started PID %lu suspended", pi.dwProcessId);
        bool ok = InjectWithRetry(pi.dwProcessId, g_cfg.dllPath);
        if (!ok) {
            TerminateProcess(pi.hProcess, 1);
            CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
            return 1;
        }
        if (ResumeThread(pi.hThread) == static_cast<DWORD>(-1)) {
            DWORD e = GetLastError();
            Log("ResumeThread failed (0x%08lX): %s", e, LastErrorText(e).c_str());
            CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
            return 1;
        }
        Log("Resumed. JIT should be active.");
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
        return 0;
    }

    if (g_cfg.waitMode) {
        if (g_cfg.processNames.empty()) return Usage();
        DWORD ignorePid = 0;
        if (g_cfg.ignoreExisting) {
            ignorePid = FindPid(g_cfg.processNames, 0, g_cfg.parentName);
            if (ignorePid) Log("Ignoring existing PID %lu", ignorePid);
        }
        DWORD pid = WaitForTarget(ignorePid);
        if (!pid) { Log("Timeout: target process did not appear."); return 1; }
        Log("Found PID %lu — injecting%s", pid, g_cfg.waitFreeze ? " (freeze)" : "");

        FrozenThreads frozen;
        if (g_cfg.waitFreeze) {
            int suspended = 0;
            for (int attempt = 0; attempt < 40; ++attempt) {
                suspended = SuspendAllThreads(pid, frozen);
                if (suspended > 0) break;
                Sleep(5);
            }
            Log("Suspended %d thread(s) in PID %lu", suspended, pid);
            if (suspended == 0) Log("WARNING: no threads suspended — process may already be gone.");
        }

        const bool ok = InjectWithRetry(pid, g_cfg.dllPath);
        if (g_cfg.waitFreeze) { Log("Resuming threads..."); frozen.Resume(); }
        return ok ? 0 : 1;
    }

    DWORD pid = g_cfg.pid;
    if (!pid && !g_cfg.processNames.empty()) {
        pid = FindPid(g_cfg.processNames, 0, g_cfg.parentName);
        if (!pid) { Log("Process not found."); return 1; }
    }
    if (!pid) return Usage();

    Log("Injecting into PID %lu", pid);
    return InjectWithRetry(pid, g_cfg.dllPath) ? 0 : 1;
}