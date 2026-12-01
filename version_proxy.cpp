// Proxy version.dll: forwards every export to the real System32\version.dll
// and loads RuntimeCompatJIT.dll from the same folder as this DLL.
//
// Build (x64, static CRT so no extra runtime DLLs are needed):
//   cl /nologo /LD /MT /O2 /EHsc version_proxy.cpp /link /DEF:version.def /OUT:version.dll
//
// Name of this file's exports is controlled by version.def (Proxy_X -> X),
// so we never clash with the declarations in <winver.h>.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>

// 1 = initialize the JIT directly from DllMain (earliest, closes the race with
//     early AVX code in the game; only kernel32 calls are made while the loader
//     lock is held).
// 0 = initialize on a helper thread and on the first version.dll call
//     (strictly follows "never from DllMain", but a small race remains).
#ifndef RCJIT_INIT_IN_DLLMAIN
#define RCJIT_INIT_IN_DLLMAIN 1
#endif

namespace {

HMODULE g_self = nullptr;
HMODULE g_real = nullptr;
HMODULE g_jit  = nullptr;
INIT_ONCE g_realOnce = INIT_ONCE_STATIC_INIT;
INIT_ONCE g_jitOnce  = INIT_ONCE_STATIC_INIT;

BOOL CALLBACK LoadRealOnce(PINIT_ONCE, PVOID, PVOID*) {
    wchar_t path[MAX_PATH];
    UINT n = GetSystemDirectoryW(path, MAX_PATH);
    if (n == 0 || n > MAX_PATH - 16) return TRUE;
    lstrcatW(path, L"\\version.dll");          // full path: never loads ourselves
    g_real = LoadLibraryW(path);
    return TRUE;
}

FARPROC Real(const char* name) {
    InitOnceExecuteOnce(&g_realOnce, LoadRealOnce, nullptr, nullptr);
    FARPROC p = g_real ? GetProcAddress(g_real, name) : nullptr;
    if (!p) SetLastError(ERROR_PROC_NOT_FOUND);
    return p;
}

BOOL CALLBACK LoadJitOnce(PINIT_ONCE, PVOID, PVOID*) {
    wchar_t path[MAX_PATH];
    DWORD n = GetModuleFileNameW(g_self, path, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return TRUE;
    while (n > 0 && path[n - 1] != L'\\') --n;  // keep the trailing backslash
    if (n + 22 >= MAX_PATH) return TRUE;
    lstrcpyW(path + n, L"RuntimeCompatJIT.dll");

    g_jit = LoadLibraryW(path);
    if (!g_jit) return TRUE;                    // game still starts, just untranslated

    using InitFn = BOOL(WINAPI*)(void);
    auto init = reinterpret_cast<InitFn>(GetProcAddress(g_jit, "RuntimeCompatJIT_Initialize"));
    if (init) init();
    return TRUE;
}

void EnsureJit() {
    InitOnceExecuteOnce(&g_jitOnce, LoadJitOnce, nullptr, nullptr);
}

#if !RCJIT_INIT_IN_DLLMAIN
DWORD WINAPI JitThread(LPVOID) { EnsureJit(); return 0; }
#endif

} // namespace

// Forwarder: Proxy_<name>(params) -> real <name>(args)
#define FWD(ret, name, params, args)                                          \
    extern "C" ret WINAPI Proxy_##name params {                               \
        EnsureJit();                                                          \
        auto fn = reinterpret_cast<ret(WINAPI*)params>(Real(#name));          \
        return fn ? fn args : static_cast<ret>(0);                            \
    }

FWD(BOOL,  GetFileVersionInfoA,       (LPCSTR f, DWORD h, DWORD l, LPVOID d),            (f, h, l, d))
FWD(BOOL,  GetFileVersionInfoW,       (LPCWSTR f, DWORD h, DWORD l, LPVOID d),           (f, h, l, d))
FWD(BOOL,  GetFileVersionInfoExA,     (DWORD fl, LPCSTR f, DWORD h, DWORD l, LPVOID d),  (fl, f, h, l, d))
FWD(BOOL,  GetFileVersionInfoExW,     (DWORD fl, LPCWSTR f, DWORD h, DWORD l, LPVOID d), (fl, f, h, l, d))
FWD(DWORD, GetFileVersionInfoSizeA,   (LPCSTR f, LPDWORD h),                             (f, h))
FWD(DWORD, GetFileVersionInfoSizeW,   (LPCWSTR f, LPDWORD h),                            (f, h))
FWD(DWORD, GetFileVersionInfoSizeExA, (DWORD fl, LPCSTR f, LPDWORD h),                   (fl, f, h))
FWD(DWORD, GetFileVersionInfoSizeExW, (DWORD fl, LPCWSTR f, LPDWORD h),                  (fl, f, h))
// Undocumented; four register-sized args cover every known caller on x64.
FWD(ULONG_PTR, GetFileVersionInfoByHandle, (ULONG_PTR a, ULONG_PTR b, ULONG_PTR c, ULONG_PTR d), (a, b, c, d))
FWD(BOOL,  VerQueryValueA,            (LPCVOID b, LPCSTR s, LPVOID* o, PUINT l),         (b, s, o, l))
FWD(BOOL,  VerQueryValueW,            (LPCVOID b, LPCWSTR s, LPVOID* o, PUINT l),        (b, s, o, l))
FWD(DWORD, VerFindFileA,   (DWORD fl, LPCSTR f, LPCSTR w, LPCSTR a, LPSTR c, PUINT cl, LPSTR d, PUINT dl),    (fl, f, w, a, c, cl, d, dl))
FWD(DWORD, VerFindFileW,   (DWORD fl, LPCWSTR f, LPCWSTR w, LPCWSTR a, LPWSTR c, PUINT cl, LPWSTR d, PUINT dl),(fl, f, w, a, c, cl, d, dl))
FWD(DWORD, VerInstallFileA,(DWORD fl, LPCSTR s, LPCSTR d, LPCSTR sd, LPCSTR dd, LPCSTR cd, LPSTR t, PUINT tl),    (fl, s, d, sd, dd, cd, t, tl))
FWD(DWORD, VerInstallFileW,(DWORD fl, LPCWSTR s, LPCWSTR d, LPCWSTR sd, LPCWSTR dd, LPCWSTR cd, LPWSTR t, PUINT tl),(fl, s, d, sd, dd, cd, t, tl))
FWD(DWORD, VerLanguageNameA,          (DWORD lang, LPSTR b, DWORD n),                    (lang, b, n))
FWD(DWORD, VerLanguageNameW,          (DWORD lang, LPWSTR b, DWORD n),                   (lang, b, n))

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = inst;
        DisableThreadLibraryCalls(inst);
#if RCJIT_INIT_IN_DLLMAIN
        EnsureJit();
#else
        HANDLE t = CreateThread(nullptr, 0, JitThread, nullptr, 0, nullptr);
        if (t) CloseHandle(t);
#endif
    }
    return TRUE;
}
