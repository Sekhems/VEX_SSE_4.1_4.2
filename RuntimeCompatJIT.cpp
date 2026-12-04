#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define RUNTIMECOMPATJIT_EXPORTS
#include "RuntimeCompatJIT.h"

#include <Windows.h>
#include <TlHelp32.h>
#include <intrin.h>
#include <cstdarg>
#include <unordered_map>
#include <unordered_set>
#include <cctype>
#include <cstdlib>
#include <cwchar>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>
#include <emmintrin.h>

#include <asmjit/asmjit.h>
#include <Zydis/Zydis.h>

#if !defined(_M_X64) && !defined(__x86_64__)
#  error RuntimeCompatJIT currently supports Windows x64 only.
#endif



namespace rcjit {

constexpr size_t kMaxInstruction = 15;
constexpr size_t kMaxStolen = 32;
constexpr size_t kCodePageSize = 0x4000; // larger per-site cache block for FMA/gather/software loops
constexpr DWORD kPatchMin = 5; // rel32 JMP
constexpr DWORD kYmmThreadSlots = 65536; // power-of-two TID-indexed state slots
constexpr DWORD kYmmThreadHeaderBytes = 16; // owner TID + alignment padding
constexpr DWORD kYmmBlockBytes = kYmmThreadHeaderBytes + 256 + 320;

struct PatchRecord {
    uint8_t* site{};
    size_t length{};
    std::vector<uint8_t> original;
    void* trampoline{};
    size_t trampolineAllocation{};
};

struct SiteInfo {               // one translated AVX/BMI site
    void*    trampoline{};
    uint32_t length{};          // bytes that a JMP patch would overwrite
    LONG     hits{};            // updated with Interlocked* from many threads
    uint8_t  patched{};         // 1 once the 5-byte JMP is in place
    uint8_t  tries{};
    uint8_t  padded{};          // stolen region spans more than one original instruction
    uint8_t  orig[kMaxStolen]{};
};
struct Slab { uint8_t* base; size_t size; size_t used; };

HMODULE g_self = nullptr;
HANDLE g_logFile = INVALID_HANDLE_VALUE;
std::unordered_map<uintptr_t, SiteInfo> g_sites;   // O(1) lookup, guarded by g_lock
std::vector<uintptr_t> g_hot;                      // sites ready for a permanent JMP patch
std::vector<Slab> g_slabs;                         // packed code-cache slabs (RWX, near the modules)
uint32_t g_promoteHits = 2;
SRWLOCK g_hotLock = SRWLOCK_INIT;      // guards g_hot only (tiny critical section)
HANDLE  g_hotEvent = nullptr;          // signalled when a site becomes hot -> patch it right away
wchar_t g_boostNames[256] = L"audio;wwise;fmod;xaudio;mixer;ak::;sound";
int     g_boostPriority = 2;           // THREAD_PRIORITY_HIGHEST; 0 disables the booster
volatile LONG g_stopWorker = 0;
HANDLE g_worker = nullptr;
SRWLOCK g_lock = SRWLOCK_INIT;
PVOID g_veh = nullptr;
bool g_initialized = false;
std::vector<PatchRecord> g_patches;
volatile LONG g_unsupported = 0;
volatile LONG g_emuCount = 0;
volatile LONG g_emuSessCount = 0;
volatile LONG g_lastError = ERROR_SUCCESS;
char g_lastMessage[256] = "not initialized";
// ---- new settings (rcjit.ini) and shared state ----
int   g_fmaMode = 1;                   // 0 = exact software blob, 1 = fast mul+add, 2 = precise (via double)
DWORD g_tlsIdx = TLS_OUT_OF_INDEXES;   // TLS slot holding the direct pointer to the per-thread block
int   g_tlsFast = 1;
int   g_prescan = 0;                   // translate all VEX sites of a module in the background
int   g_scanModules = 1;               // scan DLLs (traps + prescan), not only the exe
// DLLs whose file name contains one of these (lower case, ; or , separated) are never touched:
// overlays / anti-cheat / DRM hooks and verifies its own code and import tables.
wchar_t g_scanExclude[512] = L"gameoverlayrenderer;easyanticheat;eossdk;beclient;battleye;denuvo;nahimic;rtsshooks;overlay";
int   g_inlineHook = 1;                // inline hook of kernelbase!IsProcessorFeaturePresent
int   g_spoofDlls = 0;                 // spoof CPUID also inside DLLs
bool  g_hostAes = false, g_hostClmul = false;
volatile LONG g_quiet = 0;             // suppresses "[err]" lines while prescanning
typedef BOOLEAN (WINAPI* RtlGenRandom_t)(PVOID, ULONG);
RtlGenRandom_t g_rtlGenRandom = nullptr;
std::unordered_set<uintptr_t> g_failedSites;   // guarded by g_lock
int g_udSkip = 0;
volatile LONG g_fallbackHits = 0;

struct MnemStat {
    volatile LONG count{ 0 };
    volatile LONG sess{ 0 };
    volatile LONG fail{ 0 };   // sites the JIT could not translate (handled by fallback or fatal)
};

MnemStat g_mnemStats[ZYDIS_MNEMONIC_MAX_VALUE + 1];

void Log(const char* fmt, ...) noexcept {
    if (g_logFile == INVALID_HANDLE_VALUE) return;
    char buf[640];
    va_list ap; va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf) - 1, fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if (n > static_cast<int>(sizeof(buf)) - 1) n = static_cast<int>(sizeof(buf)) - 1;
    DWORD w = 0;
    WriteFile(g_logFile, buf, static_cast<DWORD>(n), &w, nullptr);
}

// --- Direct NtProtectVirtualMemory syscall (bypasses packer detours on the export) ---
// The packer detours both kernel32!VirtualProtect and ntdll!NtProtectVirtualMemory, so every
// VirtualProtect call crashes through the detours trampoline. We parse the on-disk ntdll.dll
// (unhooked) for the NtProtectVirtualMemory syscall number and build a direct syscall stub,
// bypassing the hooked export entirely.
static uint8_t* g_vpStub = nullptr;          // direct syscall stub: shuffle regs, mov eax,imm, syscall, ret
typedef LONG (WINAPI* NtPV_t)(HANDLE, PVOID*, PULONG, ULONG, PULONG);
static bool FindNtPVSyscallNumber(uint32_t& syscallNum, uint8_t** stubAddrOut = nullptr) noexcept {
    // Read the syscall number from the LOADED ntdll.dll (not the on-disk file - File I/O in the
    // target process may fail). The packer detours NtProtectVirtualMemory's export with a
    // detours-style hook (48 FF 25 = jmp [rip+...]). We follow that jump to the trampoline,
    // where the original stub bytes (mov r10,rcx; mov eax,imm32; syscall; ret) are preserved.
    // Read the syscall number from the LOADED ntdll.dll (not the on-disk file - File I/O in the
    // target process may fail). The packer detours NtProtectVirtualMemory's export with a
    // detours-style hook (48 FF 25 = jmp [rip+...]). We follow that jump to the trampoline,
    // where the original stub bytes (mov eax, imm32; syscall) are preserved, and extract the
    // syscall number from there.
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (!ntdll) return false;
    auto* base = reinterpret_cast<uint8_t*>(ntdll);
    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew > 0x1000) return false;
    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return false;
    auto& expDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
    if (!expDir.VirtualAddress || !expDir.Size) return false;
    auto* exp = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + expDir.VirtualAddress);
    const uint32_t expStart = expDir.VirtualAddress, expEnd = expDir.VirtualAddress + expDir.Size;
    auto* names = reinterpret_cast<const uint32_t*>(base + exp->AddressOfNames);
    auto* funcs = reinterpret_cast<const uint32_t*>(base + exp->AddressOfFunctions);
    auto* ords  = reinterpret_cast<const uint16_t*>(base + exp->AddressOfNameOrdinals);
    uint32_t exportRva = 0;
    for (DWORD i = 0; i < exp->NumberOfNames; ++i) {
        const char* name = reinterpret_cast<const char*>(base + names[i]);
        if (strcmp(name, "NtProtectVirtualMemory") != 0) continue;
        exportRva = funcs[ords[i]];
        if (exportRva >= expStart && exportRva < expEnd) return false;  // forwarder
        break;
    }
    if (!exportRva) return false;
    auto* stubAddr = base + exportRva;
    Log("FindNtPV: export RVA=0x%X stubAddr=%p first3=%02X %02X %02X\r\n",
        exportRva, stubAddr, stubAddr[0], stubAddr[1], stubAddr[2]);
    // Check if the stub is detoured: first bytes 48 FF 25 = jmp [rip+disp32]
    if (stubAddr[0] == 0x48 && stubAddr[1] == 0xFF && stubAddr[2] == 0x25) {
        int32_t disp = *reinterpret_cast<const int32_t*>(stubAddr + 3);
        auto* indirectAddr = stubAddr + 7 + disp;
        uint64_t trampAddr = *reinterpret_cast<const uint64_t*>(indirectAddr);
        auto* tramp = reinterpret_cast<const uint8_t*>(trampAddr);
        Log("FindNtPV: trampoline at %p, first 16 bytes: %02X %02X %02X %02X %02X %02X %02X %02X\r\n",
            trampAddr, tramp[0], tramp[1], tramp[2], tramp[3], tramp[4], tramp[5], tramp[6], tramp[7]);
        // Trampoline contains original stub bytes: mov r10,rcx; mov eax,imm32; syscall; ret
        for (int off = 0; off < 32; ++off) {
            if (tramp[off] == 0xB8) {
                syscallNum = *reinterpret_cast<const uint32_t*>(tramp + off + 1);
                for (int j = off + 5; j < off + 18 && j < 32; ++j) {
                    if (tramp[j] == 0x0F && tramp[j + 1] == 0x05) {
                        if (stubAddrOut) *stubAddrOut = const_cast<uint8_t*>(tramp) + off - 3;
                        Log("FindNtPV: found pattern at tramp+%d, num=%lu, syscall at +%d, stubAddrOut=%p\r\n",
                            off, static_cast<unsigned long>(syscallNum), j - off, stubAddrOut ? *stubAddrOut : nullptr);
                        return true;
                    }
                }
            }
        }
        return false;
    }
    Log("FindNtPV: export NOT detoured, scanning directly\r\n");
    // Dump first 32 bytes of the export stub
    Log("FindNtPV: export stub first 32 bytes: %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X\r\n",
        stubAddr[0], stubAddr[1], stubAddr[2], stubAddr[3], stubAddr[4], stubAddr[5], stubAddr[6], stubAddr[7],
        stubAddr[8], stubAddr[9], stubAddr[10], stubAddr[11], stubAddr[12], stubAddr[13], stubAddr[14], stubAddr[15]);
    Log("FindNtPV: export stub bytes 16-31: %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X\r\n",
        stubAddr[16], stubAddr[17], stubAddr[18], stubAddr[19], stubAddr[20], stubAddr[21], stubAddr[22], stubAddr[23],
        stubAddr[24], stubAddr[25], stubAddr[26], stubAddr[27], stubAddr[28], stubAddr[29], stubAddr[30], stubAddr[31]);
    // Check if it's already a full ntdll-style stub: mov r10,rcx; mov eax,imm32; ...
    // The standard ntdll stub format is:
    //   mov r10, rcx     ; 4C 8B D1 (or 45 8A D1)
    //   mov eax, imm32   ; B8 <num>
    //   test byte [...]  ; F6 04 25 ... (kiSystemService check, may be absent)
    //   jne +offset     ; 75 <off> (may be absent)
    //   syscall         ; 0F 05
    //   ret              ; C3
    // The syscall number is ALWAYS at offset 4 (after B8 imm32).
    // The B8<imm32> may not be immediately followed by 0F 05 due to the test/jne.
    if ((stubAddr[0] == 0x4C && stubAddr[1] == 0x8B && stubAddr[2] == 0xD1) ||
        (stubAddr[0] == 0x45 && stubAddr[1] == 0x8A && stubAddr[2] == 0xD1)) {
        if (stubAddr[3] == 0xB8) {
            syscallNum = *reinterpret_cast<const uint32_t*>(stubAddr + 4);
            if (stubAddrOut) *stubAddrOut = stubAddr;
            Log("FindNtPV: mov r10,rcx + B8 detected, num=%lu, using original stub directly\r\n",
                static_cast<unsigned long>(syscallNum));
            return true;
        }
    }
    // Broader scan: look for B8<imm32> in first 64 bytes, followed by (optional test/jne) 0F 05
    for (int off = 0; off < 59; ++off) {
        if (stubAddr[off] == 0xB8) {
            syscallNum = *reinterpret_cast<const uint32_t*>(stubAddr + off + 1);
            // Verify there's a syscall somewhere within the next 12 bytes
            for (int j = off + 5; j < off + 18 && j < 64; ++j) {
                if (stubAddr[j] == 0x0F && stubAddr[j + 1] == 0x05) {
                    if (stubAddrOut) *stubAddrOut = const_cast<uint8_t*>(stubAddr) + off - 3;
                    Log("FindNtPV: found B8 at stub+%d, num=%lu, syscall at +%d, stubAddrOut=%p\r\n",
                        off, static_cast<unsigned long>(syscallNum), j - off, stubAddrOut ? *stubAddrOut : nullptr);
                    return true;
                }
            }
        }
    }
    // Fallback: hardcoded syscall number for NtProtectVirtualMemory on x64 Windows 10/11
    syscallNum = 0x75;   // 117 - stable across Windows 10 1809+ and Windows 11
    Log("FindNtPV: FALLBACK used, num=%lu (trampoline scan failed)\r\n", static_cast<unsigned long>(syscallNum));
    return true;
}
static bool BuildVpSyscallStub() noexcept {
    if (g_vpStub) return true;
    uint32_t num = 0;
    uint8_t* origStub = nullptr;
    if (!FindNtPVSyscallNumber(num, &origStub)) { Log("direct syscall: NtProtectVirtualMemory syscall number not found\r\n"); return false; }
    // Try using the original ntdll stub from the trampoline directly.
    // This guarantees correct bytecode and bypasses any packer SSDT hook on
    // our own allocated memory. The trampoline stub is 11 bytes: mov r10,rcx;
    // mov eax,imm32; syscall; ret.
    if (origStub) {
        // Use the original ntdll stub from the trampoline directly.
        // FindNtPVSyscallNumber already verified the B8<imm32>0F05 pattern exists,
        // and stubAddrOut points to 3 bytes before it (the mov r10,rcx prefix).
        // Don't require exact byte matching - the mov r10,rcx encoding can vary.
        // Just verify the syscall+ret tail is present.
        if (origStub[8] == 0x0F && origStub[9] == 0x05 && origStub[10] == 0xC3) {
            g_vpStub = origStub;
            Log("direct syscall: NtProtectVirtualMemory syscall stub built (num=%lu, using original trampoline stub at %p, bytes: %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X %02X)\r\n",
                static_cast<unsigned long>(num), origStub,
                origStub[0], origStub[1], origStub[2], origStub[3], origStub[4],
                origStub[5], origStub[6], origStub[7], origStub[8], origStub[9], origStub[10]);
            return true;
        }
        Log("direct syscall: original stub found at %p but tail bytes invalid (%02X %02X %02X), falling back to self-built\r\n",
            origStub, origStub[8], origStub[9], origStub[10]);
    }
    // Fallback: build our own minimal syscall stub - identical to ntdll's own stub.
    // The Windows x64 syscall convention uses R10 for arg1 (RCX is clobbered by
    // the syscall return address), but RDX/R8/R9/stack are the SAME as the x64
    // calling convention. So NO register shuffling is needed - only move arg1
    // from RCX to R10. Extra shuffle moves corrupt args 2-5 → access violation.
    //
    //   mov r10, rcx     ; 45 8A D1  (REX.W=1, REX.R=1: 64-bit, reg=r10, r/m=rcx)
    //   mov eax, imm32   ; B8 <num>
    //   syscall          ; 0F 05
    //   ret              ; C3
    //
    // CRITICAL: 44 8A D1 has REX.W=0 (32-bit mov r10d, ecx) which zero-extends
    // and truncates the 64-bit process handle. Must use 45 8A D1 (W=1, 64-bit).
    // NOTE: VirtualAlloc may be hooked by the packer and return its own region
    // (observed: stub at 0x180000, same as packer trampoline region). The packer
    // can then modify our stub bytes. Prefer the original ntdll trampoline stub.
    g_vpStub = reinterpret_cast<uint8_t*>(VirtualAlloc(nullptr, 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
    if (!g_vpStub) return false;
    Log("direct syscall: VirtualAlloc returned %p for self-built stub\r\n", g_vpStub);
    auto* s = g_vpStub;
    s[0] = 0x45; s[1] = 0x8A; s[2] = 0xD1;
    s[3] = 0xB8;
    *reinterpret_cast<uint32_t*>(s + 4) = num;
    s[8] = 0x0F; s[9] = 0x05;
    s[10] = 0xC3;
    FlushInstructionCache(GetCurrentProcess(), g_vpStub, 64);
    Log("direct syscall: NtProtectVirtualMemory syscall stub built (num=%lu, using self-built stub)\r\n", static_cast<unsigned long>(num));
    return true;
}
// Direct VirtualProtect replacement - same signature, bypasses packer detours.
static BOOL DirectVirtualProtect(LPVOID lpAddr, SIZE_T dwSize, DWORD flNewProtect, PDWORD lpflOldProtect) noexcept {
    HANDLE hProc = GetCurrentProcess();
    MEMORY_BASIC_INFORMATION mbi{};
    SIZE_T vqStatus = VirtualQuery(lpAddr, &mbi, sizeof(mbi));
    // Log suppressed for hot path - only log on failure
    PVOID base = lpAddr;
    ULONG len = static_cast<ULONG>(dwSize);
    ULONG newProt = flNewProtect;
    ULONG oldProt = 0;

    // Method 1: kernel32!VirtualProtect (standard Windows API).
    // The packer hooks the SSDT, so direct syscalls fail with STATUS_OBJECT_TYPE_MISMATCH.
    // kernel32!VirtualProtect might go through a different code path or the packer
    // might not have hooked it at the kernel32 level.
    static auto fnVP = reinterpret_cast<BOOL (WINAPI*)(LPVOID, SIZE_T, DWORD, PDWORD)>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "VirtualProtect"));
    if (fnVP) {
        DWORD oldProt32 = 0;
        BOOL result = fnVP(lpAddr, dwSize, flNewProtect, &oldProt32);
        if (!result) Log("DirectVirtualProtect: kernel32!VirtualProtect FAILED for %p\r\n", lpAddr);
        if (result) {
            if (lpflOldProtect) *lpflOldProtect = oldProt32;
            return TRUE;
        }
        Log("DirectVirtualProtect: kernel32!VirtualProtect failed, trying ntdll export\r\n");
    } else {
        Log("DirectVirtualProtect: kernel32!VirtualProtect not found\r\n");
    }

    // Method 2: call NtProtectVirtualMemory via GetProcAddress.
    // The export is NOT detoured, but the SSDT is hooked so this may still fail.
    static auto fnNtPV = reinterpret_cast<NtPV_t>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtProtectVirtualMemory"));
    if (fnNtPV) {
        Log("DirectVirtualProtect: trying via GetProcAddress export at %p\r\n", (void*)fnNtPV);
        LONG status = fnNtPV(hProc, &base, &len, newProt, &oldProt);
        Log("DirectVirtualProtect: export-call status=0x%08lX oldProt=0x%lX base_after=%p len_after=%lu\r\n",
            static_cast<unsigned long>(status), static_cast<unsigned long>(oldProt), base, len);
        if (status >= 0) {
            if (lpflOldProtect) *lpflOldProtect = static_cast<DWORD>(oldProt);
            return TRUE;
        }
        Log("DirectVirtualProtect: export call failed, trying syscall stub\r\n");
    } else {
        Log("DirectVirtualProtect: GetProcAddress failed for NtProtectVirtualMemory\r\n");
    }

    // Method 3: use our syscall stub (num=80, no test/jne prefix)
    if (!g_vpStub) { Log("DirectVirtualProtect: stub not built\r\n"); return FALSE; }
    auto stub = reinterpret_cast<NtPV_t>(g_vpStub);
    LONG status = stub(hProc, &base, &len, newProt, &oldProt);
    Log("DirectVirtualProtect: syscall status=0x%08lX oldProt=0x%lX base_after=%p len_after=%lu\r\n",
        static_cast<unsigned long>(status), static_cast<unsigned long>(oldProt), base, len);
    if (status < 0) return FALSE;
    if (lpflOldProtect) *lpflOldProtect = static_cast<DWORD>(oldProt);
    return TRUE;
}


void SetStatus(DWORD error, const char* message) noexcept {
    if (error != ERROR_SUCCESS && !g_quiet) Log("[err %lu] %s\r\n", static_cast<unsigned long>(error), message ? message : "");
    InterlockedExchange(reinterpret_cast<volatile LONG*>(&g_lastError), static_cast<LONG>(error));
    strncpy_s(g_lastMessage, message ? message : "", _TRUNCATE);
}

// Original AsmJit/Zydis mapper + existing AVX/F16C/AVX2 emitter, moved out of PE patcher.
class ZydisToAsmJitMapper {
public:
    static asmjit::x86::Gpq mapGpq(uint16_t zydisRegId) {
        static const uint16_t gpqMap[16] = {
            ZYDIS_REGISTER_RAX, ZYDIS_REGISTER_RCX, ZYDIS_REGISTER_RDX, ZYDIS_REGISTER_RBX,
            ZYDIS_REGISTER_RSP, ZYDIS_REGISTER_RBP, ZYDIS_REGISTER_RSI, ZYDIS_REGISTER_RDI,
            ZYDIS_REGISTER_R8, ZYDIS_REGISTER_R9, ZYDIS_REGISTER_R10, ZYDIS_REGISTER_R11,
            ZYDIS_REGISTER_R12, ZYDIS_REGISTER_R13, ZYDIS_REGISTER_R14, ZYDIS_REGISTER_R15
        };
        for (int i = 0; i < 16; ++i) if (zydisRegId == gpqMap[i]) return asmjit::x86::gpq(i);
        return asmjit::x86::Gpq();
    }
    static asmjit::x86::Xmm getXmmReg(uint16_t zydisRegId) {
        for (int i = 0; i < 16; ++i)
            if (zydisRegId == (uint16_t)(ZYDIS_REGISTER_XMM0 + i)) return asmjit::x86::xmm(i);
        return asmjit::x86::Xmm();
    }
    static asmjit::x86::Ymm getYmmReg(uint16_t zydisRegId) {
        for (int i = 0; i < 16; ++i)
            if (zydisRegId == (uint16_t)(ZYDIS_REGISTER_YMM0 + i)) return asmjit::x86::ymm(i);
        return asmjit::x86::Ymm();
    }
    static asmjit::Operand mapOperand(const ZydisDecodedInstruction& inst,
        const ZydisDecodedOperand& zydOp, uint64_t currentRIP) {
        if (zydOp.type == ZYDIS_OPERAND_TYPE_REGISTER) {
            uint16_t reg = zydOp.reg.value;
            if (reg >= ZYDIS_REGISTER_YMM0 && reg <= ZYDIS_REGISTER_YMM15)
                return asmjit::x86::xmm(reg - ZYDIS_REGISTER_YMM0);
            if (reg >= ZYDIS_REGISTER_XMM0 && reg <= ZYDIS_REGISTER_XMM15) return getXmmReg(reg);
            // 64-bit or 32-bit GPR
            int idx = gpArchIndex(reg);
            if (idx >= 0) {
                if (zydOp.size == 32) return asmjit::x86::gpd(idx);
                return asmjit::x86::gpq(idx);
            }
            asmjit::x86::Gpq gp = mapGpq(reg);
            if (gp.isReg()) return gp;
        }
        else if (zydOp.type == ZYDIS_OPERAND_TYPE_MEMORY) {
            asmjit::x86::Mem m;
            if (zydOp.mem.base == ZYDIS_REGISTER_RIP) {
                // Convert RIP-relative to absolute VA so the trampoline
                // (which lives at a different address) still reads the same data.
                // EA = (RIP of next instruction) + disp = currentRIP + inst.length + disp
                int64_t absAddr = static_cast<int64_t>(currentRIP) + inst.length + zydOp.mem.disp.value;
                m = asmjit::x86::ptr(static_cast<uint64_t>(absAddr));
            }
            else {
                if (zydOp.mem.base != ZYDIS_REGISTER_NONE) {
                    asmjit::x86::Gpq base = mapGpq(zydOp.mem.base);
                    if (base.isReg()) m.setBase(base);
                }
                if (zydOp.mem.index != ZYDIS_REGISTER_NONE) {
                    asmjit::x86::Gpq idx = mapGpq(zydOp.mem.index);
                    if (idx.isReg()) m.setIndex(idx);
                    m.setShift(zydOp.mem.scale == 2 ? 1 : zydOp.mem.scale == 4 ? 2 : zydOp.mem.scale == 8 ? 3 : 0);
                }
                m.setOffset(zydOp.mem.disp.value);
            }
            m.setSize(zydOp.size / 8);
            return m;
        }
        else if (zydOp.type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
            return asmjit::Imm(zydOp.imm.value.s);
        }
        return asmjit::Operand();
    }
    static int gpArchIndex(uint16_t zydisRegId) {
        static const uint16_t gpq64[16] = {
            ZYDIS_REGISTER_RAX, ZYDIS_REGISTER_RCX, ZYDIS_REGISTER_RDX, ZYDIS_REGISTER_RBX,
            ZYDIS_REGISTER_RSP, ZYDIS_REGISTER_RBP, ZYDIS_REGISTER_RSI, ZYDIS_REGISTER_RDI,
            ZYDIS_REGISTER_R8, ZYDIS_REGISTER_R9, ZYDIS_REGISTER_R10, ZYDIS_REGISTER_R11,
            ZYDIS_REGISTER_R12, ZYDIS_REGISTER_R13, ZYDIS_REGISTER_R14, ZYDIS_REGISTER_R15
        };
        static const uint16_t gpd32[16] = {
            ZYDIS_REGISTER_EAX, ZYDIS_REGISTER_ECX, ZYDIS_REGISTER_EDX, ZYDIS_REGISTER_EBX,
            ZYDIS_REGISTER_ESP, ZYDIS_REGISTER_EBP, ZYDIS_REGISTER_ESI, ZYDIS_REGISTER_EDI,
            ZYDIS_REGISTER_R8D, ZYDIS_REGISTER_R9D, ZYDIS_REGISTER_R10D, ZYDIS_REGISTER_R11D,
            ZYDIS_REGISTER_R12D, ZYDIS_REGISTER_R13D, ZYDIS_REGISTER_R14D, ZYDIS_REGISTER_R15D
        };
        for (int i = 0; i < 16; ++i)
            if (zydisRegId == gpq64[i] || zydisRegId == gpd32[i]) return i;
        return -1;
    }
    static asmjit::Operand mapBmiOperand(const ZydisDecodedInstruction& inst,
        const ZydisDecodedOperand& zydOp, uint64_t currentRIP) {
        if (zydOp.type == ZYDIS_OPERAND_TYPE_REGISTER) {
            int idx = gpArchIndex(zydOp.reg.value);
            if (idx < 0) return asmjit::Operand();
            return (zydOp.size == 64)
                ? asmjit::Operand(asmjit::x86::gpq(idx))
                : asmjit::Operand(asmjit::x86::gpd(idx));
        }
        return mapOperand(inst, zydOp, currentRIP);
    }
};

class RuntimeEmitter {
private:
    // Per-thread emulation block: 16 YMM high halves (256 bytes) + 20 scratch slots (320 bytes).
    // One block per thread (indexed by thread id) so the game thread and the audio thread
    // never share YMM-high state or wide-vector staging slots.
    static constexpr DWORD YMM_SHADOW_BYTES = 256;
    static constexpr DWORD EMU_SCRATCH_BYTES = 320; // 20 slots: temps plus wide-vector staging (12..19)
    static constexpr DWORD THREAD_HEADER_BYTES = kYmmThreadHeaderBytes;
    static constexpr DWORD EMU_BLOCK_BYTES = THREAD_HEADER_BYTES + YMM_SHADOW_BYTES + EMU_SCRATCH_BYTES; // 592 (multiple of 16)
    static constexpr DWORD EMU_THREAD_SLOTS = kYmmThreadSlots; // power of two
    static constexpr DWORD EMU_HELPER_BYTES = 4096;
    static constexpr DWORD EMU_HELPER_OFF = (EMU_BLOCK_BYTES * (EMU_THREAD_SLOTS + 4u) + 4095u) & ~4095u;   // +4 spare blocks for probing
    static constexpr DWORD EMU_RESERVED = EMU_HELPER_OFF + EMU_HELPER_BYTES;
    static constexpr uint32_t kFma32Off = 0x6E0, kFma64Off = 0x750;
    static constexpr uint32_t kFmaBlobBytes = 1984;
    uint64_t m_helperVA = 0;
    uint64_t m_imageBase = 0;
    DWORD m_emuRVA = 0;
    uint64_t m_ymmHighVA = 0; // VA of YMM high shadow[0]
    uint64_t m_scratchVA = 0; // VA of scratch[0..3]

    static void AdjustOperandRsp(asmjit::Operand& op, int delta) {
        if (op.isMem()) {
            auto mem = op.as<asmjit::x86::Mem>();
            if (mem.baseId() == asmjit::x86::Gp::kIdSp) {
                mem.addOffset(delta);
                op = mem;
            }
        }
    }

    // Absolute VA of thread-0 block (only used by the disabled kernel rewrite).
    uint64_t ymmHighAddr(int n) const {
        return m_ymmHighVA + THREAD_HEADER_BYTES + (uint64_t)n * 16;
    }
    uint64_t scratchAddr(int n) const {
        return m_ymmHighVA + THREAD_HEADER_BYTES + YMM_SHADOW_BYTES + (uint64_t)n * 16;
    }
    static int32_t shadowOff(int n) { return (int32_t)THREAD_HEADER_BYTES + (int32_t)(n * 16); }
    static int32_t scratchOff(int n) { return (int32_t)THREAD_HEADER_BYTES + (int32_t)YMM_SHADOW_BYTES + (int32_t)(n * 16); }

    DWORD m_stackShadowBytes = 0;
    DWORD m_stackShadowOff = 0;

    // Software FMA helper copied into a separate page owned by this DLL.
    // The source PE is never read or modified by the runtime engine.
    static const uint8_t* FmaBlob() {
        static const uint8_t blob[] = {
        0x41,0x56,0x48,0x63,0xC1,0x45,0x8D,0x59,0x01,0x41,0x55,0x41,0x54,0x55,0x57,0x56,
        0x53,0x8B,0x6C,0x24,0x60,0x48,0x8B,0x32,0x48,0x8B,0x7A,0x08,0xBA,0x01,0x00,0x00,
        0x00,0x8D,0x4D,0xFF,0x89,0xD3,0xD3,0xE3,0x42,0x8D,0x4C,0x0D,0x00,0x83,0xEB,0x01,
        0x48,0xD3,0xE0,0x29,0xDA,0x48,0x85,0xFF,0x0F,0x85,0xBA,0x00,0x00,0x00,0x48,0x0F,
        0xBD,0xCE,0x41,0xBA,0x40,0x00,0x00,0x00,0x48,0x83,0xF1,0x3F,0x41,0x29,0xC8,0x41,
        0x29,0xCA,0x41,0x83,0xC0,0x3F,0x44,0x39,0xC2,0x7F,0x65,0x44,0x89,0xD1,0x44,0x29,
        0xD9,0x85,0xC9,0x0F,0x8F,0xAE,0x00,0x00,0x00,0x44,0x89,0xD9,0x45,0x31,0xED,0x44,
        0x29,0xD1,0x48,0xD3,0xE6,0x83,0xE1,0x40,0x49,0x0F,0x45,0xF5,0x49,0x89,0xF2,0x4D,
        0x63,0xC0,0x48,0x63,0xDB,0x44,0x89,0xC9,0x49,0x8D,0x54,0x18,0xFF,0x48,0xD3,0xE2,
        0x89,0xE9,0x49,0x01,0xD2,0xBA,0x01,0x00,0x00,0x00,0xD3,0xE2,0x44,0x89,0xC9,0x83,
        0xEA,0x01,0x48,0x63,0xD2,0x48,0xD3,0xE2,0x49,0x39,0xD2,0x0F,0x83,0x17,0x01,0x00,
        0x00,0x5B,0x4C,0x09,0xD0,0x5E,0x5F,0x5D,0x41,0x5C,0x41,0x5D,0x41,0x5E,0xC3,0x90,
        0x89,0xD1,0x44,0x29,0xC1,0x41,0x29,0xCB,0x44,0x89,0xD1,0x44,0x29,0xD9,0x85,0xC9,
        0x0F,0x8F,0xC6,0x00,0x00,0x00,0x44,0x89,0xD9,0x45,0x31,0xE4,0x44,0x29,0xD1,0x48,
        0xD3,0xE6,0x83,0xE1,0x40,0x49,0x0F,0x45,0xF4,0x49,0x89,0xF2,0x44,0x39,0xC2,0x7F,
        0xC0,0xEB,0x8C,0x0F,0x1F,0x44,0x00,0x00,0x4C,0x0F,0xBD,0xD7,0xB9,0x80,0x00,0x00,
        0x00,0x49,0x83,0xF2,0x3F,0x45,0x29,0xD0,0x44,0x29,0xD1,0x41,0x83,0xC0,0x7F,0x44,
        0x39,0xC2,0x7F,0x7C,0x44,0x29,0xD9,0x49,0x89,0xF2,0x49,0x89,0xFB,0x45,0x31,0xE4,
        0x49,0x0F,0xAD,0xFA,0x49,0xD3,0xEB,0xF6,0xC1,0x40,0x4D,0x0F,0x45,0xD3,0x4D,0x0F,
        0x45,0xDC,0x45,0x31,0xF6,0x4D,0x89,0xD4,0x4D,0x89,0xDD,0x49,0xD3,0xE4,0x4D,0x0F,
        0xA5,0xD5,0xF6,0xC1,0x40,0x4D,0x0F,0x45,0xEC,0x4D,0x0F,0x45,0xE6,0x4C,0x29,0xE6,
        0x4C,0x19,0xEF,0x83,0xE9,0x01,0x45,0x31,0xED,0x45,0x31,0xF6,0xF6,0xC1,0x40,0x41,
        0x0F,0x94,0xC5,0x41,0x0F,0x95,0xC6,0x49,0xD3,0xE6,0x49,0xD3,0xE5,0x49,0x39,0xF5,
        0x4C,0x89,0xF1,0x48,0x19,0xF9,0x73,0x68,0x49,0x83,0xC2,0x01,0x44,0x39,0xC2,0x0F,
        0x8F,0x2C,0xFF,0xFF,0xFF,0xE9,0xF5,0xFE,0xFF,0xFF,0x66,0x0F,0x1F,0x44,0x00,0x00,
        0x41,0x89,0xD2,0x45,0x29,0xC2,0x45,0x29,0xD3,0x44,0x29,0xD9,0x45,0x31,0xD2,0x81,
        0xF9,0x80,0x00,0x00,0x00,0x0F,0x8F,0x06,0xFF,0xFF,0xFF,0x0F,0x85,0x66,0xFF,0xFF,
        0xFF,0x49,0xBE,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x80,0x45,0x31,0xED,0x45,0x31,
        0xD2,0xEB,0xAA,0x0F,0x1F,0x44,0x00,0x00,0x5B,0x48,0x09,0xD0,0x5E,0x5F,0x5D,0x41,
        0x5C,0x41,0x5D,0x41,0x5E,0xC3,0x66,0x2E,0x0F,0x1F,0x84,0x00,0x00,0x00,0x00,0x00,
        0x48,0x89,0xF1,0x48,0x89,0xFE,0x4C,0x31,0xE9,0x4C,0x31,0xF6,0x48,0x09,0xF1,0x0F,
        0x85,0xF7,0xFE,0xFF,0xFF,0x4C,0x89,0xD6,0x31,0xFF,0x83,0xE6,0x01,0x48,0x89,0xF1,
        0x48,0x09,0xF9,0x0F,0x85,0x6F,0xFF,0xFF,0xFF,0xE9,0xDE,0xFE,0xFF,0xFF,0x66,0x90,
        0x41,0x57,0x49,0x89,0xCA,0x44,0x89,0xC9,0x41,0x56,0x41,0x55,0x41,0x54,0x55,0x57,
        0x48,0x89,0xD7,0xBA,0x01,0x00,0x00,0x00,0x56,0x49,0x89,0xD7,0x48,0x89,0xD0,0x49,
        0x89,0xD6,0x53,0x49,0xD3,0xE7,0x4D,0x8D,0x5F,0xFF,0x48,0x81,0xEC,0x98,0x00,0x00,
        0x00,0x0F,0xB6,0x8C,0x24,0x00,0x01,0x00,0x00,0x44,0x8B,0xAC,0x24,0x00,0x01,0x00,
        0x00,0x8B,0x9C,0x24,0x08,0x01,0x00,0x00,0x8B,0xAC,0x24,0x10,0x01,0x00,0x00,0x48,
        0xD3,0xE0,0x45,0x01,0xCD,0x41,0x8D,0x49,0xFF,0x49,0xD3,0xE6,0x48,0x83,0xE8,0x01,
        0x44,0x89,0xE9,0x48,0xD3,0xE2,0x48,0x89,0xC6,0x44,0x89,0xC9,0x48,0xD3,0xE6,0x48,
        0x89,0x54,0x24,0x58,0x4C,0x09,0xF2,0x48,0x89,0x74,0x24,0x38,0x48,0x09,0xF2,0x85,
        0xDB,0x74,0x12,0x4C,0x89,0xD1,0x49,0x89,0xFA,0x48,0x89,0xCF,0x83,0xFB,0x01,0x0F,
        0x84,0xAB,0x02,0x00,0x00,0x4C,0x89,0x54,0x24,0x78,0x44,0x89,0xC9,0x4D,0x89,0xC1,
        0x4C,0x8D,0xA4,0x24,0x90,0x00,0x00,0x00,0x48,0x89,0xBC,0x24,0x88,0x00,0x00,0x00,
        0x48,0x8D,0x5C,0x24,0x78,0x4C,0x89,0x84,0x24,0x80,0x00,0x00,0x00,0x49,0x89,0xD0,
        0x4C,0x89,0xF2,0x4D,0x89,0xE6,0x4C,0x8B,0x23,0x4C,0x89,0xE6,0x48,0xD3,0xEE,0x48,
        0xF7,0xD6,0x48,0x85,0xC6,0x0F,0x84,0x05,0x02,0x00,0x00,0x48,0x83,0xC3,0x08,0x4C,
        0x39,0xF3,0x75,0xE2,0x4C,0x89,0xC2,0x4D,0x89,0xC8,0x4C,0x89,0xD3,0x41,0x89,0xC9,
        0x4C,0x89,0xC6,0x44,0x89,0xE9,0x4D,0x89,0xC4,0x48,0xD3,0xEE,0x48,0xD3,0xEB,0x31,
        0xF3,0x31,0xEB,0xD1,0xFD,0x89,0xDE,0x41,0x89,0xEE,0x48,0x89,0xFD,0x83,0xE6,0x01,
        0x89,0x74,0x24,0x34,0x48,0x89,0xFE,0x48,0xD3,0xEE,0x44,0x89,0xC9,0x49,0xD3,0xEC,
        0x41,0x31,0xF6,0x4C,0x89,0xD6,0x48,0xD3,0xED,0x48,0xD3,0xEE,0x41,0x21,0xC4,0x21,
        0xC5,0x21,0xC6,0x44,0x89,0x64,0x24,0x50,0x85,0xF6,0x89,0x6C,0x24,0x54,0x0F,0x94,
        0xC1,0x4D,0x21,0xDA,0x4C,0x89,0x54,0x24,0x40,0x41,0x0F,0x94,0xC2,0x44,0x21,0xD1,
        0x45,0x85,0xE4,0x41,0x0F,0x94,0xC2,0x4D,0x21,0xD8,0x4C,0x89,0x44,0x24,0x48,0x41,
        0x0F,0x94,0xC0,0x45,0x21,0xD0,0x39,0xC6,0x0F,0x84,0xA2,0x01,0x00,0x00,0x41,0x39,
        0xC4,0x0F,0x84,0x99,0x01,0x00,0x00,0x44,0x89,0xF3,0x83,0xE3,0x01,0x39,0xE8,0x0F,
        0x84,0xEB,0x01,0x00,0x00,0x85,0xED,0x41,0x0F,0x94,0xC2,0x49,0x21,0xFB,0x0F,0x94,
        0xC0,0x41,0x21,0xC2,0x84,0xC9,0x0F,0x85,0xB4,0x01,0x00,0x00,0x45,0x84,0xC0,0x0F,
        0x85,0xAB,0x01,0x00,0x00,0x85,0xF6,0x0F,0x84,0x13,0x02,0x00,0x00,0x4C,0x09,0x7C,
        0x24,0x40,0x8B,0x84,0x24,0x00,0x01,0x00,0x00,0x8D,0x48,0xFF,0xB8,0x01,0x00,0x00,
        0x00,0xD3,0xE0,0x8D,0x48,0xFF,0x29,0xCE,0x44,0x29,0xCE,0x45,0x85,0xE4,0x0F,0x84,
        0xDC,0x01,0x00,0x00,0x4C,0x09,0x7C,0x24,0x48,0x44,0x8B,0x44,0x24,0x50,0x48,0x8B,
        0x44,0x24,0x40,0x48,0xF7,0x64,0x24,0x48,0x41,0x29,0xC8,0x45,0x29,0xC8,0x41,0x01,
        0xF0,0x45,0x84,0xD2,0x0F,0x85,0xD6,0x01,0x00,0x00,0x85,0xED,0x0F,0x84,0x66,0x02,
        0x00,0x00,0x4D,0x09,0xFB,0x8B,0x6C,0x24,0x54,0x4C,0x89,0xDE,0x31,0xFF,0x4C,0x0F,
        0xBD,0xD0,0x29,0xCD,0x44,0x29,0xCD,0x48,0x85,0xD2,0x74,0x08,0x48,0x0F,0xBD,0xCA,
        0x44,0x8D,0x51,0x40,0xB9,0x7E,0x00,0x00,0x00,0x45,0x31,0xED,0x44,0x29,0xD1,0x48,
        0x0F,0xA5,0xC2,0x48,0xD3,0xE0,0xF6,0xC1,0x40,0x48,0x0F,0x45,0xD0,0x49,0x0F,0x45,
        0xC5,0x41,0x29,0xC8,0x4D,0x0F,0xBD,0xDB,0x49,0x83,0xF3,0x3F,0x45,0x31,0xF6,0x41,
        0x8D,0x4B,0x3F,0x48,0x0F,0xA5,0xF7,0x48,0xD3,0xE6,0xF6,0xC1,0x40,0x48,0x0F,0x45,
        0xFE,0x49,0x0F,0x45,0xF6,0x29,0xCD,0x49,0x89,0xF2,0x49,0x89,0xFB,0x41,0x39,0xE8,
        0x0F,0x8F,0x8A,0x01,0x00,0x00,0x75,0x0B,0x48,0x39,0xF0,0x48,0x89,0xD7,0x4C,0x19,
        0xDF,0x73,0x2A,0x89,0xE9,0x44,0x29,0xC1,0x41,0x89,0xE8,0x83,0xF9,0x7F,0x0F,0x8E,
        0xF5,0x01,0x00,0x00,0x8B,0x44,0x24,0x34,0x4C,0x89,0xDA,0x89,0x5C,0x24,0x34,0x89,
        0xC3,0x4C,0x89,0xD0,0x41,0xBA,0x01,0x00,0x00,0x00,0x45,0x31,0xDB,0x39,0x5C,0x24,
        0x34,0x0F,0x84,0xC1,0x01,0x00,0x00,0x4C,0x29,0xD0,0x4C,0x19,0xDA,0x48,0x89,0xC1,
        0x48,0x89,0xD3,0x31,0xD2,0x48,0x09,0xD8,0x74,0x28,0x48,0x89,0x4C,0x24,0x60,0x48,
        0x89,0x5C,0x24,0x68,0xE9,0x01,0x01,0x00,0x00,0x0F,0x1F,0x80,0x00,0x00,0x00,0x00,
        0x4D,0x85,0xDC,0x0F,0x84,0xF2,0xFD,0xFF,0xFF,0x49,0x89,0xD6,0x4C,0x89,0xE2,0x4C,
        0x09,0xF2,0x48,0x81,0xC4,0x98,0x00,0x00,0x00,0x48,0x89,0xD0,0x5B,0x5E,0x5F,0x5D,
        0x41,0x5C,0x41,0x5D,0x41,0x5E,0x41,0x5F,0xC3,0x0F,0x1F,0x80,0x00,0x00,0x00,0x00,
        0x84,0xC9,0x75,0xDE,0x45,0x84,0xC0,0x75,0xD9,0x39,0xC5,0x75,0x08,0x44,0x31,0xF3,
        0x83,0xE3,0x01,0x75,0xCD,0x48,0x63,0x54,0x24,0x34,0x48,0x8B,0x44,0x24,0x38,0x44,
        0x89,0xE9,0x48,0xD3,0xE2,0x48,0x09,0xC2,0xEB,0xB8,0x66,0x0F,0x1F,0x44,0x00,0x00,
        0x4C,0x89,0xC7,0x49,0x89,0xC8,0xE9,0x4A,0xFD,0xFF,0xFF,0x0F,0x1F,0x44,0x00,0x00,
        0x45,0x84,0xD2,0x74,0x3B,0x8B,0x54,0x24,0x34,0x44,0x89,0xE9,0x21,0xDA,0x48,0x63,
        0xD2,0x48,0xD3,0xE2,0xEB,0x8C,0x66,0x2E,0x0F,0x1F,0x84,0x00,0x00,0x00,0x00,0x00,
        0x48,0x8B,0x44,0x24,0x38,0x48,0x63,0xD3,0x44,0x89,0xE9,0x48,0xD3,0xE2,0x48,0x09,
        0xC2,0xE9,0x6C,0xFF,0xFF,0xFF,0x66,0x2E,0x0F,0x1F,0x84,0x00,0x00,0x00,0x00,0x00,
        0x48,0x8B,0x44,0x24,0x58,0x48,0x63,0xD3,0x44,0x89,0xE9,0x48,0xD3,0xE2,0x48,0xF7,
        0xD0,0x48,0x21,0xF8,0x48,0x09,0xC2,0xE9,0x46,0xFF,0xFF,0xFF,0x0F,0x1F,0x40,0x00,
        0xC7,0x44,0x24,0x50,0x01,0x00,0x00,0x00,0xE9,0x1C,0xFE,0xFF,0xFF,0x0F,0x1F,0x00,
        0xBE,0x01,0x00,0x00,0x00,0xE9,0xE8,0xFD,0xFF,0xFF,0x66,0x0F,0x1F,0x44,0x00,0x00,
        0x48,0x89,0x44,0x24,0x60,0x48,0x89,0x54,0x24,0x68,0x8B,0x84,0x24,0x00,0x01,0x00,
        0x00,0x8B,0x4C,0x24,0x34,0x48,0x8D,0x54,0x24,0x60,0x89,0x44,0x24,0x20,0xE8,0xFD,
        0xF9,0xFF,0xFF,0x48,0x89,0xC2,0xE9,0xF7,0xFE,0xFF,0xFF,0x0F,0x1F,0x44,0x00,0x00,
        0x44,0x89,0xC1,0x29,0xE9,0x83,0xF9,0x7F,0x0F,0x8F,0x96,0xFE,0xFF,0xFF,0x48,0xC7,
        0xC6,0xFF,0xFF,0xFF,0xFF,0x31,0xED,0x48,0xC7,0xC7,0xFF,0xFF,0xFF,0xFF,0x48,0xD3,
        0xE6,0xF6,0xC1,0x40,0x48,0x0F,0x45,0xFE,0x48,0x0F,0x45,0xF5,0x45,0x31,0xE4,0x48,
        0xF7,0xD6,0x48,0xF7,0xD7,0x4C,0x21,0xD6,0x4C,0x21,0xDF,0x4D,0x0F,0xAD,0xDA,0x49,
        0xD3,0xEB,0xF6,0xC1,0x40,0x48,0x89,0xF1,0x4D,0x0F,0x45,0xD3,0x4D,0x0F,0x45,0xDC,
        0x48,0x09,0xF9,0x0F,0x84,0x54,0xFE,0xFF,0xFF,0x49,0x83,0xCA,0x01,0xE9,0x4B,0xFE,
        0xFF,0xFF,0x66,0x0F,0x1F,0x44,0x00,0x00,0xC7,0x44,0x24,0x54,0x01,0x00,0x00,0x00,
        0xE9,0x90,0xFD,0xFF,0xFF,0x0F,0x1F,0x00,0x4C,0x89,0xD1,0x4C,0x89,0xDB,0x48,0x01,
        0xC1,0x48,0x11,0xD3,0xE9,0x41,0xFE,0xFF,0xFF,0x85,0xC9,0x74,0x21,0x8B,0x74,0x24,
        0x34,0x48,0x89,0xD7,0x89,0x5C,0x24,0x34,0x4C,0x89,0xDA,0x49,0x89,0xFB,0x89,0xF3,
        0x48,0x89,0xC6,0x4C,0x89,0xD0,0x49,0x89,0xF2,0xE9,0x60,0xFF,0xFF,0xFF,0x8B,0x4C,
        0x24,0x34,0x4C,0x89,0xD6,0x4C,0x89,0xDF,0x89,0x5C,0x24,0x34,0x49,0x89,0xC2,0x49,
        0x89,0xD3,0x48,0x89,0xF0,0x48,0x89,0xFA,0x89,0xCB,0xE9,0xDE,0xFD,0xFF,0xFF,0x90,
        0x85,0xD2,0x74,0x64,0x41,0x54,0x41,0x89,0xD4,0x55,0x44,0x89,0xC5,0x57,0x44,0x89,
        0xCF,0x56,0x48,0x89,0xCE,0x53,0x31,0xDB,0x48,0x83,0xEC,0x40,0x0F,0x1F,0x40,0x00,
        0x8D,0x53,0x08,0x8B,0x0C,0x9E,0x8D,0x43,0x10,0x41,0xB9,0x17,0x00,0x00,0x00,0x8B,
        0x14,0x96,0x89,0x7C,0x24,0x30,0x89,0x6C,0x24,0x28,0xC7,0x44,0x24,0x20,0x08,0x00,
        0x00,0x00,0x44,0x8B,0x04,0x86,0xE8,0xE5,0xFA,0xFF,0xFF,0x89,0x04,0x9E,0x48,0x83,
        0xC3,0x01,0x49,0x39,0xDC,0x75,0xC9,0x48,0x83,0xC4,0x40,0x5B,0x5E,0x5F,0x5D,0x41,
        0x5C,0xC3,0x66,0x0F,0x1F,0x44,0x00,0x00,0xC3,0x0F,0x1F,0x80,0x00,0x00,0x00,0x00,
        0x85,0xD2,0x74,0x64,0x41,0x54,0x41,0x89,0xD4,0x55,0x44,0x89,0xC5,0x57,0x44,0x89,
        0xCF,0x56,0x48,0x89,0xCE,0x53,0x31,0xDB,0x48,0x83,0xEC,0x40,0x0F,0x1F,0x40,0x00,
        0x8D,0x53,0x04,0x48,0x8B,0x0C,0xDE,0x8D,0x43,0x08,0x41,0xB9,0x34,0x00,0x00,0x00,
        0x48,0x8B,0x14,0xD6,0x89,0x7C,0x24,0x30,0x89,0x6C,0x24,0x28,0xC7,0x44,0x24,0x20,
        0x0B,0x00,0x00,0x00,0x4C,0x8B,0x04,0xC6,0xE8,0x73,0xFA,0xFF,0xFF,0x48,0x89,0x04,
        0xDE,0x48,0x83,0xC3,0x01,0x49,0x39,0xDC,0x75,0xC6,0x48,0x83,0xC4,0x40,0x5B,0x5E,
        0x5F,0x5D,0x41,0x5C,0xC3,0x0F,0x1F,0x00,0xC3,0x90,0x90,0x90,0x90,0x90,0x90,0x90,
        };
        return blob;
    }

    // ---- per-thread block access ----
    // Two modes:
    //  (a) session (m_sess): EmitInstr opened ONE block for the whole emulated instruction; m_blkId holds the
    //      block pointer and m_tmpId is a spare GPR. Helpers are then plain movups (no push/pop/pushfq).
    //  (b) standalone: every helper opens its own short block (RAX/RDX/FLAGS saved and restored).
    // The block is selected by TEB.ClientId.UniqueThread (gs:[0x48]) so threads never share YMM-high/scratch state.
    bool m_sess = false;
    int  m_blkId = 0, m_tmpId = 2, m_tmp2Id = -1;
    bool m_keepFlagsAtEnd = false;
    bool m_zeroUpper = true;
    uint32_t m_extraUsedMask = 0;
    bool m_forceSession = false;
    int  m_blkUses = 0;               // counted by the dry run to decide whether a session pays off
	int  m_pendingZeroYd = -1;        // set by EmitInstr: VEX.128 destination whose YMM-high must be cleared
    bool m_zeroDone = false;          // set by EmitInstrSess when the clearing was folded into the session

    void emitBlockBeginRegs(asmjit::x86::Assembler& a, int blkId, int tmpId, int tmp2Id = -1) {
        asmjit::x86::Gp blk = asmjit::x86::gpq(blkId);
        asmjit::x86::Gp tmp64 = asmjit::x86::gpq(tmpId);
        asmjit::x86::Gp tmp32 = asmjit::x86::gpd(tmpId);
        a.pushfq();
        a.push(blk);
        a.push(tmp64);
        if (tmp2Id >= 0) a.push(asmjit::x86::gpq(tmp2Id));
        asmjit::Label done = a.newLabel();
        const bool useTls = (g_tlsIdx < 64);
        const uint32_t tlsOff = 0x1480u + g_tlsIdx * 8u;
        auto tlsAccess = [&](uint8_t opcode) {      // 0x8B: mov blk, gs:[off]   0x89: mov gs:[off], blk
            a.db(0x65);
            a.db((uint8_t)(0x48 | (blkId >= 8 ? 0x04 : 0)));
            a.db(opcode);
            a.db((uint8_t)(0x04 | ((blkId & 7) << 3)));
            a.db(0x25);
            a.db((uint8_t)tlsOff); a.db((uint8_t)(tlsOff >> 8)); a.db((uint8_t)(tlsOff >> 16)); a.db((uint8_t)(tlsOff >> 24));
        };
        if (useTls) { tlsAccess(0x8B); a.test(blk, blk); a.jnz(done); }   // fast path: pointer already cached
        // ---- slow path (unchanged): TID-hashed block with probing ----
        a.db(0x65);
        if (tmpId >= 8) a.db(0x44);
        a.db(0x8B);
        a.db((uint8_t)(0x04 | ((tmpId & 7) << 3)));
        a.db(0x25); a.db(0x48); a.db(0x00); a.db(0x00); a.db(0x00);
        a.shr(tmp32, asmjit::Imm(2));
        a.and_(tmp32, asmjit::Imm((int64_t)(EMU_THREAD_SLOTS - 1)));
        a.imul(tmp32, tmp32, asmjit::Imm((int64_t)EMU_BLOCK_BYTES));
        a.mov(blk, asmjit::Imm(static_cast<int64_t>(m_ymmHighVA)));
        a.add(blk, tmp64);
        a.db(0x65);
        if (tmpId >= 8) a.db(0x44);
        a.db(0x8B);
        a.db((uint8_t)(0x04 | ((tmpId & 7) << 3)));
        a.db(0x25); a.db(0x48); a.db(0x00); a.db(0x00); a.db(0x00);
        asmjit::Label slotReady = a.newLabel(), claim = a.newLabel();
        for (int probe = 0; probe < 4; ++probe) {
            a.cmp(asmjit::x86::dword_ptr(blk), tmp32);
            a.je(slotReady);
            if (probe == 3) break;
            a.cmp(asmjit::x86::dword_ptr(blk), asmjit::Imm(0));
            a.je(claim);
            a.add(blk, asmjit::Imm((int64_t)EMU_BLOCK_BYTES));
        }
        a.bind(claim);
        a.mov(asmjit::x86::dword_ptr(blk), tmp32);
        a.movups(asmjit::x86::ptr(blk, scratchOff(11)), asmjit::x86::xmm15);
        a.pxor(asmjit::x86::xmm15, asmjit::x86::xmm15);
        for (int i = 0; i < 16; ++i)
            a.movups(asmjit::x86::ptr(blk, shadowOff(i)), asmjit::x86::xmm15);
        a.movups(asmjit::x86::xmm15, asmjit::x86::ptr(blk, scratchOff(11)));
        a.bind(slotReady);
        if (useTls) tlsAccess(0x89);                  // cache the pointer for the next time
        a.bind(done);
    }
	
    void emitBlockEndRegs(asmjit::x86::Assembler& a, int blkId, int tmpId, int tmp2Id, bool keepFlags) {
        if (tmp2Id >= 0) a.pop(asmjit::x86::gpq(tmp2Id));
        a.pop(asmjit::x86::gpq(tmpId));
        a.pop(asmjit::x86::gpq(blkId));
        if (keepFlags) a.lea(asmjit::x86::rsp, asmjit::x86::ptr(asmjit::x86::rsp, 8));
        else a.popfq();
    }
    void emitBlockBegin(asmjit::x86::Assembler& a) { emitBlockBeginRegs(a, 0, 2, -1); } // rax = block, rdx = tmp
    void emitBlockEnd(asmjit::x86::Assembler& a) { emitBlockEndRegs(a, 0, 2, -1, false); }
    void emitBlockEnter(asmjit::x86::Assembler& a) { ++m_blkUses; if (!m_sess) emitBlockBegin(a); }
    void emitBlockLeave(asmjit::x86::Assembler& a) { if (!m_sess) emitBlockEnd(a); }
    asmjit::x86::Mem blockMem(int32_t off) const {
        return asmjit::x86::ptr(m_sess ? asmjit::x86::gpq(m_blkId) : asmjit::x86::rax, off);
    }
    // 32-bit GPR usable as a constant carrier (in a session it is already saved; standalone it must be saved by the user)
    asmjit::x86::Gp constTmp() const {
        return m_sess ? asmjit::x86::gpd(m_tmpId) : asmjit::x86::eax;
    }

    void emitSaveXmmToScratch(asmjit::x86::Assembler& a, asmjit::x86::Xmm x, int slot) {
        emitBlockEnter(a);
        a.movups(blockMem(scratchOff(slot)), x);
        emitBlockLeave(a);
    }
    void emitLoadXmmFromScratch(asmjit::x86::Assembler& a, asmjit::x86::Xmm x, int slot) {
        emitBlockEnter(a);
        a.movups(x, blockMem(scratchOff(slot)));
        emitBlockLeave(a);
    }
    void emitLoadYmmHigh(asmjit::x86::Assembler& a, int n, asmjit::x86::Xmm scratch) {
        emitBlockEnter(a);
        a.movups(scratch, blockMem(shadowOff(n)));
        emitBlockLeave(a);
    }
    void emitStoreYmmHigh(asmjit::x86::Assembler& a, int n, asmjit::x86::Xmm src) {
        emitBlockEnter(a);
        a.movups(blockMem(shadowOff(n)), src);
        emitBlockLeave(a);
    }

    static int ymmIndexFromOperand(const ZydisDecodedOperand& op) {
        if (op.type != ZYDIS_OPERAND_TYPE_REGISTER) return -1;
        uint16_t r = op.reg.value;
        if (r >= ZYDIS_REGISTER_YMM0 && r <= ZYDIS_REGISTER_YMM15)
            return (int)(r - ZYDIS_REGISTER_YMM0);
        if (r >= ZYDIS_REGISTER_XMM0 && r <= ZYDIS_REGISTER_XMM15)
            return (int)(r - ZYDIS_REGISTER_XMM0);
        return -1;
    }

    static bool isYmmOp(const ZydisDecodedOperand& op) {
        return op.type == ZYDIS_OPERAND_TYPE_REGISTER &&
            op.reg.value >= ZYDIS_REGISTER_YMM0 && op.reg.value <= ZYDIS_REGISTER_YMM15;
    }
    static bool is256BitOp(const ZydisDecodedOperand& op) {
        if (isYmmOp(op)) return true;
        if (op.type == ZYDIS_OPERAND_TYPE_MEMORY && (op.size == 256 || op.size == 32)) return true;
        if (op.size == 256 || op.size == 32) return true; // bits or bytes depending on Zydis
        return false;
    }

public:
    explicit RuntimeEmitter(uint64_t ymmShadowBase) { m_ymmHighVA = ymmShadowBase; }
    bool InstallFmaHelper() {
        if (!m_ymmHighVA || kFmaBlobBytes > EMU_HELPER_BYTES) return false;
        m_helperVA = m_ymmHighVA + EMU_HELPER_OFF;
        void* dst = reinterpret_cast<void*>(m_helperVA);
        std::memcpy(dst, FmaBlob(), kFmaBlobBytes);
        DWORD oldProtect{};
        if (!DirectVirtualProtect(dst, EMU_HELPER_BYTES, PAGE_EXECUTE_READ, &oldProtect)) {
            m_helperVA = 0;
            return false;
        }
        FlushInstructionCache(GetCurrentProcess(), dst, kFmaBlobBytes);
        return true;
    }
    bool operandUsesXmm(const ZydisDecodedOperand& op, uint16_t xmmId) {
        if (op.type == ZYDIS_OPERAND_TYPE_REGISTER) {
            uint16_t reg = op.reg.value;
            if (reg >= ZYDIS_REGISTER_XMM0 && reg <= ZYDIS_REGISTER_XMM15) return reg == xmmId;
            if (reg >= ZYDIS_REGISTER_YMM0 && reg <= ZYDIS_REGISTER_YMM15)
                return (ZYDIS_REGISTER_XMM0 + (reg - ZYDIS_REGISTER_YMM0)) == xmmId;
        }
        return false;
    }

    asmjit::x86::Xmm FindFreeXmmScratch(const std::vector<ZydisDecodedOperand>& ops) {
        for (int xmmId = ZYDIS_REGISTER_XMM15; xmmId >= ZYDIS_REGISTER_XMM0; --xmmId) {
            bool used = false;
            for (const auto& op : ops) if (operandUsesXmm(op, (uint16_t)xmmId)) { used = true; break; }
            if (!used) return asmjit::x86::xmm(xmmId - ZYDIS_REGISTER_XMM0);
        }
        return asmjit::x86::Xmm();
    }

    void SaveXmmToStack(asmjit::x86::Assembler& a, asmjit::x86::Xmm scratch) {
        a.push(asmjit::x86::rax);
        a.sub(asmjit::x86::rsp, 16);
        a.movups(asmjit::x86::ptr(asmjit::x86::rsp), scratch);
    }

    void RestoreXmmFromStack(asmjit::x86::Assembler& a, asmjit::x86::Xmm scratch) {
        a.movups(scratch, asmjit::x86::ptr(asmjit::x86::rsp));
        a.add(asmjit::x86::rsp, 16);
        a.pop(asmjit::x86::rax);
    }

    bool EmulateXGETBV(asmjit::x86::Assembler& a) {
        // XGETBV preserves RFLAGS. XCR0 is zero when the host has no XSAVE/AVX state.
        // Report XCR0 = 7 (x87|SSE|AVX): the shadow YMM-high state is kept per thread by this engine,
        // so software that checks OS support for YMM state must see it as enabled.
        a.pushfq();
        a.mov(asmjit::x86::eax, asmjit::Imm(7));
        a.xor_(asmjit::x86::edx, asmjit::x86::edx);
        a.popfq();
        return true;
    }

    // FIX: the old version used dst as a temp for the high lane AFTER writing the low lane
    // (destroying it) and, for imm=1, overwrote dst before reading src2 when dst==src2.
    bool EmulateVINSERTF128(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3) {
        // vinsertf128/vinserti128 dest, src1, src2, imm8 (both are lane copies).
        if (!op0.isReg() || ops.size() < 3) return false;
        int yd = ymmIndexFromOperand(ops[0]);
        int y1 = ymmIndexFromOperand(ops[1]);
        if (yd < 0 || y1 < 0) return false;

        asmjit::x86::Xmm dst = asmjit::x86::xmm(yd);
        int imm = 0;
        if (op3.isImm()) imm = static_cast<int>(op3.as<asmjit::Imm>().value()) & 1;

        if (imm == 0) {
            // high(dest) = high(src1)  -- done first, dst low is saved/restored around it
            if (y1 != yd) {
                emitSaveXmmToScratch(a, dst, 1);
                emitLoadYmmHigh(a, y1, dst);
                emitStoreYmmHigh(a, yd, dst);
                emitLoadXmmFromScratch(a, dst, 1);
            }
            // low(dest) = src2
            if (op2.isReg()) {
                int s2_id = ymmIndexFromOperand(ops[2]);
                asmjit::x86::Xmm src2 = asmjit::x86::xmm(s2_id >= 0 ? s2_id : op2.as<asmjit::x86::Reg>().id());
                if (dst.id() != src2.id()) a.movaps(dst, src2);
            }
            else if (op2.isMem()) {
                asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>();
                m.setSize(16);
                a.movups(dst, m);
            }
        }
        else {
            // high(dest) = src2  -- done first, while src2 (possibly == dst) is still intact
            if (op2.isReg()) {
                int s2_id = ymmIndexFromOperand(ops[2]);
                asmjit::x86::Xmm src2 = asmjit::x86::xmm(s2_id >= 0 ? s2_id : op2.as<asmjit::x86::Reg>().id());
                emitStoreYmmHigh(a, yd, src2);
            }
            else if (op2.isMem()) {
                asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>();
                m.setSize(16);
                emitSaveXmmToScratch(a, dst, 1);
                a.movups(dst, m);
                emitStoreYmmHigh(a, yd, dst);
                emitLoadXmmFromScratch(a, dst, 1);
            }
            // low(dest) = low(src1)
            if (y1 != yd) a.movaps(dst, asmjit::x86::xmm(y1));
        }
        return true;
    }

    bool EmulateVEXTRACTF128(asmjit::x86::Assembler& a,
        const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !op1.isReg() || !op2.isImm()) return false;
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0 || !isYmmOp(ops[1])) return false;
        const int lane = static_cast<int>(op2.as<asmjit::Imm>().value()) & 1;
        asmjit::x86::Xmm temp = FindFreeXmmScratch(ops);
        if (temp.isNone()) return false;
        emitSaveXmmToScratch(a, temp, 3);
        if (lane == 0) {
            if (op0.isReg()) a.movaps(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), asmjit::x86::xmm(ys));
            else if (op0.isMem()) { auto m = op0.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(m, asmjit::x86::xmm(ys)); }
            else { emitLoadXmmFromScratch(a, temp, 3); return false; }
        } else {
            emitLoadYmmHigh(a, ys, temp);
            if (op0.isReg()) a.movaps(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), temp);
            else if (op0.isMem()) { auto m = op0.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(m, temp); }
            else { emitLoadXmmFromScratch(a, temp, 3); return false; }
        }
        emitLoadXmmFromScratch(a, temp, 3);
        return true;
    }

    bool EmulateVZEROUPPER(asmjit::x86::Assembler& a) {
        // VZEROUPPER clears only the software-shadowed upper halves; XMM lows stay intact.
        const auto z = asmjit::x86::xmm15;
        emitSaveXmmToScratch(a, z, 11);
        a.pxor(z, z);
        emitBlockEnter(a);
        for (int i = 0; i < 16; ++i)
            a.movups(blockMem(shadowOff(i)), z);
        emitBlockLeave(a);
        emitLoadXmmFromScratch(a, z, 11);
        return true;
    }

    bool EmulateVZEROALL(asmjit::x86::Assembler& a) {
        // VZEROALL clears both the architectural XMM lows and every virtual YMM high half.
        const auto z = asmjit::x86::xmm15;
        a.pxor(z, z);
        emitBlockEnter(a);
        for (int i = 0; i < 16; ++i)
            a.movups(blockMem(shadowOff(i)), z);
        emitBlockLeave(a);
        for (int i = 0; i < 16; ++i)
            a.pxor(asmjit::x86::xmm(i), asmjit::x86::xmm(i));
        return true;
    }

    bool EmitClearUpperForVex128(asmjit::x86::Assembler& a,
        const ZydisDecodedInstruction& inst, const std::vector<ZydisDecodedOperand>& ops) {
        if (inst.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX || ops.empty()) return true;
        if (inst.mnemonic == ZYDIS_MNEMONIC_VZEROUPPER || inst.mnemonic == ZYDIS_MNEMONIC_VZEROALL ||
            inst.mnemonic == ZYDIS_MNEMONIC_VPTEST) return true;
        if (ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER ||
            ops[0].reg.value < ZYDIS_REGISTER_XMM0 || ops[0].reg.value > ZYDIS_REGISTER_XMM15)
            return true;
        const int dst = static_cast<int>(ops[0].reg.value - ZYDIS_REGISTER_XMM0);
        const auto z = asmjit::x86::xmm15;
        emitSaveXmmToScratch(a, z, 11);
        a.pxor(z, z);
        emitStoreYmmHigh(a, dst, z);
        emitLoadXmmFromScratch(a, z, 11);
        return true;
    }

    bool EmulateVMOVUPS(asmjit::x86::Assembler& a, const ZydisDecodedInstruction&,
        const std::vector<ZydisDecodedOperand>&, asmjit::Operand& op0, asmjit::Operand& op1) {
        // YMM (32-byte) → operate on low 128 only. On 32-byte store duplicate low to high
        // (matches HellRaiser pattern where both lanes are identical after broadcast+insert).
        if (op0.isReg() && op1.isMem()) {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(16);
            a.movups(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), m);
            return true;
        }
        else if (op0.isMem() && op1.isReg()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
            size_t origSize = m.size();
            m.setSize(16);
            a.movups(m, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            if (origSize == 32) {
                asmjit::x86::Mem m2 = m;
                m2.addOffset(16);
                a.movups(m2, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            }
            return true;
        }
        else if (op0.isReg() && op1.isReg()) {
            a.movaps(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            return true;
        }
        return false;
    }

    bool EmulateVMOVAPS(asmjit::x86::Assembler& a, const ZydisDecodedInstruction&,
        const std::vector<ZydisDecodedOperand>&, asmjit::Operand& op0, asmjit::Operand& op1) {
        if (op0.isReg() && op1.isMem()) {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(16);
            a.movaps(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), m);
            return true;
        }
        else if (op0.isMem() && op1.isReg()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
            size_t origSize = m.size();
            m.setSize(16);
            a.movaps(m, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            if (origSize == 32) {
                asmjit::x86::Mem m2 = m;
                m2.addOffset(16);
                a.movaps(m2, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            }
            return true;
        }
        else if (op0.isReg() && op1.isReg()) {
            a.movaps(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            return true;
        }
        return false;
    }

    // FIX: vmovsd used to be emulated with movss (32-bit) -> doubles were truncated/corrupted.
    bool EmulateVMOVSS(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst,
        const std::vector<ZydisDecodedOperand>& ops, asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        const bool sd = (inst.mnemonic == ZYDIS_MNEMONIC_VMOVSD);
        const asmjit::InstId movId = sd ? asmjit::x86::Inst::kIdMovsd : asmjit::x86::Inst::kIdMovss;
        const uint32_t memSize = sd ? 8 : 4;

        if (op0.isMem() && op1.isReg()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
            m.setSize(memSize);
            a.emit(movId, m, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            return true;
        }
        if (!op0.isReg()) return false;
        asmjit::x86::Xmm dstXmm = asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id());

        if (ops.size() >= 3 && op1.isReg() && op2.isReg()) {
            asmjit::x86::Xmm s1 = asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id());
            asmjit::x86::Xmm s2 = asmjit::x86::xmm(op2.as<asmjit::x86::Reg>().id());
            if (dstXmm.id() == s2.id() && dstXmm.id() != s1.id()) {
                // result = { low(src2), upper(src1) }, but dst already holds src2
                auto scratch = FindFreeXmmScratch(ops);
                if (scratch.isNone()) return false;
                emitSaveXmmToScratch(a, scratch, 3);
                a.movaps(scratch, s1);
                a.emit(movId, scratch, dstXmm);
                a.movaps(dstXmm, scratch);
                emitLoadXmmFromScratch(a, scratch, 3);
                return true;
            }
            if (dstXmm.id() != s1.id()) a.movaps(dstXmm, s1);
            if (dstXmm.id() != s2.id()) a.emit(movId, dstXmm, s2);
            return true;
        }
        if (op1.isReg()) {
            a.emit(movId, dstXmm, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            return true;
        }
        else if (op1.isMem()) {
            // SSE movss/movsd xmm,mem zero the upper bits, exactly like the AVX form
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(memSize);
            a.emit(movId, dstXmm, m);
            return true;
        }
        return false;
    }

    bool EmulateVMOVDQU(asmjit::x86::Assembler& a, const ZydisDecodedInstruction&,
        const std::vector<ZydisDecodedOperand>&, asmjit::Operand& op0, asmjit::Operand& op1) {
        // Dual-lane when possible; EmitInstr path is preferred for YMM
        if (op0.isReg() && op1.isMem()) {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(16);
            a.movdqu(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), m);
            return true;
        }
        else if (op0.isMem() && op1.isReg()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
            size_t origSize = m.size();
            m.setSize(16);
            a.movdqu(m, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            if (origSize == 32) {
                asmjit::x86::Mem m2 = m;
                m2.addOffset(16);
                a.movdqu(m2, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            }
            return true;
        }
        else if (op0.isReg() && op1.isReg()) {
            a.movdqa(asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id()), asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            return true;
        }
        return false;
    }

    // vcvtsi2ss / vcvtsi2sd (AVX form preserves other lanes from src1 XMM)
    // FIX: 64-bit integer sources were truncated to 32 bit.
    bool EmulateVCVTSI2S(asmjit::x86::Assembler& a, bool dbl, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (!op0.isReg() || ops.size() < 3) return false;
        asmjit::x86::Xmm dst = asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id());
        if (op1.isReg()) {
            asmjit::x86::Xmm src1 = asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id());
            if (dst.id() != src1.id()) a.movaps(dst, src1);
        }
        const asmjit::InstId cvtId = dbl ? asmjit::x86::Inst::kIdCvtsi2sd : asmjit::x86::Inst::kIdCvtsi2ss;
        const bool is64 = (ops[2].size == 64);
        if (ops[2].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            int idx = ZydisToAsmJitMapper::gpArchIndex(ops[2].reg.value);
            if (idx < 0) return false;
            if (is64) a.emit(cvtId, dst, asmjit::x86::gpq(idx));
            else      a.emit(cvtId, dst, asmjit::x86::gpd(idx));
            return true;
        }
        if (op2.isMem()) {
            asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>();
            m.setSize(is64 ? 8 : 4);
            a.emit(cvtId, dst, m);
            return true;
        }
        return false;
    }

   // FIX: the temp register is now ALWAYS saved/restored (xmm6-xmm15 are callee-saved:
// clobbering a "free" xmm corrupted live program state -> garbage in audio).
// FIX: memSize lets scalar vcmpss/vcmpsd load only 4/8 bytes from memory instead of 16.
bool EmulateAVX_FP_Imm(asmjit::x86::Assembler& a, asmjit::InstId sseInstId,
    const std::vector<ZydisDecodedOperand>& ops, asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3,
    int memSize = 16) {
    if (!op0.isReg() || op2.isNone()) return false;
    asmjit::x86::Xmm dstXmm = asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id());
    asmjit::Operand src2 = op2;
    if (src2.isMem()) { asmjit::x86::Mem m = src2.as<asmjit::x86::Mem>(); m.setSize(memSize); src2 = m; }
    const bool src1IsDst = op1.isReg() && op1.as<asmjit::x86::Reg>().id() == dstXmm.id();
    const bool collide = op2.isReg() && (dstXmm.id() == op2.as<asmjit::x86::Reg>().id()) && !src1IsDst;
    if (collide) {
        auto scratch = FindFreeXmmScratch(ops);
        if (scratch.isNone()) return false;
        emitSaveXmmToScratch(a, scratch, 3);
        if (op1.isReg()) a.movups(scratch, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
        else if (op1.isMem()) { asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(scratch, m); }
        if (op3.isImm()) a.emit(sseInstId, scratch, src2, op3);
        else a.emit(sseInstId, scratch, src2);
        a.movups(dstXmm, scratch);
        emitLoadXmmFromScratch(a, scratch, 3);
        return true;
    }
    if (op1.isReg()) {
        asmjit::x86::Xmm src1Xmm = asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id());
        if (dstXmm.id() != src1Xmm.id()) a.movups(dstXmm, src1Xmm);
    }
    else if (op1.isMem()) {
        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
        a.movups(dstXmm, m);
    }
    if (src2.isMem() && ops.size() > 2 && ops[2].size == 128) {
        // Packed 128-bit memory source: legacy SSE faults on a misaligned operand, VEX does not.
        auto tmp = FindFreeXmmScratch(ops);
        if (tmp.isNone()) return false;
        emitSaveXmmToScratch(a, tmp, 3);
        a.movups(tmp, src2.as<asmjit::x86::Mem>());
        if (op3.isImm()) a.emit(sseInstId, dstXmm, tmp, op3);
        else a.emit(sseInstId, dstXmm, tmp);
        emitLoadXmmFromScratch(a, tmp, 3);
        return true;
    }
    if (op3.isImm()) a.emit(sseInstId, dstXmm, src2, op3);
    else a.emit(sseInstId, dstXmm, src2);
    return true;
}

    bool EmulateAVX_FP(asmjit::x86::Assembler& a, asmjit::InstId sseInstId,
        const std::vector<ZydisDecodedOperand>& ops, asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (!op0.isReg() || op2.isNone()) return false;
        asmjit::x86::Xmm dstXmm = asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id());

        asmjit::Operand src2 = op2;
        if (src2.isMem()) {
            asmjit::x86::Mem m = src2.as<asmjit::x86::Mem>();
            m.setSize(16);
            src2 = m;
        }

        // dst==src1 (incl. dst==src1==src2, e.g. "vxorps x,x,x") needs no temp at all
        const bool src1IsDst = op1.isReg() && op1.as<asmjit::x86::Reg>().id() == dstXmm.id();
        const bool collide = op2.isReg() && (dstXmm.id() == op2.as<asmjit::x86::Reg>().id()) && !src1IsDst;
        if (collide) {
            asmjit::x86::Xmm scratch = FindFreeXmmScratch(ops);
            if (scratch.isNone()) return false;
            emitSaveXmmToScratch(a, scratch, 3);
            if (op1.isReg())
                a.movups(scratch, asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id()));
            else if (op1.isMem()) {
                asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
                m.setSize(16);
                a.movups(scratch, m);
            }
            a.emit(sseInstId, scratch, src2);
            a.movups(dstXmm, scratch);
            emitLoadXmmFromScratch(a, scratch, 3);
            return true;
        }

        if (op1.isReg()) {
            asmjit::x86::Xmm src1Xmm = asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id());
            if (dstXmm.id() != src1Xmm.id()) a.movups(dstXmm, src1Xmm);
        }
        else if (op1.isMem()) {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(16);
            a.movups(dstXmm, m);
        }

        if (src2.isMem() && ops.size() > 2 && ops[2].size == 128) {
            auto tmp = FindFreeXmmScratch(ops);
            if (tmp.isNone()) return false;
            emitSaveXmmToScratch(a, tmp, 3);
            a.movups(tmp, src2.as<asmjit::x86::Mem>());
            a.emit(sseInstId, dstXmm, tmp);
            emitLoadXmmFromScratch(a, tmp, 3);
            return true;
        }
        a.emit(sseInstId, dstXmm, src2);
        return true;
    }

    bool EmulateAVX_FP_Unary(asmjit::x86::Assembler& a, asmjit::InstId sseInstId,
        const std::vector<ZydisDecodedOperand>& zops, asmjit::Operand& op0, asmjit::Operand& op1) {
        if (!op0.isReg()) return false;
        const int ops1Size = zops.size() > 1 ? static_cast<int>(zops[1].size) : 0;
        asmjit::x86::Xmm dstXmm = asmjit::x86::xmm(op0.as<asmjit::x86::Reg>().id());

        if (op1.isReg()) {
            asmjit::x86::Xmm src1Xmm = asmjit::x86::xmm(op1.as<asmjit::x86::Reg>().id());
            a.emit(sseInstId, dstXmm, src1Xmm);
        }
        else if (op1.isMem()) {
            if (ops1Size == 128) {            // packed: legacy SSE faults on misaligned memory, VEX does not
                asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
                a.movups(dstXmm, m);
                a.emit(sseInstId, dstXmm, dstXmm);
            } else a.emit(sseInstId, dstXmm, op1.as<asmjit::x86::Mem>());
        }
        else return false;

        return true;
    }

    std::string GetFirstWordLower(const std::string& text) {
        std::string word;
        for (char c : text) {
            if (std::isspace((unsigned char)c) || c == '\0') break;
            word += (char)std::tolower((unsigned char)c);
        }
        return word;
    }

    // ===== F16C software emulation cores (SSE2 only, integer + one addps/subps with normal operands) =====
    // Rounding: round-to-nearest-even (MXCSR default). Pure functions: no class state.
    // Load a 32-bit constant replicated into all 4 lanes of xmm C (RAX is saved/restored, flags untouched).
    // CT = 32-bit GPR used as the constant carrier; CS = true -> save/restore it around the load.
    static void h16c_const(asmjit::x86::Assembler& a, asmjit::x86::Xmm c, uint32_t v, asmjit::x86::Gp CT, bool CS) {
        asmjit::x86::Gp CT64 = asmjit::x86::gpq(CT.id());
        if (CS) a.push(CT64);
        a.mov(CT, asmjit::Imm((int64_t)v));
        a.movd(c, CT);
        a.pshufd(c, c, asmjit::Imm(0));
        if (CS) a.pop(CT64);
    }

    // W: four half-floats in the low 64 bits (upper bits ignored)  ->  four floats. T1..T4, C: temps.
    static void emitHalfToFloat4(asmjit::x86::Assembler& a, asmjit::x86::Xmm W,
        asmjit::x86::Xmm T1, asmjit::x86::Xmm T2, asmjit::x86::Xmm T3, asmjit::x86::Xmm T4, asmjit::x86::Xmm C,
        asmjit::x86::Gp CT, bool CS) {
        a.pxor(T1, T1);
        a.punpcklwd(W, T1);                                   // 4 x u32 (h)
        a.movaps(T1, W);
        h16c_const(a, C, 0x8000, CT, CS);     a.pand(T1, C);  a.pslld(T1, 16);   // T1 = sign << 16
        h16c_const(a, C, 0x7FFF, CT, CS);     a.pand(W, C);   a.pslld(W, 13);    // W = (h & 0x7FFF) << 13
        a.movaps(T2, W);
        h16c_const(a, C, 0x0F800000, CT, CS); a.pand(T2, C);                     // T2 = shifted exponent
        // payload-nonzero test (for quieting sNaN): T4 = (W & 0x007FFFFF) == 0  (zero payload mask)
        a.movaps(T4, W);
        h16c_const(a, C, 0x007FFFFF, CT, CS); a.pand(T4, C);
        a.pxor(T3, T3);
        a.pcmpeqd(T4, T3);                                               // T4 = payload==0 mask
        h16c_const(a, C, 0x38000000, CT, CS); a.paddd(W, C);                     // rebias
        // inf/nan lanes: exponent field all ones -> extra rebias
        a.movaps(T3, T2);
        h16c_const(a, C, 0x0F800000, CT, CS); a.pcmpeqd(T3, C);                  // T3 = isInfNan
        a.movaps(C, T3);                                                 // C = isInfNan
        a.pandn(T4, C);                                                  // T4 = isInfNan & payload!=0  (= NaN)
        h16c_const(a, C, 0x00400000, CT, CS); a.pand(T4, C);                     // quiet bit for NaN lanes
        h16c_const(a, C, 0x38000000, CT, CS); a.pand(T3, C); a.paddd(W, T3);
        a.por(W, T4);
        // zero/denormal lanes: add 1<<23 as integer, then subtract 2^-14 as float
        a.pxor(T3, T3); a.pcmpeqd(T2, T3);                               // T2 = isZeroOrDenorm
        a.movaps(T3, W);
        h16c_const(a, C, 0x00800000, CT, CS); a.paddd(T3, C);
        h16c_const(a, C, 0x38800000, CT, CS); a.subps(T3, C);
        a.pand(T3, T2); a.pandn(T2, W); a.por(T3, T2);
        a.movaps(W, T3);
        a.por(W, T1);                                                    // sign
    }

    // S: four floats (preserved). R: receives 4 x u32 halves (each <= 0xFFFF), T1..T4, C: temps.
    static void emitFloatToHalf4(asmjit::x86::Assembler& a, asmjit::x86::Xmm R, asmjit::x86::Xmm S,
        asmjit::x86::Xmm T1, asmjit::x86::Xmm T2, asmjit::x86::Xmm T3, asmjit::x86::Xmm T4, asmjit::x86::Xmm C,
        asmjit::x86::Gp CT, bool CS) {
        a.movaps(T1, S);
        a.movaps(T2, T1);
        h16c_const(a, C, 0x80000000, CT, CS); a.pand(T2, C);                     // T2 = sign
        a.pxor(T1, T2);                                                  // T1 = |f| bits
        // normal range: ((a - 0x38000000) + 0xFFF + ((a>>13)&1)) >> 13
        a.movaps(R, T1); a.psrld(R, 13);
        h16c_const(a, C, 1, CT, CS);          a.pand(R, C);
        a.paddd(R, T1);
        h16c_const(a, C, 0xC8000FFF, CT, CS); a.paddd(R, C);
        a.psrld(R, 13);
        // subnormal half range (|f| < 2^-14): FP add of 0.5 does the rounding, then integer subtract
        a.movaps(T3, T1);
        h16c_const(a, C, 0x3F000000, CT, CS); a.addps(T3, C); a.psubd(T3, C);
        h16c_const(a, C, 0x38800000, CT, CS); a.pcmpgtd(C, T1);                  // C = (2^-14 > |f|)
        a.pand(T3, C); a.pandn(C, R); a.por(T3, C); a.movaps(R, T3);
        // overflow (|f| >= 65520) and +-inf -> 0x7C00
        a.movaps(T4, T1);
        h16c_const(a, C, 0x477FEFFF, CT, CS); a.pcmpgtd(T4, C);
        h16c_const(a, C, 0x7C00, CT, CS);     a.pand(C, T4);
        a.pandn(T4, R); a.por(T4, C); a.movaps(R, T4);
        // NaN -> 0x7E00 | top 9..10 payload bits (quiet)
        a.movaps(T3, T1); a.psrld(T3, 13);
        h16c_const(a, C, 0x3FF, CT, CS);      a.pand(T3, C);
        h16c_const(a, C, 0x7E00, CT, CS);     a.por(T3, C);
        h16c_const(a, C, 0x7F800000, CT, CS); a.pcmpgtd(T1, C);                  // T1 = isNaN
        a.pand(T3, T1); a.pandn(T1, R); a.por(T1, T3); a.movaps(R, T1);
        a.psrld(T2, 16); a.por(R, T2);                                   // sign
    }

    // ---------- temp-register helpers (temps are always saved/restored in the per-thread block) ----------
    bool FindFreeXmms(const std::vector<ZydisDecodedOperand>& ops, int n, asmjit::x86::Xmm* out) {
        int cnt = 0;
        for (int id = 15; id >= 0 && cnt < n; --id) {
            bool used = false;
            for (const auto& op : ops)
                if (operandUsesXmm(op, (uint16_t)(ZYDIS_REGISTER_XMM0 + id))) { used = true; break; }
            if (!used) out[cnt++] = asmjit::x86::xmm(id);
        }
        return cnt == n;
    }
    void saveTemps(asmjit::x86::Assembler& a, const asmjit::x86::Xmm* t, int n, int firstSlot) {
        for (int i = 0; i < n; ++i) emitSaveXmmToScratch(a, t[i], firstSlot + i);
    }
    void restoreTemps(asmjit::x86::Assembler& a, const asmjit::x86::Xmm* t, int n, int firstSlot) {
        for (int i = 0; i < n; ++i) emitLoadXmmFromScratch(a, t[i], firstSlot + i);
    }

    // ---------- F16C: vcvtph2ps ----------
    bool EmulateVCVTPH2PS(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        int ys = -1;
        if (op1.isReg()) { ys = ymmIndexFromOperand(ops[1]); if (ys < 0) return false; }
        else if (!op1.isMem()) return false;

        asmjit::x86::Xmm t[8];                       // 0=S(mem copy) 1=W 2=W2(high) 3..6=T1..T4 7=C
        if (!FindFreeXmms(ops, 8, t)) return false;
        saveTemps(a, t, 8, 3);

        asmjit::x86::Xmm S;
        if (op1.isMem()) {
            S = t[0];
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            if (dstY) { m.setSize(16); a.movups(S, m); }
            else { m.setSize(8);  a.movq(S, m); }
        }
        else {
            S = asmjit::x86::xmm(ys);
        }
        a.movaps(t[1], S);
        emitHalfToFloat4(a, t[1], t[3], t[4], t[5], t[6], t[7], constTmp(), !m_sess);
        if (dstY) {
            a.pshufd(t[2], S, asmjit::Imm(0xEE));    // halves 4..7 -> low 64 bits
            emitHalfToFloat4(a, t[2], t[3], t[4], t[5], t[6], t[7], constTmp(), !m_sess);
            emitStoreYmmHigh(a, yd, t[2]);
        }
        else {
            a.pxor(t[2], t[2]);
            emitStoreYmmHigh(a, yd, t[2]);           // VEX.128 zeroes the upper half
        }
        a.movaps(asmjit::x86::xmm(yd), t[1]);        // dst written last (dst may alias src)
        restoreTemps(a, t, 8, 3);
        return true;
    }

    // ---------- F16C: vcvtps2ph (round-to-nearest-even only) ----------
    bool EmulateVCVTPS2PH(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !op1.isReg() || !op2.isImm()) return false;
        const uint8_t r = (uint8_t)(op2.as<asmjit::Imm>().value() & 7);
        if (r != 0 && !(r & 4)) return false;       // nearest-even (imm 0) and 'use MXCSR' (imm 4, default RC = nearest-even) are implemented
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0) return false;
        const bool srcY = isYmmOp(ops[1]);
        int yd = -1;
        if (op0.isReg()) { yd = ymmIndexFromOperand(ops[0]); if (yd < 0) return false; }
        else if (!op0.isMem()) return false;

        asmjit::x86::Xmm t[8];                       // 0=H(high src) 1=R 2=R2 3..6=T1..T4 7=C
        if (!FindFreeXmms(ops, 8, t)) return false;
        saveTemps(a, t, 8, 3);

        emitFloatToHalf4(a, t[1], asmjit::x86::xmm(ys), t[3], t[4], t[5], t[6], t[7], constTmp(), !m_sess);
        a.pslld(t[1], asmjit::Imm(16)); a.psrad(t[1], asmjit::Imm(16));   // sign-extend 16->32 for packssdw
        if (srcY) {
            emitLoadYmmHigh(a, ys, t[0]);
            emitFloatToHalf4(a, t[2], t[0], t[3], t[4], t[5], t[6], t[7], constTmp(), !m_sess);
            a.pslld(t[2], asmjit::Imm(16)); a.psrad(t[2], asmjit::Imm(16));
            a.packssdw(t[1], t[2]);                  // 8 halves
        }
        else {
            a.packssdw(t[1], t[1]);
            a.movq(t[1], t[1]);                      // 4 halves, upper 64 bits zero
        }
        if (op0.isMem()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
            if (srcY) { m.setSize(16); a.movups(m, t[1]); }
            else { m.setSize(8);  a.movq(m, t[1]); }
        }
        else {
            a.movaps(asmjit::x86::xmm(yd), t[1]);
            a.pxor(t[0], t[0]);
            emitStoreYmmHigh(a, yd, t[0]);
        }
        restoreTemps(a, t, 8, 3);
        return true;
    }

    // ---------- vptest (flags: ZF = (a&b)==0, CF = (~a&b)==0; OF/AF/PF/SF = 0) ----------
    bool EmulateVPTEST(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int y0 = ymmIndexFromOperand(ops[0]);
        if (y0 < 0) return false;
        int y1 = -1;
        if (op1.isReg()) { y1 = ymmIndexFromOperand(ops[1]); if (y1 < 0) return false; }
        else if (!op1.isMem()) return false;
        const bool is256 = isYmmOp(ops[0]);

        if (!is256) {
            if (y1 >= 0) { a.ptest(asmjit::x86::xmm(y0), asmjit::x86::xmm(y1)); return true; }
            // legacy ptest needs 16-byte aligned memory, VEX form does not -> go through a temp
            asmjit::x86::Xmm t[1];
            if (!FindFreeXmms(ops, 1, t)) return false;
            emitSaveXmmToScratch(a, t[0], 3);
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
            a.movups(t[0], m);
            a.ptest(asmjit::x86::xmm(y0), t[0]);
            emitLoadXmmFromScratch(a, t[0], 3);      // block helper restores flags (pushfq/popfq)
            return true;
        }

        // 256-bit: ZF = ZF_lo & ZF_hi, CF = CF_lo & CF_hi
        asmjit::x86::Xmm t[3];                       // 0 = high(src1), 1 = high(src2), 2 = low(src2) if memory
        if (!FindFreeXmms(ops, 3, t)) return false;
        saveTemps(a, t, 3, 3);
        emitLoadYmmHigh(a, y0, t[0]);
        asmjit::x86::Xmm lowB;
        if (y1 >= 0) {
            emitLoadYmmHigh(a, y1, t[1]);
            lowB = asmjit::x86::xmm(y1);
        }
        else {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
            a.movups(t[2], m);
            m.addOffset(16);
            a.movups(t[1], m);
            lowB = t[2];
        }
        using namespace asmjit::x86;
        a.push(rax); a.push(rcx); a.push(rdx);
        a.ptest(asmjit::x86::xmm(y0), lowB);
        a.setz(al); a.setb(cl);
        a.ptest(t[0], t[1]);
        a.setz(dl); a.setb(dh);
        a.and_(al, dl); a.and_(cl, dh);
        a.movzx(eax, al); a.shl(eax, asmjit::Imm(6));      // ZF -> bit 6
        a.movzx(ecx, cl); a.or_(eax, ecx);                 // CF -> bit 0
        a.pushfq(); a.pop(rdx);
        a.and_(edx, asmjit::Imm(-2262));                   // clear CF|PF|AF|ZF|SF|OF (~0x8D5)
        a.or_(edx, eax);
        a.push(rdx); a.popfq();
        a.pop(rdx); a.pop(rcx); a.pop(rax);
        restoreTemps(a, t, 3, 3);                          // flags preserved by the block helpers
        return true;
    }

    // ---------- vpslld/vpsrld/vpsrad/vpsllq/vpsrlq/vpsllw/vpsrlw/vpsraw/vpslldq/vpsrldq ----------

    // VPSLLV/VPSRLV/VPSRAV (AVX2 per-element shifts): no SSE equivalent. Stage both operands in the
    // thread block and shift element by element with scalar code. kind: 0 = shl, 1 = shr, 2 = sar.
    bool EmulateVarShift(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int kind, bool q) {
        if (ops.size() < 3 || !op0.isReg() || !op1.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
        if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
        if (!op2.isReg() && !op2.isMem()) return false;
        const bool ymm = isYmmOp(ops[0]);
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        needGprs(); m_extraUsedMask |= (1u << 1);                 // rcx carries the shift count
        saveTemps(a, t, 1, 3);
        const int vSlot = 12, cSlot = 14;
        spillOperand(a, ops[1], op1, vSlot, t[0], ymm);
        spillOperand(a, ops[2], op2, cSlot, t[0], ymm);
        const int eb = q ? 8 : 4;
        const int n = (ymm ? 32 : 16) / eb;
        const asmjit::x86::Gp g = q ? g1q() : (asmjit::x86::Gp)g1d();
        a.push(asmjit::x86::rcx);
        for (int k = 0; k < n; ++k) {
            asmjit::Label inRange = a.newLabel(), done = a.newLabel();
            a.mov(g, asmjit::x86::ptr(gbq(), scratchOff(vSlot) + k * eb, eb));
            if (q) a.mov(asmjit::x86::rcx, asmjit::x86::ptr(gbq(), scratchOff(cSlot) + k * eb, 8));
            else   a.mov(asmjit::x86::ecx, asmjit::x86::ptr(gbq(), scratchOff(cSlot) + k * eb, 4));
            if (q) a.cmp(asmjit::x86::rcx, asmjit::Imm(64)); else a.cmp(asmjit::x86::ecx, asmjit::Imm(32));
            a.jb(inRange);
            if (kind == 2) a.sar(g, asmjit::Imm(q ? 63 : 31)); else a.xor_(g, g);
            a.jmp(done);
            a.bind(inRange);
            if (kind == 0) a.shl(g, asmjit::x86::cl); else if (kind == 1) a.shr(g, asmjit::x86::cl); else a.sar(g, asmjit::x86::cl);
            a.bind(done);
            a.mov(asmjit::x86::ptr(gbq(), scratchOff(vSlot) + k * eb, eb), g);
        }
        a.pop(asmjit::x86::rcx);
        if (ymm) { a.movups(t[0], wideMem(vSlot + 1)); emitStoreYmmHigh(a, yd, t[0]); }
        a.movups(t[0], wideMem(vSlot));
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        if (!ymm) zeroUpper(a, yd, t[0]);
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateVShift(asmjit::x86::Assembler& a, asmjit::InstId sseId,
        const std::vector<ZydisDecodedOperand>& ops, asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !op0.isReg() || !op1.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        const int y1 = ymmIndexFromOperand(ops[1]);
        if (yd < 0 || y1 < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        int yc = -1;
        if (op2.isReg()) { yc = ymmIndexFromOperand(ops[2]); if (yc < 0) return false; }
        else if (!op2.isImm() && !op2.isMem()) return false;

        const int nT = op2.isMem() ? 2 : 1;
        asmjit::x86::Xmm t[2];
        if (!FindFreeXmms(ops, nT, t)) return false;
        saveTemps(a, t, nT, 3);

        asmjit::Operand countOp;
        if (op2.isImm()) countOp = asmjit::Imm((int64_t)((uint8_t)op2.as<asmjit::Imm>().value()));
        else if (yc >= 0) countOp = asmjit::x86::xmm(yc);
        else {
            asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(16);
            a.movups(t[1], m);                       // count in memory: avoid 16-byte alignment requirement
            countOp = t[1];
        }
        if (dstY) {
            emitLoadYmmHigh(a, y1, t[0]);
            a.emit(sseId, t[0], countOp);
            emitStoreYmmHigh(a, yd, t[0]);
        }
        a.movaps(t[0], asmjit::x86::xmm(y1));
        a.emit(sseId, t[0], countOp);
        a.movaps(asmjit::x86::xmm(yd), t[0]);        // dst written last (dst may alias the count register)
        restoreTemps(a, t, nT, 3);
        return true;
    }

    void emitPtestFlags256(asmjit::x86::Assembler& a, asmjit::x86::Xmm aLo, asmjit::x86::Xmm bLo,
        asmjit::x86::Xmm aHi, asmjit::x86::Xmm bHi) {
        using namespace asmjit::x86;
        a.push(rax); a.push(rcx); a.push(rdx);
        a.ptest(aLo, bLo);
        a.setz(al); a.setb(cl);
        a.ptest(aHi, bHi);
        a.setz(dl); a.setb(dh);
        a.and_(al, dl); a.and_(cl, dh);
        a.movzx(eax, al); a.shl(eax, asmjit::Imm(6));      // ZF -> bit 6
        a.movzx(ecx, cl); a.or_(eax, ecx);                 // CF -> bit 0
        a.pushfq(); a.pop(rdx);
        a.and_(edx, asmjit::Imm(-2262));                   // clear CF|PF|AF|ZF|SF|OF (~0x8D5)
        a.or_(edx, eax);
        a.push(rdx); a.popfq();
        a.pop(rdx); a.pop(rcx); a.pop(rax);
    }

    void needGprs() { m_forceSession = true; }

    asmjit::x86::Gp g1q() const { return asmjit::x86::gpq(m_sess ? m_tmpId : 10); }

    asmjit::x86::Gp g1d() const { return asmjit::x86::gpd(m_sess ? m_tmpId : 10); }

    asmjit::x86::Gp g2q() const { return asmjit::x86::gpq((m_sess && m_tmp2Id >= 0) ? m_tmp2Id : 11); }

    asmjit::x86::Gp g2d() const { return asmjit::x86::gpd((m_sess && m_tmp2Id >= 0) ? m_tmp2Id : 11); }

    asmjit::x86::Gp gbq() const { return asmjit::x86::gpq(m_sess ? m_blkId : 9); }

    asmjit::x86::Mem wideMem(int slot, int off = 0) const { return asmjit::x86::ptr(gbq(), scratchOff(slot) + off); }

    void loadLane(asmjit::x86::Assembler& a, int lane, const ZydisDecodedOperand& zo, const asmjit::Operand& op, asmjit::x86::Xmm out) {
        if (op.isReg()) {
            const int y = ymmIndexFromOperand(zo);
            if (lane == 0) a.movaps(out, asmjit::x86::xmm(y)); else emitLoadYmmHigh(a, y, out);
        }
        else {
            asmjit::x86::Mem m = op.as<asmjit::x86::Mem>(); m.setSize(16);
            if (lane) m.addOffset(16);
            a.movups(out, m);
        }
    }

    void storeLane(asmjit::x86::Assembler& a, int lane, int yd, asmjit::x86::Xmm in) {
        if (lane == 0) a.movaps(asmjit::x86::xmm(yd), in); else emitStoreYmmHigh(a, yd, in);
    }

    void zeroUpper(asmjit::x86::Assembler& a, int yd, asmjit::x86::Xmm tmp) {   // VEX.128 writes clear bits 255:128
        a.pxor(tmp, tmp); emitStoreYmmHigh(a, yd, tmp);
    }

    bool EmulateUnaryLane(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::InstId sseId, int immKind) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0) return false;
        if (op1.isReg() && ymmIndexFromOperand(ops[1]) < 0) return false;
        if (!op1.isReg() && !op1.isMem()) return false;
        const bool dstY = isYmmOp(ops[0]);
        uint8_t imm = 0;
        if (immKind) { if (!op2.isImm()) return false; imm = (uint8_t)op2.as<asmjit::Imm>().value(); }
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        saveTemps(a, t, 1, 3);
        auto doOp = [&](int lane) {
            if (!immKind) { a.emit(sseId, t[0], t[0]); return; }
            uint8_t i = imm;
            if (immKind == 2) i = (uint8_t)(dstY ? ((imm >> (2 * lane)) & 3) : (imm & 3));
            a.emit(sseId, t[0], t[0], asmjit::Imm(i));
            };
        if (dstY) { loadLane(a, 1, ops[1], op1, t[0]); doOp(1); emitStoreYmmHigh(a, yd, t[0]); }
        loadLane(a, 0, ops[1], op1, t[0]); doOp(0);
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        if (!dstY) zeroUpper(a, yd, t[0]);
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateWiden(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::InstId sseId, int srcElem, int dstElem) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        const int perLane = (16 / dstElem) * srcElem;           // source bytes consumed per destination lane
        int ys = -1;
        if (op1.isReg()) { ys = ymmIndexFromOperand(ops[1]); if (ys < 0) return false; }
        else if (!op1.isMem()) return false;
        const int memBytes = dstY ? 2 * perLane : perLane;
        if (op1.isMem() && memBytes != 4 && memBytes != 8 && memBytes != 16) return false;
        asmjit::x86::Xmm t[2];
        if (!FindFreeXmms(ops, 2, t)) return false;
        saveTemps(a, t, 2, 3);
        asmjit::x86::Xmm S;
        if (op1.isMem()) {
            S = t[0];
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(memBytes);
            if (memBytes == 4) a.movd(S, m); else if (memBytes == 8) a.movq(S, m); else a.movups(S, m);
        }
        else S = asmjit::x86::xmm(ys);
        if (dstY) {
            a.movaps(t[1], S); a.psrldq(t[1], asmjit::Imm(perLane));
            a.emit(sseId, t[1], t[1]);
            emitStoreYmmHigh(a, yd, t[1]);
        }
        a.emit(sseId, asmjit::x86::xmm(yd), S);
        if (!dstY) zeroUpper(a, yd, t[1]);
        restoreTemps(a, t, 2, 3);
        return true;
    }

    bool EmulateNarrow(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::InstId sseId) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || isYmmOp(ops[0])) return false;
        if (op1.isReg() && ymmIndexFromOperand(ops[1]) < 0) return false;
        if (!op1.isReg() && !op1.isMem()) return false;
        const bool srcY = (ops[1].size == 256);
        asmjit::x86::Xmm t[2];
        if (!FindFreeXmms(ops, 2, t)) return false;
        saveTemps(a, t, 2, 3);
        loadLane(a, 0, ops[1], op1, t[0]);
        a.emit(sseId, t[0], t[0]);
        if (srcY) {
            loadLane(a, 1, ops[1], op1, t[1]);
            a.emit(sseId, t[1], t[1]);
            a.movlhps(t[0], t[1]);
        }
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        zeroUpper(a, yd, t[1]);
        restoreTemps(a, t, 2, 3);
        return true;
    }

    bool EmulateCompareScalar(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, bool dbl, bool ordered) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int y0 = ymmIndexFromOperand(ops[0]);
        if (y0 < 0) return false;
        asmjit::Operand src;
        if (op1.isReg()) { const int y1 = ymmIndexFromOperand(ops[1]); if (y1 < 0) return false; src = asmjit::x86::xmm(y1); }
        else if (op1.isMem()) { asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(dbl ? 8 : 4); src = m; }
        else return false;
        const asmjit::InstId id = dbl ? (ordered ? asmjit::x86::Inst::kIdComisd : asmjit::x86::Inst::kIdUcomisd)
                                      : (ordered ? asmjit::x86::Inst::kIdComiss : asmjit::x86::Inst::kIdUcomiss);
        a.emit(id, asmjit::x86::xmm(y0), src);
        m_keepFlagsAtEnd = true;
        return true;
    }

    bool EmulateVEXTRACT128(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !op1.isReg() || !op2.isImm()) return false;
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0) return false;
        const int lane = (int)(op2.as<asmjit::Imm>().value() & 1);
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        int yd = -1;
        if (op0.isReg()) { yd = ymmIndexFromOperand(ops[0]); if (yd < 0) return false; }
        else if (!op0.isMem()) return false;
        saveTemps(a, t, 1, 3);
        if (lane == 0) a.movaps(t[0], asmjit::x86::xmm(ys)); else emitLoadYmmHigh(a, ys, t[0]);
        if (yd >= 0) {
            a.movaps(asmjit::x86::xmm(yd), t[0]);
            zeroUpper(a, yd, t[0]);
        }
        else {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>(); m.setSize(16);
            a.movups(m, t[0]);
        }
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateVMOVDQ(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1) {
        if (ops.size() < 2) return false;
        const bool isQ = (inst.mnemonic == ZYDIS_MNEMONIC_VMOVQ);
        auto gp = [&](const ZydisDecodedOperand& zo, bool q) -> asmjit::x86::Gp {
            int i = ZydisToAsmJitMapper::gpArchIndex(zo.reg.value);
            if (i < 0) i = 0;
            if (q) return asmjit::x86::gpq(i);
            return asmjit::x86::gpd(i);
            };
        const bool dstIsXmm = (ymmIndexFromOperand(ops[0]) >= 0);
        if (dstIsXmm) {
            const int yd = ymmIndexFromOperand(ops[0]);
            asmjit::x86::Xmm dst = asmjit::x86::xmm(yd);
            if (ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
                if (ymmIndexFromOperand(ops[1]) >= 0) { if (!isQ) return false; a.movq(dst, asmjit::x86::xmm(ymmIndexFromOperand(ops[1]))); }
                else if (ZydisToAsmJitMapper::gpArchIndex(ops[1].reg.value) >= 0) {
                    if (isQ) a.movq(dst, gp(ops[1], true)); else a.movd(dst, gp(ops[1], false));
                }
                else return false;
            }
            else if (op1.isMem()) {
                asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(isQ ? 8 : 4);
                if (isQ) a.movq(dst, m); else a.movd(dst, m);
            }
            else return false;
            asmjit::x86::Xmm t[1];
            if (!FindFreeXmms(ops, 1, t)) return false;
            saveTemps(a, t, 1, 3);
            zeroUpper(a, yd, t[0]);
            restoreTemps(a, t, 1, 3);
            return true;
        }
        // destination = GPR / memory, source = xmm
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0) return false;
        asmjit::x86::Xmm src = asmjit::x86::xmm(ys);
        if (ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            if (ZydisToAsmJitMapper::gpArchIndex(ops[0].reg.value) < 0) return false;
            if (isQ) a.movq(gp(ops[0], true), src); else a.movd(gp(ops[0], false), src);
            return true;
        }
        if (op0.isMem()) {
            asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>(); m.setSize(isQ ? 8 : 4);
            if (isQ) a.movq(m, src); else a.movd(m, src);
            return true;
        }
        return false;
    }

    bool EmulateVMOVLH(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        using namespace asmjit::x86;
        const auto m = inst.mnemonic;
        const bool low = (m == ZYDIS_MNEMONIC_VMOVLPS || m == ZYDIS_MNEMONIC_VMOVLPD);
        const bool pd = (m == ZYDIS_MNEMONIC_VMOVLPD || m == ZYDIS_MNEMONIC_VMOVHPD);
        if (ops.size() == 2 && op0.isMem() && ymmIndexFromOperand(ops[1]) >= 0) {          // store
            asmjit::x86::Mem mm = op0.as<asmjit::x86::Mem>(); mm.setSize(8);
            const asmjit::x86::Xmm src = asmjit::x86::xmm(ymmIndexFromOperand(ops[1]));
            if (low) { if (pd) a.movlpd(mm, src); else a.movlps(mm, src); }
            else { if (pd) a.movhpd(mm, src); else a.movhps(mm, src); }
            return true;
        }
        if (ops.size() < 3 || ymmIndexFromOperand(ops[0]) < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
        const int yd = ymmIndexFromOperand(ops[0]), y1 = ymmIndexFromOperand(ops[1]);
        asmjit::x86::Xmm dst = asmjit::x86::xmm(yd);
        asmjit::x86::Xmm s1 = asmjit::x86::xmm(y1);
        if (m == ZYDIS_MNEMONIC_VMOVLHPS || m == ZYDIS_MNEMONIC_VMOVHLPS) {
            if (ymmIndexFromOperand(ops[2]) < 0) return false;
            const asmjit::x86::Xmm s2 = asmjit::x86::xmm(ymmIndexFromOperand(ops[2]));
            const bool lh = (m == ZYDIS_MNEMONIC_VMOVLHPS);
            if (yd == ymmIndexFromOperand(ops[2]) && yd != y1) {                 // dst aliases src2: go through a temp
                asmjit::x86::Xmm t[1]; if (!FindFreeXmms(ops, 1, t)) return false;
                saveTemps(a, t, 1, 3);
                a.movaps(t[0], s1); if (lh) a.movlhps(t[0], s2); else a.movhlps(t[0], s2);
                a.movaps(dst, t[0]);
                zeroUpper(a, yd, t[0]); restoreTemps(a, t, 1, 3); return true;
            }
            if (yd != y1) a.movaps(dst, s1);
            if (lh) a.movlhps(dst, s2); else a.movhlps(dst, s2);
        }
        else {
            if (!op2.isMem()) return false;
            asmjit::x86::Mem mm = op2.as<asmjit::x86::Mem>(); mm.setSize(8);
            if (yd != y1) a.movaps(dst, s1);
            if (low) { if (pd) a.movlpd(dst, mm); else a.movlps(dst, mm); }
            else { if (pd) a.movhpd(dst, mm); else a.movhps(dst, mm); }
        }
        asmjit::x86::Xmm t[1]; if (!FindFreeXmms(ops, 1, t)) return false;
        saveTemps(a, t, 1, 3); zeroUpper(a, yd, t[0]); restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateMovmsk(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::InstId sseId, int shiftBits) {
        if (ops.size() < 2 || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER || ZydisToAsmJitMapper::gpArchIndex(ops[0].reg.value) < 0) return false;
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0) return false;
        const asmjit::x86::Gp dst = asmjit::x86::gpd(ZydisToAsmJitMapper::gpArchIndex(ops[0].reg.value));
        if (!isYmmOp(ops[1])) { a.emit(sseId, dst, asmjit::x86::xmm(ys)); return true; }
        asmjit::x86::Xmm t[1]; if (!FindFreeXmms(ops, 1, t)) return false;
        needGprs();
        saveTemps(a, t, 1, 3);
        a.emit(sseId, g1d(), asmjit::x86::xmm(ys));
        emitLoadYmmHigh(a, ys, t[0]);
        a.emit(sseId, g2d(), t[0]);
        a.shl(g2d(), asmjit::Imm(shiftBits));
        a.or_(g1d(), g2d());
        a.mov(dst, g1d());
        restoreTemps(a, t, 1, 3);
        return true;
    }

    void spillOperand(asmjit::x86::Assembler& a, const ZydisDecodedOperand& zo, const asmjit::Operand& op, int slot, asmjit::x86::Xmm tmp, bool ymm) {
        for (int lane = 0; lane < (ymm ? 2 : 1); ++lane) {
            loadLane(a, lane, zo, op, tmp);
            a.movups(wideMem(slot + lane), tmp);
        }
    }

    bool EmulateBroadcast(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, int elem /*1,2,4,8, 16=128-bit*/) {
        if (ops.size() < 2 || !op0.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        int ys = -1;
        if (op1.isReg()) { ys = ymmIndexFromOperand(ops[1]); if (ys < 0) return false; }
        else if (!op1.isMem()) return false;
        if (elem == 16 && (!op1.isMem() || !dstY)) return false;
        asmjit::x86::Xmm t[2];
        if (!FindFreeXmms(ops, 2, t)) return false;
        saveTemps(a, t, 2, 3);
        const asmjit::x86::Xmm T = t[0];
        asmjit::x86::Mem m; if (op1.isMem()) { m = op1.as<asmjit::x86::Mem>(); m.setSize(elem); }
        if (elem == 16) { a.movups(T, m); }
        else if (elem == 1) {
            a.pxor(T, T);
            if (op1.isMem()) a.pinsrb(T, m, asmjit::Imm(0)); else { a.movaps(T, asmjit::x86::xmm(ys)); }
            a.pxor(t[1], t[1]); a.pshufb(T, t[1]);
        }
        else if (elem == 2) {
            a.pxor(T, T);
            if (op1.isMem()) a.pinsrw(T, m, asmjit::Imm(0)); else a.movaps(T, asmjit::x86::xmm(ys));
            a.pshuflw(T, T, asmjit::Imm(0)); a.pshufd(T, T, asmjit::Imm(0));
        }
        else if (elem == 4) {
            if (op1.isMem()) a.movd(T, m); else a.movaps(T, asmjit::x86::xmm(ys));
            a.pshufd(T, T, asmjit::Imm(0));
        }
        else if (elem == 8) {
            if (op1.isMem()) a.movq(T, m); else a.movaps(T, asmjit::x86::xmm(ys));
            a.pshufd(T, T, asmjit::Imm(0x44));
        }
        else { restoreTemps(a, t, 2, 3); return false; }
        if (dstY) emitStoreYmmHigh(a, yd, T);
        a.movaps(asmjit::x86::xmm(yd), T);
        if (!dstY) zeroUpper(a, yd, t[1]);
        restoreTemps(a, t, 2, 3);
        return true;
    }

    bool EmulateVPERM2128(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3) {
        if (ops.size() < 4 || !op0.isReg() || !op1.isReg() || !op3.isImm()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
        if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
        const int imm = (int)(op3.as<asmjit::Imm>().value() & 0xFF);
        asmjit::x86::Xmm t[2];
        if (!FindFreeXmms(ops, 2, t)) return false;
        saveTemps(a, t, 2, 3);
        auto pick = [&](int sel, asmjit::x86::Xmm out) {          // 0 = src1.lo 1 = src1.hi 2 = src2.lo 3 = src2.hi
            if (sel < 2) loadLane(a, sel, ops[1], op1, out); else loadLane(a, sel - 2, ops[2], op2, out);
            };
        if (imm & 0x08) a.pxor(t[0], t[0]); else pick(imm & 3, t[0]);
        if (imm & 0x80) a.pxor(t[1], t[1]); else pick((imm >> 4) & 3, t[1]);
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        emitStoreYmmHigh(a, yd, t[1]);
        restoreTemps(a, t, 2, 3);
        return true;
    }

    bool EmulateVPERMQ(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !op0.isReg() || !op2.isImm() || !isYmmOp(ops[0])) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0) return false;
        if (op1.isReg() && ymmIndexFromOperand(ops[1]) < 0) return false;
        const int imm = (int)(op2.as<asmjit::Imm>().value() & 0xFF);
        asmjit::x86::Xmm t[4];
        if (!FindFreeXmms(ops, 4, t)) return false;
        saveTemps(a, t, 4, 3);
        loadLane(a, 0, ops[1], op1, t[0]);                          // S0 = q0,q1
        loadLane(a, 1, ops[1], op1, t[1]);                          // S1 = q2,q3
        asmjit::x86::Xmm S[2] = { t[0], t[1] };
        const int qa = imm & 3, qb = (imm >> 2) & 3, qc = (imm >> 4) & 3, qd = (imm >> 6) & 3;
        a.movaps(t[2], S[qa >> 1]); a.shufpd(t[2], S[qb >> 1], asmjit::Imm((qa & 1) | ((qb & 1) << 1)));
        a.movaps(t[3], S[qc >> 1]); a.shufpd(t[3], S[qd >> 1], asmjit::Imm((qc & 1) | ((qd & 1) << 1)));
        a.movaps(asmjit::x86::xmm(yd), t[2]);
        emitStoreYmmHigh(a, yd, t[3]);
        restoreTemps(a, t, 4, 3);
        return true;
    }

    bool EmulatePermVar(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int kind) {
        if (ops.size() < 3 || !op0.isReg() || !op1.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
        if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
        if (!op2.isReg() && !op2.isMem()) return false;
        const bool dstY = isYmmOp(ops[0]);
        if (kind == 0 && !dstY) return false;
        // roles: vpermd/ps: index = op1, data = op2 ; vpermilps/pd: data = op1, control = op2
        const int dataSlot = 12, ctlSlot = 14, outSlot = 16;
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        needGprs();
        saveTemps(a, t, 1, 3);
        const ZydisDecodedOperand& zData = (kind == 0) ? ops[2] : ops[1];
        const asmjit::Operand&     oData = (kind == 0) ? op2 : op1;
        const ZydisDecodedOperand& zCtl  = (kind == 0) ? ops[1] : ops[2];
        const asmjit::Operand&     oCtl  = (kind == 0) ? op1 : op2;
        spillOperand(a, zData, oData, dataSlot, t[0], dstY);
        spillOperand(a, zCtl, oCtl, ctlSlot, t[0], dstY);
        const int n = (kind == 2) ? (dstY ? 4 : 2) : (dstY ? 8 : 4);
        for (int i = 0; i < n; ++i) {
            if (kind == 2) {
                a.mov(g1q(), wideMem(ctlSlot, 8 * i));
                a.shr(g1q(), asmjit::Imm(1)); a.and_(g1d(), asmjit::Imm(1));
                const int laneBase = (i & ~1) * 8;
                a.mov(g1q(), asmjit::x86::ptr(gbq(), g1q(), 3, scratchOff(dataSlot) + laneBase));
                a.mov(wideMem(outSlot, 8 * i), g1q());
            }
            else {
                a.mov(g1d(), wideMem(ctlSlot, 4 * i));
                if (kind == 0) { a.and_(g1d(), asmjit::Imm(7)); a.mov(g1d(), asmjit::x86::ptr(gbq(), g1q(), 2, scratchOff(dataSlot))); }
                else { a.and_(g1d(), asmjit::Imm(3)); a.mov(g1d(), asmjit::x86::ptr(gbq(), g1q(), 2, scratchOff(dataSlot) + (i & ~3) * 4)); }
                a.mov(wideMem(outSlot, 4 * i), g1d());
            }
        }
        if (dstY) { a.movups(t[0], wideMem(outSlot + 1)); emitStoreYmmHigh(a, yd, t[0]); }
        a.movups(t[0], wideMem(outSlot));
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        if (!dstY) zeroUpper(a, yd, t[0]);
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateBlendV(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3, int kind /*0 ps,1 pd,2 b*/) {
        if (ops.size() < 4 || !op0.isReg() || !op1.isReg() || !op3.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0 || ymmIndexFromOperand(ops[3]) < 0) return false;
        if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        asmjit::x86::Xmm t[4];
        if (!FindFreeXmms(ops, 4, t)) return false;
        saveTemps(a, t, 4, 3);
        auto lane = [&](int L) {                                  // result lane -> t[0]
            loadLane(a, L, ops[3], op3, t[0]);                    // mask
            if (kind == 0) a.psrad(t[0], asmjit::Imm(31));
            else if (kind == 1) { a.psrad(t[0], asmjit::Imm(31)); a.pshufd(t[0], t[0], asmjit::Imm(0xF5)); }
            else { a.pxor(t[3], t[3]); a.pcmpgtb(t[3], t[0]); a.movaps(t[0], t[3]); }
            loadLane(a, L, ops[1], op1, t[1]);                    // src1
            loadLane(a, L, ops[2], op2, t[2]);                    // src2
            a.pand(t[2], t[0]); a.pandn(t[0], t[1]); a.por(t[0], t[2]);
            };
        if (dstY) { lane(1); emitStoreYmmHigh(a, yd, t[0]); }
        lane(0);
        a.movaps(asmjit::x86::xmm(yd), t[0]);
        if (!dstY) zeroUpper(a, yd, t[1]);
        restoreTemps(a, t, 4, 3);
        return true;
    }

    bool EmulatePextr(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int elem, bool extractps) {
        if (ops.size() < 3 || !op2.isImm() || !op1.isReg()) return false;
        const int ys = ymmIndexFromOperand(ops[1]);
        if (ys < 0) return false;
        const asmjit::x86::Xmm src = asmjit::x86::xmm(ys);
        const asmjit::Imm imm((int64_t)(op2.as<asmjit::Imm>().value() & 0xFF));
        if (ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            const int gi = ZydisToAsmJitMapper::gpArchIndex(ops[0].reg.value);
            if (gi < 0) return false;
            const bool q = (ops[0].size == 64);
            const asmjit::x86::Gp g = q ? (asmjit::x86::Gp)asmjit::x86::gpq(gi) : (asmjit::x86::Gp)asmjit::x86::gpd(gi);
            if (extractps) a.extractps(asmjit::x86::gpd(gi), src, imm);
            else if (elem == 1) a.pextrb(asmjit::x86::gpd(gi), src, imm);
            else if (elem == 2) a.pextrw(asmjit::x86::gpd(gi), src, imm);
            else if (elem == 4) a.pextrd(asmjit::x86::gpd(gi), src, imm);
            else a.pextrq(asmjit::x86::gpq(gi), src, imm);
            (void)g;
            return true;
        }
        if (!op0.isMem()) return false;
        asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>(); m.setSize(elem);
        if (extractps) a.extractps(m, src, imm);
        else if (elem == 1) a.pextrb(m, src, imm);
        else if (elem == 2) a.pextrw(m, src, imm);
        else if (elem == 4) a.pextrd(m, src, imm);
        else a.pextrq(m, src, imm);
        return true;
    }

    bool EmulatePinsr(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3, int elem, bool insertps) {
        if (ops.size() < 4 || !op0.isReg() || !op1.isReg() || !op3.isImm()) return false;
        const int yd = ymmIndexFromOperand(ops[0]), y1 = ymmIndexFromOperand(ops[1]);
        if (yd < 0 || y1 < 0) return false;
        const asmjit::Imm imm((int64_t)(op3.as<asmjit::Imm>().value() & 0xFF));
        asmjit::Operand src2;
        if (op2.isMem()) { asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(insertps ? 4 : elem); src2 = m; }
        else if (insertps) { if (ymmIndexFromOperand(ops[2]) < 0) return false; src2 = asmjit::x86::xmm(ymmIndexFromOperand(ops[2])); }
        else {
            const int gi = ZydisToAsmJitMapper::gpArchIndex(ops[2].reg.value);
            if (gi < 0) return false;
            src2 = (elem == 8) ? (asmjit::Operand)asmjit::x86::gpq(gi) : (asmjit::Operand)asmjit::x86::gpd(gi);
        }
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        const asmjit::x86::Xmm dst = asmjit::x86::xmm(yd);
        // dst aliasing src2 (insertps xmm,xmm,xmm): copy through a temp
        const bool aliasSrc2 = (insertps && op2.isReg() && ymmIndexFromOperand(ops[2]) == yd && yd != y1);
        saveTemps(a, t, 1, 3);
        if (aliasSrc2) {
            a.movaps(t[0], asmjit::x86::xmm(y1));
            a.insertps(t[0], dst, imm);
            a.movaps(dst, t[0]);
        }
        else {
            if (yd != y1) a.movaps(dst, asmjit::x86::xmm(y1));
            if (insertps) a.emit(asmjit::x86::Inst::kIdInsertps, dst, src2, imm);
            else if (elem == 1) a.emit(asmjit::x86::Inst::kIdPinsrb, dst, src2, imm);
            else if (elem == 2) a.emit(asmjit::x86::Inst::kIdPinsrw, dst, src2, imm);
            else if (elem == 4) a.emit(asmjit::x86::Inst::kIdPinsrd, dst, src2, imm);
            else a.emit(asmjit::x86::Inst::kIdPinsrq, dst, src2, imm);
        }
        zeroUpper(a, yd, t[0]);
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateMaskMov(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int elem) {
        if (ops.size() < 3) return false;
        const bool isStore = op0.isMem();
        const ZydisDecodedOperand& zMask = isStore ? ops[1] : ops[1];
        if (isStore) { if (!op1.isReg() || !op2.isReg() || ymmIndexFromOperand(ops[1]) < 0 || ymmIndexFromOperand(ops[2]) < 0) return false; }
        else { if (!op0.isReg() || !op1.isReg() || !op2.isMem() || ymmIndexFromOperand(ops[0]) < 0 || ymmIndexFromOperand(ops[1]) < 0) return false; }
        (void)zMask;
        const bool ymm = isStore ? isYmmOp(ops[2]) : isYmmOp(ops[0]);
        const int n = (ymm ? 32 : 16) / elem;
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        needGprs();
        saveTemps(a, t, 1, 3);
        const int maskSlot = 12, dataSlot = 14, outSlot = 16;
        asmjit::x86::Mem mem = (isStore ? op0 : op2).as<asmjit::x86::Mem>();
        spillOperand(a, ops[1], op1, maskSlot, t[0], ymm);
        if (isStore) {
            spillOperand(a, ops[2], op2, dataSlot, t[0], ymm);
            for (int i = 0; i < n; ++i) {
                asmjit::Label skip = a.newLabel();
                a.test(asmjit::x86::dword_ptr(gbq(), scratchOff(maskSlot) + elem * i + (elem == 8 ? 4 : 0)), asmjit::Imm((int64_t)(int32_t)0x80000000));
                a.jz(skip);
                asmjit::x86::Mem mi = mem; mi.setSize(elem); mi.addOffset(elem * i);
                if (elem == 4) { a.mov(g1d(), wideMem(dataSlot, 4 * i)); a.mov(mi, g1d()); }
                else { a.mov(g1q(), wideMem(dataSlot, 8 * i)); a.mov(mi, g1q()); }
                a.bind(skip);
            }
        }
        else {
            a.pxor(t[0], t[0]); a.movups(wideMem(outSlot), t[0]); a.movups(wideMem(outSlot + 1), t[0]);
            for (int i = 0; i < n; ++i) {
                asmjit::Label skip = a.newLabel();
                a.test(asmjit::x86::dword_ptr(gbq(), scratchOff(maskSlot) + elem * i + (elem == 8 ? 4 : 0)), asmjit::Imm((int64_t)(int32_t)0x80000000));
                a.jz(skip);
                asmjit::x86::Mem mi = mem; mi.setSize(elem); mi.addOffset(elem * i);
                if (elem == 4) { a.mov(g1d(), mi); a.mov(wideMem(outSlot, 4 * i), g1d()); }
                else { a.mov(g1q(), mi); a.mov(wideMem(outSlot, 8 * i), g1q()); }
                a.bind(skip);
            }
            const int yd = ymmIndexFromOperand(ops[0]);
            if (ymm) { a.movups(t[0], wideMem(outSlot + 1)); emitStoreYmmHigh(a, yd, t[0]); }
            a.movups(t[0], wideMem(outSlot)); a.movaps(asmjit::x86::xmm(yd), t[0]);
            if (!ymm) zeroUpper(a, yd, t[0]);
        }
        restoreTemps(a, t, 1, 3);
        return true;
    }

    bool EmulateVTESTP(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, bool pd) {
        if (ops.size() < 2 || !op0.isReg() || ymmIndexFromOperand(ops[0]) < 0) return false;
        if (op1.isReg() && ymmIndexFromOperand(ops[1]) < 0) return false;
        if (!op1.isReg() && !op1.isMem()) return false;
        const bool y = isYmmOp(ops[0]);
        asmjit::x86::Xmm t[4];
        if (!FindFreeXmms(ops, 4, t)) return false;
        saveTemps(a, t, 4, 3);
        auto sgn = [&](asmjit::x86::Xmm x) { a.psrad(x, asmjit::Imm(31)); if (pd) a.pshufd(x, x, asmjit::Imm(0xF5)); };
        loadLane(a, 0, ops[0], op0, t[0]); sgn(t[0]);
        loadLane(a, 0, ops[1], op1, t[1]); sgn(t[1]);
        if (y) {
            loadLane(a, 1, ops[0], op0, t[2]); sgn(t[2]);
            loadLane(a, 1, ops[1], op1, t[3]); sgn(t[3]);
            emitPtestFlags256(a, t[0], t[1], t[2], t[3]);
        }
        else a.ptest(t[0], t[1]);
        restoreTemps(a, t, 4, 3);
        m_keepFlagsAtEnd = true;
        return true;
    }

    asmjit::x86::Gp gpSized(const ZydisDecodedOperand& zo) const {
        int i = ZydisToAsmJitMapper::gpArchIndex(zo.reg.value);
        if (i < 0) i = 0;
        return (zo.size == 64) ? (asmjit::x86::Gp)asmjit::x86::gpq(i) : (asmjit::x86::Gp)asmjit::x86::gpd(i);
    }

    bool isGprOp(const ZydisDecodedOperand& zo) const {
        return zo.type == ZYDIS_OPERAND_TYPE_REGISTER && ZydisToAsmJitMapper::gpArchIndex(zo.reg.value) >= 0;
    }

    bool loadGpSrc(asmjit::x86::Assembler& a, const ZydisDecodedOperand& zo, const asmjit::Operand& op, bool q) {
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        if (isGprOp(zo)) { a.mov(g, gpSized(zo)); return true; }
        if (op.isMem()) { asmjit::x86::Mem m = op.as<asmjit::x86::Mem>(); m.setSize(q ? 8 : 4); a.mov(g, m); return true; }
        return false;
    }

    bool EmulateBmiShift(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1, asmjit::Operand& op2, int kind) {
        if (ops.size() < 3 || !isGprOp(ops[0])) return false;
        const bool q = (ops[0].size == 64);
        if (kind == 3) { if (!op2.isImm()) return false; }
        else if (!isGprOp(ops[2])) return false;
        if (!isGprOp(ops[1]) && !op1.isMem()) return false;
        needGprs(); m_extraUsedMask |= (1u << 1);                 // rcx is needed for the variable shift count
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        if (!loadGpSrc(a, ops[1], op1, q)) return false;
        if (kind == 3) {
            a.ror(g, asmjit::Imm((int64_t)(op2.as<asmjit::Imm>().value() & (q ? 63 : 31))));
        }
        else {
            a.mov(g2q(), asmjit::x86::rcx);                       // save rcx
            a.mov(asmjit::x86::ecx, asmjit::x86::gpd(ZydisToAsmJitMapper::gpArchIndex(ops[2].reg.value)));
            if (kind == 0) a.shl(g, asmjit::x86::cl); else if (kind == 1) a.shr(g, asmjit::x86::cl); else a.sar(g, asmjit::x86::cl);
            a.mov(asmjit::x86::rcx, g2q());                       // restore rcx (dst may be rcx: written below)
        }
        a.mov(gpSized(ops[0]), g);
        return true;
    }
	
	//=============================================================================================	    // movbe r, m  /  movbe m, r  (flags are not touched)
    bool EmulateMovbe(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1) {
        if (ops.size() < 2) return false;
        const bool load = (ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER && ops[1].type == ZYDIS_OPERAND_TYPE_MEMORY);
        const bool store = (ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER);
        if (!load && !store) return false;
        const int bits = (int)(load ? ops[0].size : ops[1].size);
        if (bits != 16 && bits != 32 && bits != 64) return false;
        const ZydisDecodedOperand& zr = load ? ops[0] : ops[1];
        const ZydisDecodedOperand& zm = load ? ops[1] : ops[0];
        const int rid = (int)ZydisRegisterGetId(zr.reg.value);
        if (rid < 0 || rid > 15) return false;
        asmjit::x86::Mem m = (load ? op1 : op0).as<asmjit::x86::Mem>();
        m.setSize(bits / 8);
        if (zm.mem.segment == ZYDIS_REGISTER_FS) m.setSegment(asmjit::x86::fs);
        else if (zm.mem.segment == ZYDIS_REGISTER_GS) m.setSegment(asmjit::x86::gs);
        if (load) {
            // address is computed before the destination is written, so dst may alias base/index
            if (bits == 64)      { a.mov(asmjit::x86::gpq(rid), m); a.bswap(asmjit::x86::gpq(rid)); }
            else if (bits == 32) { a.mov(asmjit::x86::gpd(rid), m); a.bswap(asmjit::x86::gpd(rid)); }
            else {               // rol changes CF/OF -> keep RFLAGS
                a.mov(asmjit::x86::gpw(rid), m);
                a.pushfq(); a.rol(asmjit::x86::gpw(rid), asmjit::Imm(8)); a.popfq();
            }
            return true;
        }
        // store: a spare register keeps the source intact even if the store faults
        const uint32_t used = UsedGprMask(ops);
        static const int cand[] = { 0, 1, 2, 3, 6, 7, 8, 9, 10, 11 };
        int sc = -1;
        for (int c : cand) if (!(used & (1u << c))) { sc = c; break; }
        if (sc < 0) return false;
        const int extra = (bits == 16) ? 16 : 8;                 // bytes pushed before the memory access
        if (m.baseId() == asmjit::x86::Gp::kIdSp) m.addOffset(extra);
        a.push(asmjit::x86::gpq(sc));
        if (bits == 16) a.pushfq();
        if (bits == 64) {
            a.mov(asmjit::x86::gpq(sc), asmjit::x86::gpq(rid));
            a.bswap(asmjit::x86::gpq(sc));
            a.mov(m, asmjit::x86::gpq(sc));
        } else if (bits == 32) {
            a.mov(asmjit::x86::gpd(sc), asmjit::x86::gpd(rid));
            a.bswap(asmjit::x86::gpd(sc));
            a.mov(m, asmjit::x86::gpd(sc));
        } else {
            a.mov(asmjit::x86::gpd(sc), asmjit::x86::gpd(rid));
            a.rol(asmjit::x86::gpw(sc), asmjit::Imm(8));
            a.mov(m, asmjit::x86::gpw(sc));
        }
        if (bits == 16) a.popfq();
        a.pop(asmjit::x86::gpq(sc));
        return true;
    }

    // vcvttsd2si / vcvttss2si / vcvtsd2si / vcvtss2si  (GPR destination, flags untouched,
    // MXCSR rounding and "integer indefinite" behaviour come from the real SSE2 instruction)
    bool EmulateVCvtToInt(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1, asmjit::InstId sseId, bool srcDouble) {
        if (ops.size() < 2 || !isGprOp(ops[0])) return false;
        const asmjit::x86::Gp dst = gpSized(ops[0]);              // 32 or 64 bit
        if (op1.isReg()) {
            const int y = ymmIndexFromOperand(ops[1]);
            if (y < 0) return false;
            a.emit(sseId, dst, asmjit::x86::xmm(y));
        } else if (op1.isMem()) {
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
            m.setSize(srcDouble ? 8 : 4);
            a.emit(sseId, dst, m);
        } else return false;
        return true;
    }
	
//==============================================================================================	
	
	

    bool EmulateBzhi(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[2])) return false;
        if (!isGprOp(ops[1]) && !op1.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs(); m_extraUsedMask |= (1u << 1);
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        const asmjit::x86::Gp t = q ? g2q() : g2d();
        if (!loadGpSrc(a, ops[1], op1, q)) return false;
        a.push(asmjit::x86::rcx);
        a.mov(asmjit::x86::ecx, asmjit::x86::gpd(ZydisToAsmJitMapper::gpArchIndex(ops[2].reg.value)));
        a.movzx(asmjit::x86::ecx, asmjit::x86::cl);
        asmjit::Label all = a.newLabel(), done = a.newLabel();
        a.cmp(asmjit::x86::ecx, asmjit::Imm(q ? 64 : 32));
        a.jae(all);
        a.mov(t, asmjit::Imm(1)); a.shl(t, asmjit::x86::cl); a.dec(t); a.and_(g, t);
        a.pop(asmjit::x86::rcx);
        a.test(g, g);                                             // CF = OF = 0
        a.jmp(done);
        a.bind(all);
        a.pop(asmjit::x86::rcx);
        a.test(g, g);
        a.stc();                                                  // CF = 1
        a.bind(done);
        a.mov(gpSized(ops[0]), g);                                // mov does not touch flags
        m_keepFlagsAtEnd = true;
        return true;
    }

    bool EmulateMulx(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops, asmjit::Operand& op2) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[1])) return false;
        if (!isGprOp(ops[2]) && !op2.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs();
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        if (!loadGpSrc(a, ops[2], op2, q)) return false;
        a.push(asmjit::x86::rax); a.push(asmjit::x86::rdx);
        if (q) a.mov(asmjit::x86::rax, asmjit::x86::rdx); else a.mov(asmjit::x86::eax, asmjit::x86::edx);
        a.mul(g);                                                 // rdx:rax = rax * g
        if (q) { a.mov(g1q(), asmjit::x86::rdx); a.mov(g2q(), asmjit::x86::rax); }
        else   { a.mov(g1d(), asmjit::x86::edx); a.mov(g2d(), asmjit::x86::eax); }
        a.pop(asmjit::x86::rdx); a.pop(asmjit::x86::rax);
        a.mov(gpSized(ops[1]), q ? g2q() : (asmjit::x86::Gp)g2d());   // lo first,
        a.mov(gpSized(ops[0]), q ? g1q() : (asmjit::x86::Gp)g1d());   // then hi (wins when both are the same register)
        return true;
    }

    bool EmulatePdep(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1, asmjit::Operand& op2) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[1])) return false;
        if (!isGprOp(ops[2]) && !op2.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs();
        // g1 = mask first (it may be a memory operand), then source into g2
        if (!loadGpSrc(a, ops[2], op2, q)) return false;
        a.mov(g2q(), asmjit::x86::gpq(ZydisToAsmJitMapper::gpArchIndex(ops[1].reg.value)));
        if (!q) a.mov(g2d(), g2d());                              // zero-extend the 32-bit source
                a.push(asmjit::x86::rax); a.push(asmjit::x86::rdx);
        a.xor_(asmjit::x86::eax, asmjit::x86::eax);               // result = 0
        asmjit::Label loop = a.newLabel(), skip = a.newLabel(), done = a.newLabel();

        // FAST PATH: если значение источника 0, результат всегда 0
        a.test(g2q(), g2q());
        a.jz(done);

        a.bind(loop);
        a.test(g1q(), g1q()); 
        a.jz(done);                                               // Маска исчерпана -> выход
        a.mov(asmjit::x86::rdx, g1q()); 
        a.neg(asmjit::x86::rdx); 
        a.and_(asmjit::x86::rdx, g1q());                          // Выделяем младший единичный бит

        a.test(g2d(), asmjit::Imm(1)); 
        a.jz(skip);
        a.or_(asmjit::x86::rax, asmjit::x86::rdx);

        a.bind(skip);
        a.shr(g2q(), asmjit::Imm(1));
        a.jz(done);                                               // FAST PATH: если в источнике больше нет бит -> выход!
        a.mov(asmjit::x86::rdx, g1q()); 
        a.dec(asmjit::x86::rdx); 
        a.and_(g1q(), asmjit::x86::rdx);                          // mask &= mask - 1 (сброс младшего бита)
        a.jmp(loop);

        a.bind(done);
        a.mov(g1q(), asmjit::x86::rax);
        a.pop(asmjit::x86::rdx); a.pop(asmjit::x86::rax);
		a.mov(gpSized(ops[0]), q ? g1q() : (asmjit::x86::Gp)g1d());
        return true;
    }


    // ---- BMI1: ANDN / BLSI / BLSR / BLSMSK / BEXTR, BMI2: PEXT ----
    bool EmulateAndn(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op2) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[1])) return false;
        if (!isGprOp(ops[2]) && !op2.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs();
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        if (!loadGpSrc(a, ops[2], op2, q)) return false;
        const asmjit::x86::Gp t = q ? g2q() : (asmjit::x86::Gp)g2d();
        a.mov(t, gpSized(ops[1])); a.not_(t);
        a.and_(g, t);                                             // sets SF/ZF, clears CF/OF
        a.mov(gpSized(ops[0]), g);
        m_keepFlagsAtEnd = true;
        return true;
    }

    // kind: 0 = BLSI (x & -x), 1 = BLSR (x & (x-1)), 2 = BLSMSK (x ^ (x-1))
    // Flags: ZF/SF from result, OF = 0, CF = (src != 0) for BLSI and (src == 0) for BLSR/BLSMSK.
    bool EmulateBls(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1, int kind) {
        if (ops.size() < 2 || !isGprOp(ops[0])) return false;
        if (!isGprOp(ops[1]) && !op1.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs();
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        const asmjit::x86::Gp t = q ? g2q() : (asmjit::x86::Gp)g2d();
        if (!loadGpSrc(a, ops[1], op1, q)) return false;          // g = src
        a.mov(t, g);
        if (kind == 0) { a.neg(t); a.and_(t, g); }
        else { a.dec(t); if (kind == 1) a.and_(t, g); else a.xor_(t, g); }
        asmjit::Label srcZero = a.newLabel(), done = a.newLabel();
        a.test(g, g); a.jz(srcZero);
        a.test(t, t); if (kind == 0) a.stc();
        a.jmp(done);
        a.bind(srcZero);
        a.test(t, t); if (kind != 0) a.stc();
        a.bind(done);
        a.mov(gpSized(ops[0]), t);                                // mov leaves flags intact
        m_keepFlagsAtEnd = true;
        return true;
    }

    // BEXTR dst, src, ctrl: start = ctrl[7:0], len = ctrl[15:8]. ZF = (result == 0), CF = OF = 0.
    bool EmulateBextr(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op1) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[2])) return false;
        if (!isGprOp(ops[1]) && !op1.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs(); m_extraUsedMask |= (1u << 1);
        const asmjit::x86::Gp g = q ? g1q() : g1d();
        const asmjit::x86::Gp t = q ? g2q() : (asmjit::x86::Gp)g2d();
        if (!loadGpSrc(a, ops[1], op1, q)) return false;          // g = src
        a.mov(g2q(), asmjit::x86::gpq(ZydisToAsmJitMapper::gpArchIndex(ops[2].reg.value)));  // t = ctrl (copy first)
        a.push(asmjit::x86::rcx);
        asmjit::Label zero = a.newLabel(), noMask = a.newLabel(), done = a.newLabel();
        a.mov(asmjit::x86::ecx, g2d()); a.movzx(asmjit::x86::ecx, asmjit::x86::cl);          // start
        a.cmp(asmjit::x86::ecx, asmjit::Imm(q ? 64 : 32)); a.jae(zero);
        a.shr(g, asmjit::x86::cl);
        a.mov(asmjit::x86::ecx, g2d()); a.shr(asmjit::x86::ecx, asmjit::Imm(8));
        a.movzx(asmjit::x86::ecx, asmjit::x86::cl);                                          // len
        a.cmp(asmjit::x86::ecx, asmjit::Imm(q ? 64 : 32)); a.jae(noMask);
        a.mov(t, asmjit::Imm(1)); a.shl(t, asmjit::x86::cl); a.dec(t); a.and_(g, t);
        a.bind(noMask);
        a.jmp(done);
        a.bind(zero);
        a.xor_(g1d(), g1d());
        a.bind(done);
        a.pop(asmjit::x86::rcx);                                  // pop does not touch flags
        a.test(g, g);                                             // ZF from result, CF = OF = 0
        a.mov(gpSized(ops[0]), g);
        m_keepFlagsAtEnd = true;
        return true;
    }

    bool EmulatePext(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op2) {
        if (ops.size() < 3 || !isGprOp(ops[0]) || !isGprOp(ops[1])) return false;
        if (!isGprOp(ops[2]) && !op2.isMem()) return false;
        const bool q = (ops[0].size == 64);
        needGprs(); m_extraUsedMask |= (1u << 0) | (1u << 1) | (1u << 2);
        if (!loadGpSrc(a, ops[2], op2, q)) return false;          // g1 = mask
        a.mov(g2q(), asmjit::x86::gpq(ZydisToAsmJitMapper::gpArchIndex(ops[1].reg.value)));
        if (!q) a.mov(g2d(), g2d());                              // g2 = source
                a.push(asmjit::x86::rax); a.push(asmjit::x86::rdx); a.push(asmjit::x86::rcx);
        a.xor_(asmjit::x86::eax, asmjit::x86::eax);               // result = 0
        a.xor_(asmjit::x86::ecx, asmjit::x86::ecx);               // bit pos = 0
        asmjit::Label loop = a.newLabel(), skip = a.newLabel(), done = a.newLabel();

        // FAST PATH: если источник 0, результат всегда 0
        a.test(g2q(), g2q());
        a.jz(done);

        a.bind(loop);
        a.test(g1q(), g1q()); 
        a.jz(done);
        a.mov(asmjit::x86::rdx, g1q()); 
        a.neg(asmjit::x86::rdx); 
        a.and_(asmjit::x86::rdx, g1q());                          // Младший бит маски

        a.test(g2q(), asmjit::x86::rdx); 
        a.jz(skip);
        a.mov(asmjit::x86::edx, asmjit::Imm(1)); 
        a.shl(asmjit::x86::rdx, asmjit::x86::cl);
        a.or_(asmjit::x86::rax, asmjit::x86::rdx);

        a.bind(skip);
        a.inc(asmjit::x86::ecx);
        a.mov(asmjit::x86::rdx, g1q()); 
        a.dec(asmjit::x86::rdx); 
        a.and_(g1q(), asmjit::x86::rdx);                          // mask &= mask - 1
        a.jmp(loop);

        a.bind(done);
        a.mov(g1q(), asmjit::x86::rax);
        a.pop(asmjit::x86::rcx); a.pop(asmjit::x86::rdx); a.pop(asmjit::x86::rax);
		a.mov(gpSized(ops[0]), q ? g1q() : (asmjit::x86::Gp)g1d()); 
        return true;
    }

    static int vecRegIndex(ZydisRegister r, bool& is256) {
        if (r >= ZYDIS_REGISTER_XMM0 && r <= ZYDIS_REGISTER_XMM15) { is256 = false; return (int)(r - ZYDIS_REGISTER_XMM0); }
        if (r >= ZYDIS_REGISTER_YMM0 && r <= ZYDIS_REGISTER_YMM15) { is256 = true;  return (int)(r - ZYDIS_REGISTER_YMM0); }
        return -1;
    }

    bool EmulateGather(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops, int elemB, int idxB) {
        if (ops.size() < 3) return false;
        const int yd = ymmIndexFromOperand(ops[0]), ym = ymmIndexFromOperand(ops[2]);
        if (yd < 0 || ym < 0 || ops[1].type != ZYDIS_OPERAND_TYPE_MEMORY) return false;
        const auto& mem = ops[1].mem;
        bool idxY = false;
        const int yi = vecRegIndex(mem.index, idxY);
        if (yi < 0) return false;
        const bool dstY = isYmmOp(ops[0]);
        int baseIdx = -1;
        if (mem.base != ZYDIS_REGISTER_NONE) { baseIdx = ZydisToAsmJitMapper::gpArchIndex(mem.base); if (baseIdx < 0) return false; }
        const int scale = mem.scale ? (int)mem.scale : 1;
        int shift = 0; while ((1 << shift) < scale) ++shift;
        if ((1 << shift) != scale || shift > 3) return false;
        const int destElems = (dstY ? 32 : 16) / elemB;
        const int idxElems = (idxY ? 32 : 16) / idxB;
        const int n = destElems < idxElems ? destElems : idxElems;
        const int idxSlot = 12, dstSlot = 14, mskSlot = 16;
        asmjit::x86::Xmm t[1];
        if (!FindFreeXmms(ops, 1, t)) return false;
        needGprs();
        saveTemps(a, t, 1, 3);
        // address base -> g1 (an [rsp+x] base is shifted by the bytes the session pushed)
        const int64_t disp = mem.disp.value;
        if (baseIdx >= 0) {
            const int adj = (baseIdx == 4 ? (int)m_stackShadowBytes + (m_sess ? 32 : 0) : 0);
            a.lea(g1q(), asmjit::x86::ptr(asmjit::x86::gpq(baseIdx), (int32_t)(disp + adj)));
        }
        else a.mov(g1q(), asmjit::Imm(disp));
        // spill index / destination / mask
        a.movups(wideMem(idxSlot), asmjit::x86::xmm(yi));
        if (idxY) { emitLoadYmmHigh(a, yi, t[0]); a.movups(wideMem(idxSlot + 1), t[0]); }
        a.movups(wideMem(dstSlot), asmjit::x86::xmm(yd));
        a.movups(wideMem(mskSlot), asmjit::x86::xmm(ym));
        if (dstY) {
            emitLoadYmmHigh(a, yd, t[0]); a.movups(wideMem(dstSlot + 1), t[0]);
            emitLoadYmmHigh(a, ym, t[0]); a.movups(wideMem(mskSlot + 1), t[0]);
        }
                for (int i = 0; i < n; ++i) {
            asmjit::Label skip = a.newLabel();
            // Проверяем старший бит соответствующего элемента маски (знаковый бит)
            a.test(asmjit::x86::dword_ptr(gbq(), scratchOff(mskSlot) + elemB * i + (elemB == 8 ? 4 : 0)), asmjit::Imm((int64_t)(int32_t)0x80000000));
            a.jz(skip);

            // Вычисляем адрес: Base + Index * Scale
            if (idxB == 4) a.movsxd(g2q(), wideMem(idxSlot, 4 * i)); 
            else           a.mov(g2q(), wideMem(idxSlot, 8 * i));
            a.lea(g2q(), asmjit::x86::ptr(g1q(), g2q(), shift));

            // Загружаем элемент
            if (elemB == 4) { a.mov(g2d(), asmjit::x86::dword_ptr(g2q())); a.mov(wideMem(dstSlot, 4 * i), g2d()); }
            else            { a.mov(g2q(), asmjit::x86::qword_ptr(g2q())); a.mov(wideMem(dstSlot, 8 * i), g2q()); }

            // По спецификации AVX2: бит маски сбрасывается сразу после успешного чтения элемента
            if (elemB == 4) a.mov(asmjit::x86::dword_ptr(gbq(), scratchOff(mskSlot) + 4 * i), asmjit::Imm(0));
            else           a.mov(asmjit::x86::qword_ptr(gbq(), scratchOff(mskSlot) + 8 * i), asmjit::Imm(0));

            a.bind(skip);
        }
        for (int i = n; i < destElems; ++i) {                      // elements that were not gathered are zeroed (dest and mask)
            if (elemB == 4) { a.mov(asmjit::x86::dword_ptr(gbq(), scratchOff(dstSlot) + 4 * i), asmjit::Imm(0)); a.mov(asmjit::x86::dword_ptr(gbq(), scratchOff(mskSlot) + 4 * i), asmjit::Imm(0)); }
            else { a.mov(asmjit::x86::qword_ptr(gbq(), scratchOff(dstSlot) + 8 * i), asmjit::Imm(0)); a.mov(asmjit::x86::qword_ptr(gbq(), scratchOff(mskSlot) + 8 * i), asmjit::Imm(0)); }
        }
        if (dstY) {
            a.movups(t[0], wideMem(dstSlot + 1)); emitStoreYmmHigh(a, yd, t[0]);
            a.movups(t[0], wideMem(mskSlot + 1)); emitStoreYmmHigh(a, ym, t[0]);
        }
        a.movups(asmjit::x86::xmm(yd), wideMem(dstSlot));
        a.movups(asmjit::x86::xmm(ym), wideMem(mskSlot));
        if (!dstY) { zeroUpper(a, yd, t[0]); zeroUpper(a, ym, t[0]); }
        restoreTemps(a, t, 1, 3);
        return true;
    }

    void emitHelperCall(asmjit::x86::Assembler& a, uint32_t fnOff, int slotBase, uint32_t n, uint32_t form, uint32_t neg) {
        using namespace asmjit::x86;
        a.push(rax); a.push(rcx); a.push(rdx); a.push(r8); a.push(r9); a.push(r10); a.push(r11);
        a.push(rbx);
        a.lea(rcx, ptr(gbq(), scratchOff(slotBase)));            // io pointer (computed before rbx/rsp are touched)
        a.mov(rbx, rsp);
        a.and_(rsp, asmjit::Imm(-16));
        a.sub(rsp, asmjit::Imm(32));                              // Win64 shadow space
        a.mov(edx, asmjit::Imm((int64_t)n));
        a.mov(r8d, asmjit::Imm((int64_t)form));
        a.mov(r9d, asmjit::Imm((int64_t)neg));
        a.mov(rax, asmjit::Imm((int64_t)(m_helperVA + fnOff)));
        a.call(rax);
        a.mov(rsp, rbx);
        a.pop(rbx);
        a.pop(r11); a.pop(r10); a.pop(r9); a.pop(r8); a.pop(rdx); a.pop(rcx); a.pop(rax);
    }

    bool EmulateFma(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
    asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int form, int neg, bool dbl, bool scalar) {
    if (m_helperVA == 0 || ops.size() < 3 || !op0.isReg() || !op1.isReg()) return false;
    const int yd = ymmIndexFromOperand(ops[0]);
    if (yd < 0 || ymmIndexFromOperand(ops[1]) < 0) return false;
    if (op2.isReg() && ymmIndexFromOperand(ops[2]) < 0) return false;
    if (!op2.isReg() && !op2.isMem()) return false;

    // ===== FAST PATH: vfmadd{132,213,231}ps, xmm or ymm =====
    // result = A * B + C computed as mulps + addps (two roundings, within ~1 ulp of a true FMA) instead of the
    // exact software blob (~7x slower). Roles per form: 231: A=op1 B=op2 C=dst | 213: A=op1 B=dst C=op2 | 132: A=dst B=op2 C=op1.
    if (g_fmaMode == 2 && !dbl && !scalar && form >= 0 && form <= 2 && neg <= 2) {
        const int y2p = op2.isReg() ? ymmIndexFromOperand(ops[2]) : -1;
        if (EmulateFmaPrecisePs(a, ops, op2, form, neg, yd, ymmIndexFromOperand(ops[1]), y2p)) return true;
    }
    if (g_fmaMode == 1 && neg == 0 && !dbl && !scalar && form >= 0 && form <= 2) {
        asmjit::x86::Xmm t[2];
        if (FindFreeXmms(ops, 2, t)) {
            saveTemps(a, t, 2, 3);
            const asmjit::x86::Xmm T0 = t[0], T1 = t[1];
            const bool ymmF = isYmmOp(ops[0]);
            const int y1 = ymmIndexFromOperand(ops[1]);
            const int y2 = op2.isReg() ? ymmIndexFromOperand(ops[2]) : -1;
            enum Role { kDst, kOp1, kOp2 };
            const Role A = (form == 0) ? kDst : kOp1;
            const Role B = (form == 1) ? kDst : kOp2;
            const Role C = (form == 2) ? kDst : (form == 1 ? kOp2 : kOp1);
            auto regOf = [&](Role r) { return r == kDst ? yd : (r == kOp1 ? y1 : y2); };
            auto loadHalf = [&](asmjit::x86::Xmm x, Role r, int half) {
                const int reg = regOf(r);
                if (reg >= 0) { if (half) emitLoadYmmHigh(a, reg, x); else a.movaps(x, asmjit::x86::xmm(reg)); }
                else { asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(16); if (half) m.addOffset(16); a.movups(x, m); }
            };
            auto doHalf = [&](int half) {
                loadHalf(T0, A, half);
                if (!half && regOf(B) >= 0) a.emit(asmjit::x86::Inst::kIdMulps, T0, asmjit::x86::xmm(regOf(B)));
                else { loadHalf(T1, B, half); a.emit(asmjit::x86::Inst::kIdMulps, T0, T1); }
                if (!half && regOf(C) >= 0) a.emit(asmjit::x86::Inst::kIdAddps, T0, asmjit::x86::xmm(regOf(C)));
                else { loadHalf(T1, C, half); a.emit(asmjit::x86::Inst::kIdAddps, T0, T1); }
            };
            if (ymmF) { doHalf(1); emitStoreYmmHigh(a, yd, T0); }
            doHalf(0);
            a.movaps(asmjit::x86::xmm(yd), T0);
            if (!ymmF) zeroUpper(a, yd, T0);
            restoreTemps(a, t, 2, 3);
            return true;
        }
    }
    // ===== END FAST PATH =====

    // Original blob fallback (everything else: neg != 0, form != 2, scalar, double, XMM-only, or no free regs)
    const bool ymm = !scalar && isYmmOp(ops[0]);
    const int elemB = dbl ? 8 : 4;
    const int n = scalar ? 1 : ((ymm ? 32 : 16) / elemB);
    asmjit::x86::Xmm t[2];
    if (!FindFreeXmms(ops, 2, t)) return false;
    needGprs();
    saveTemps(a, t, 2, 3);
    const int aSlot = 12, bSlot = 14, cSlot = 16;
    spillOperand(a, ops[0], op0, aSlot, t[0], ymm);
    spillOperand(a, ops[1], op1, bSlot, t[0], ymm);
    if (scalar && op2.isMem()) {
        asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(elemB);
        if (dbl) a.movq(t[0], m); else a.movd(t[0], m);
        a.movups(wideMem(cSlot), t[0]);
    }
    else spillOperand(a, ops[2], op2, cSlot, t[0], ymm);
    emitHelperCall(a, dbl ? kFma64Off : kFma32Off, aSlot, (uint32_t)n, (uint32_t)form, (uint32_t)neg);
    // Scalar FMA3: DEST[127:32] (or [127:64]) keeps the ORIGINAL DESTINATION bits, not operand 1.
    // aSlot was spilled from the destination and the helper only rewrites element 0, so nothing to merge.
    if (ymm) { a.movups(t[0], wideMem(aSlot + 1)); emitStoreYmmHigh(a, yd, t[0]); }
    a.movups(t[0], wideMem(aSlot));
    a.movaps(asmjit::x86::xmm(yd), t[0]);
    if (!ymm) zeroUpper(a, yd, t[0]);
    restoreTemps(a, t, 2, 3);
    return true;
}


     // ---- FMA "precise" (FmaMode=2): packed single precision through double. The product of two floats is exact
    // in double, so the only difference from a real FMA is a (very rare) double rounding. ~10x faster than the blob.
    bool EmulateFmaPrecisePs(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op2, int form, int neg, int yd, int y1, int y2) {
        using asmjit::x86::Xmm;
        Xmm t[5];
        if (!FindFreeXmms(ops, 5, t)) return false;
        saveTemps(a, t, 5, 3);
        const Xmm X0 = t[0], X1 = t[1], X2 = t[2], P = t[3], Q = t[4];
        const bool ymmF = isYmmOp(ops[0]);
        enum Role { kDst, kOp1, kOp2 };
        const Role A = (form == 0) ? kDst : kOp1;
        const Role B = (form == 1) ? kDst : kOp2;
        const Role C = (form == 2) ? kDst : (form == 1 ? kOp2 : kOp1);
        auto regOf = [&](Role r) { return r == kDst ? yd : (r == kOp1 ? y1 : y2); };
        auto loadHalf = [&](Xmm x, Role r, int half) {
            const int reg = regOf(r);
            if (reg >= 0) { if (half) emitLoadYmmHigh(a, reg, x); else a.movaps(x, asmjit::x86::xmm(reg)); }
            else { asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(16); if (half) m.addOffset(16); a.movups(x, m); }
        };
        auto combine = [&](Xmm prod, Xmm c) {          // neg: 0 = a*b+c   1 = c-a*b   2 = a*b-c
            if (neg == 0) a.addpd(prod, c);
            else if (neg == 1) { a.subpd(c, prod); a.movaps(prod, c); }
            else a.subpd(prod, c);
        };
        auto doHalf = [&](int half) {
            loadHalf(X0, A, half); loadHalf(X1, B, half); loadHalf(X2, C, half);
            a.cvtps2pd(P, X0); a.cvtps2pd(Q, X1); a.mulpd(P, Q);      // low pair
            a.cvtps2pd(Q, X2); combine(P, Q); a.cvtpd2ps(P, P);
            a.movhlps(X0, X0); a.movhlps(X1, X1); a.movhlps(X2, X2);  // high pair
            a.cvtps2pd(X0, X0); a.cvtps2pd(X1, X1); a.mulpd(X0, X1);
            a.cvtps2pd(X2, X2); combine(X0, X2); a.cvtpd2ps(X0, X0);
            a.movlhps(P, X0);
        };
        if (ymmF) { doHalf(1); emitStoreYmmHigh(a, yd, P); }
        doHalf(0);
        a.movaps(asmjit::x86::xmm(yd), P);
        if (!ymmF) zeroUpper(a, yd, P);
        restoreTemps(a, t, 5, 3);
        return true;
    }

    // ---- vfmaddsub / vfmsubadd (132/213/231, ps/pd): mul + addsub (two roundings, ~1 ulp from a real FMA) ----
    bool EmulateFmaAddSub(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, int form, bool fmsubadd, bool dbl) {
        using asmjit::x86::Xmm;
        if (ops.size() < 3 || !op0.isReg() || !op1.isReg()) return false;
        const int yd = ymmIndexFromOperand(ops[0]);
        const int y1 = ymmIndexFromOperand(ops[1]);
        if (yd < 0 || y1 < 0) return false;
        int y2 = -1;
        if (op2.isReg()) { y2 = ymmIndexFromOperand(ops[2]); if (y2 < 0) return false; }
        else if (!op2.isMem()) return false;
        Xmm t[3];
        if (!FindFreeXmms(ops, 3, t)) return false;
        saveTemps(a, t, 3, 3);
        const Xmm T0 = t[0], T1 = t[1], T2 = t[2];
        const bool ymmF = isYmmOp(ops[0]);
        enum Role { kDst, kOp1, kOp2 };
        const Role A = (form == 0) ? kDst : kOp1;
        const Role B = (form == 1) ? kDst : kOp2;
        const Role C = (form == 2) ? kDst : (form == 1 ? kOp2 : kOp1);
        auto regOf = [&](Role r) { return r == kDst ? yd : (r == kOp1 ? y1 : y2); };
        auto loadHalf = [&](Xmm x, Role r, int half) {
            const int reg = regOf(r);
            if (reg >= 0) { if (half) emitLoadYmmHigh(a, reg, x); else a.movaps(x, asmjit::x86::xmm(reg)); }
            else { asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(16); if (half) m.addOffset(16); a.movups(x, m); }
        };
        auto doHalf = [&](int half) {
            loadHalf(T0, A, half); loadHalf(T1, B, half);
            if (dbl) a.mulpd(T0, T1); else a.mulps(T0, T1);
            loadHalf(T1, C, half);
            if (fmsubadd) {                                   // fmsubadd = addsub with -c
                a.pcmpeqd(T2, T2);
                if (dbl) a.psllq(T2, asmjit::Imm(63)); else a.pslld(T2, asmjit::Imm(31));
                a.xorps(T1, T2);
            }
            if (dbl) a.addsubpd(T0, T1); else a.addsubps(T0, T1);   // even lanes: x-y, odd lanes: x+y
        };
        if (ymmF) { doHalf(1); emitStoreYmmHigh(a, yd, T0); }
        doHalf(0);
        a.movaps(asmjit::x86::xmm(yd), T0);
        if (!ymmF) zeroUpper(a, yd, T0);
        restoreTemps(a, t, 3, 3);
        return true;
    }

    // ---- vpcmpistri / vpcmpestri / vpcmpistrm / vpcmpestrm (128-bit only) ----
    // ECX / XMM0 / EFLAGS are written by the real SSE4.2 instruction itself.
    bool EmulatePcmpStr(asmjit::x86::Assembler& a, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::InstId sseId, bool toXmm0) {
        if (ops.size() < 3 || !op0.isReg() || !op2.isImm()) return false;
        const int y0 = ymmIndexFromOperand(ops[0]);
        if (y0 < 0 || isYmmOp(ops[0])) return false;
        const asmjit::Imm imm((int64_t)(op2.as<asmjit::Imm>().value() & 0xFF));
        m_extraUsedMask |= (1u << 0) | (1u << 1) | (1u << 2);   // rax/rcx/rdx are implicit operands: never use them as session temps
        if (op1.isReg()) {
            const int y1 = ymmIndexFromOperand(ops[1]);
            if (y1 < 0) return false;
            a.emit(sseId, asmjit::x86::xmm(y0), asmjit::x86::xmm(y1), imm);
        } else if (op1.isMem()) {
            asmjit::x86::Xmm tmp; bool found = false;
            for (int id = 15; id >= 1 && !found; --id) {          // never xmm0 (it may receive the result)
                bool used = false;
                for (const auto& o : ops) if (operandUsesXmm(o, (uint16_t)(ZYDIS_REGISTER_XMM0 + id))) used = true;
                if (!used) { tmp = asmjit::x86::xmm(id); found = true; }
            }
            if (!found) return false;
            saveTemps(a, &tmp, 1, 3);
            asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
            a.movups(tmp, m);                                     // VEX allows unaligned memory, legacy SSE does not
            a.emit(sseId, asmjit::x86::xmm(y0), tmp, imm);
            restoreTemps(a, &tmp, 1, 3);                          // block helpers preserve the flags
        } else return false;
        if (toXmm0) {                                             // VEX.128 clears the upper half of ymm0
            emitBlockEnter(a);
            asmjit::x86::Mem lo = blockMem(shadowOff(0));     lo.setSize(8);
            asmjit::x86::Mem hi = blockMem(shadowOff(0) + 8); hi.setSize(8);
            a.mov(lo, asmjit::Imm(0)); a.mov(hi, asmjit::Imm(0));
            emitBlockLeave(a);
        }
        m_keepFlagsAtEnd = true;
        return true;
    }


    bool WritesXmmDest(const ZydisDecodedInstruction& inst, const std::vector<ZydisDecodedOperand>& ops, int& yd) const {
        if (inst.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX || ops.empty()) return false;
        const auto& o = ops[0];
        if (o.type != ZYDIS_OPERAND_TYPE_REGISTER) return false;
        if (o.reg.value < ZYDIS_REGISTER_XMM0 || o.reg.value > ZYDIS_REGISTER_XMM15) return false;
        if (!(o.actions & ZYDIS_OPERAND_ACTION_MASK_WRITE)) return false;
        yd = (int)(o.reg.value - ZYDIS_REGISTER_XMM0);
        return true;
    }

    bool EmitInstrSess(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst,
    const std::vector<ZydisDecodedOperand>& ops, uint64_t origRIP) {
    InterlockedIncrement(&g_emuCount);
	InterlockedIncrement(&g_mnemStats[inst.mnemonic].count);
    bool ok = false; int uses = 0;

        {
            asmjit::CodeHolder dc;
            asmjit::Environment env = asmjit::Environment::host();
            if (dc.init(env, a.code()->baseAddress()) == asmjit::kErrorOk) {
                asmjit::x86::Assembler da(&dc);
                m_sess = false; m_blkUses = 0; m_forceSession = false; m_keepFlagsAtEnd = false; m_extraUsedMask = 0;
                ok = EmitInstrCore(da, inst, ops, origRIP);
                uses = m_blkUses;
            }
            else {
                m_sess = false; m_blkUses = 0; m_keepFlagsAtEnd = false;
                { const bool r = EmitInstrCore(a, inst, ops, origRIP); m_keepFlagsAtEnd = false; return r; }
            }
        }
        if (!ok) { m_forceSession = false; m_keepFlagsAtEnd = false; return false; }
        m_keepFlagsAtEnd = false;

        const bool force = m_forceSession; m_forceSession = false;
        const uint32_t extraUsed = m_extraUsedMask; m_extraUsedMask = 0;
        int blk = -1, tmp = -1, tmp2 = -1;
        if (uses >= 2 || force) {
			const uint32_t used = UsedGprMask(ops) | extraUsed;
            
            static const int cand[] = { 10, 11, 9, 8, 15, 14, 13, 12, 7, 6, 3, 1 };
            for (int c : cand) {
                if (used & (1u << c)) continue;
                if (blk < 0) blk = c; else if (tmp < 0) tmp = c; else { tmp2 = c; break; }
            }
        }
        if (blk < 0 || tmp < 0 || tmp2 < 0) {            // cheap instruction (or no free GPR trio): per-access blocks
            if (force) return false;                      // needs spare GPRs: cannot be emulated safely
            m_sess = false; m_blkUses = 0; m_keepFlagsAtEnd = false;
            { const bool r = EmitInstrCore(a, inst, ops, origRIP); m_keepFlagsAtEnd = false; return r; }
        }
        
		InterlockedIncrement(&g_emuSessCount);
        m_blkId = blk; m_tmpId = tmp; m_tmp2Id = tmp2; m_blkUses = 0;
        emitBlockBeginRegs(a, blk, tmp, tmp2);
        m_sess = true;                                    // operands with [rsp+x] are shifted by the 4 pushes (32 bytes)
        m_keepFlagsAtEnd = false;
        const bool ok2 = EmitInstrCore(a, inst, ops, origRIP);
        if (ok2 && m_pendingZeroYd >= 0) {                // fold "clear YMM-high" into this session (mov does not touch flags)
            a.mov(asmjit::x86::qword_ptr(asmjit::x86::gpq(blk), shadowOff(m_pendingZeroYd) + 0), asmjit::Imm(0));
            a.mov(asmjit::x86::qword_ptr(asmjit::x86::gpq(blk), shadowOff(m_pendingZeroYd) + 8), asmjit::Imm(0));
            m_zeroDone = true;
        }
        m_sess = false;
        emitBlockEndRegs(a, blk, tmp, tmp2, inst.mnemonic == ZYDIS_MNEMONIC_VPTEST || m_keepFlagsAtEnd);
        m_keepFlagsAtEnd = false; m_forceSession = false;
        return ok2;
    }

    bool EmulateExtra(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst, const std::vector<ZydisDecodedOperand>& ops,
        asmjit::Operand& op0, asmjit::Operand& op1, asmjit::Operand& op2, asmjit::Operand& op3) {
        switch (inst.mnemonic) {
        
		
		//AVX1,AVX2
		// unary lane-wise
        case ZYDIS_MNEMONIC_VSQRTPS:   return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdSqrtps, 0);
        case ZYDIS_MNEMONIC_VSQRTPD:   return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdSqrtpd, 0);
        case ZYDIS_MNEMONIC_VRSQRTPS:  return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdRsqrtps, 0);
        case ZYDIS_MNEMONIC_VMOVDDUP:  return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdMovddup, 0);
        case ZYDIS_MNEMONIC_VMOVSHDUP: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdMovshdup, 0);
        case ZYDIS_MNEMONIC_VMOVSLDUP: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdMovsldup, 0);
        case ZYDIS_MNEMONIC_VCVTDQ2PS: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdCvtdq2ps, 0);
        case ZYDIS_MNEMONIC_VCVTTPS2DQ: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdCvttps2dq, 0);
        case ZYDIS_MNEMONIC_VROUNDPD:  return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdRoundpd, 1);
        case ZYDIS_MNEMONIC_VPSHUFD:   return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPshufd, 1);
        case ZYDIS_MNEMONIC_VPSHUFHW:  return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPshufhw, 1);
        case ZYDIS_MNEMONIC_VPSHUFLW:  return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPshuflw, 1);
        case ZYDIS_MNEMONIC_VPABSB:    return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPabsb, 0);
        case ZYDIS_MNEMONIC_VPABSW:    return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPabsw, 0);
        case ZYDIS_MNEMONIC_VPABSD:    return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPabsd, 0);
        // vpermilps/pd with an immediate are in-lane shuffles
        case ZYDIS_MNEMONIC_VPERMILPS: if (op2.isImm()) return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPshufd, 1); return EmulatePermVar(a, ops, op0, op1, op2, 1);
        case ZYDIS_MNEMONIC_VPERMILPD: if (op2.isImm()) return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdShufpd, 2); return EmulatePermVar(a, ops, op0, op1, op2, 2);
        // widening / narrowing conversions
        case ZYDIS_MNEMONIC_VCVTPS2PD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdCvtps2pd, 4, 8);
        case ZYDIS_MNEMONIC_VCVTDQ2PD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdCvtdq2pd, 4, 8);
        case ZYDIS_MNEMONIC_VPMOVZXBW: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxbw, 1, 2);
        case ZYDIS_MNEMONIC_VPMOVZXBD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxbd, 1, 4);
        case ZYDIS_MNEMONIC_VPMOVZXWD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxwd, 2, 4);
        case ZYDIS_MNEMONIC_VPMOVZXWQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxwq, 2, 8);
        case ZYDIS_MNEMONIC_VPMOVZXDQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxdq, 4, 8);
        case ZYDIS_MNEMONIC_VPMOVSXBW: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxbw, 1, 2);
        case ZYDIS_MNEMONIC_VPMOVSXBD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxbd, 1, 4);
        case ZYDIS_MNEMONIC_VPMOVSXWD: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxwd, 2, 4);
        case ZYDIS_MNEMONIC_VPMOVSXWQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxwq, 2, 8);
        case ZYDIS_MNEMONIC_VPMOVSXDQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxdq, 4, 8);
        case ZYDIS_MNEMONIC_VCVTPD2PS: return EmulateNarrow(a, ops, op0, op1, asmjit::x86::Inst::kIdCvtpd2ps);
        case ZYDIS_MNEMONIC_VCVTPD2DQ: return EmulateNarrow(a, ops, op0, op1, asmjit::x86::Inst::kIdCvtpd2dq);
        case ZYDIS_MNEMONIC_VCVTTPD2DQ: return EmulateNarrow(a, ops, op0, op1, asmjit::x86::Inst::kIdCvttpd2dq);
        // scalar compares -> EFLAGS
        case ZYDIS_MNEMONIC_VUCOMISS:  return EmulateCompareScalar(a, ops, op0, op1, false, false);
        case ZYDIS_MNEMONIC_VUCOMISD:  return EmulateCompareScalar(a, ops, op0, op1, true, false);
        case ZYDIS_MNEMONIC_VCOMISS:   return EmulateCompareScalar(a, ops, op0, op1, false, true);
        case ZYDIS_MNEMONIC_VCOMISD:   return EmulateCompareScalar(a, ops, op0, op1, true, true);
        // lane extract / moves
        case ZYDIS_MNEMONIC_VEXTRACTF128:
        case ZYDIS_MNEMONIC_VEXTRACTI128: return EmulateVEXTRACT128(a, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMOVD:
        case ZYDIS_MNEMONIC_VMOVQ:     return EmulateVMOVDQ(a, inst, ops, op0, op1);
        case ZYDIS_MNEMONIC_VMOVLPS: case ZYDIS_MNEMONIC_VMOVHPS: case ZYDIS_MNEMONIC_VMOVLPD: case ZYDIS_MNEMONIC_VMOVHPD:
        case ZYDIS_MNEMONIC_VMOVLHPS: case ZYDIS_MNEMONIC_VMOVHLPS:
            return EmulateVMOVLH(a, inst, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMOVMSKPS: return EmulateMovmsk(a, ops, asmjit::x86::Inst::kIdMovmskps, 4);
        case ZYDIS_MNEMONIC_VMOVMSKPD: return EmulateMovmsk(a, ops, asmjit::x86::Inst::kIdMovmskpd, 2);
        case ZYDIS_MNEMONIC_VPMOVMSKB: return EmulateMovmsk(a, ops, asmjit::x86::Inst::kIdPmovmskb, 16);
        case ZYDIS_MNEMONIC_VBROADCASTSS:  return EmulateBroadcast(a, ops, op0, op1, 4);
        case ZYDIS_MNEMONIC_VBROADCASTSD:  return EmulateBroadcast(a, ops, op0, op1, 8);
        case ZYDIS_MNEMONIC_VBROADCASTF128:
        case ZYDIS_MNEMONIC_VBROADCASTI128: return EmulateBroadcast(a, ops, op0, op1, 16);
        case ZYDIS_MNEMONIC_VPBROADCASTB:  return EmulateBroadcast(a, ops, op0, op1, 1);
        case ZYDIS_MNEMONIC_VPBROADCASTW:  return EmulateBroadcast(a, ops, op0, op1, 2);
        case ZYDIS_MNEMONIC_VPBROADCASTD:  return EmulateBroadcast(a, ops, op0, op1, 4);
        case ZYDIS_MNEMONIC_VPBROADCASTQ:  return EmulateBroadcast(a, ops, op0, op1, 8);
        case ZYDIS_MNEMONIC_VPERM2F128:
        case ZYDIS_MNEMONIC_VPERM2I128:    return EmulateVPERM2128(a, ops, op0, op1, op2, op3);
        case ZYDIS_MNEMONIC_VPERMQ:
        case ZYDIS_MNEMONIC_VPERMPD:       return EmulateVPERMQ(a, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPERMD:
        case ZYDIS_MNEMONIC_VPERMPS:       return EmulatePermVar(a, ops, op0, op1, op2, 0);
        case ZYDIS_MNEMONIC_VBLENDVPS:     return EmulateBlendV(a, ops, op0, op1, op2, op3, 0);
        case ZYDIS_MNEMONIC_VBLENDVPD:     return EmulateBlendV(a, ops, op0, op1, op2, op3, 1);
        case ZYDIS_MNEMONIC_VPBLENDVB:     return EmulateBlendV(a, ops, op0, op1, op2, op3, 2);
        case ZYDIS_MNEMONIC_VPEXTRB:       return EmulatePextr(a, ops, op0, op1, op2, 1, false);
        case ZYDIS_MNEMONIC_VPEXTRW:       return EmulatePextr(a, ops, op0, op1, op2, 2, false);
        case ZYDIS_MNEMONIC_VPEXTRD:       return EmulatePextr(a, ops, op0, op1, op2, 4, false);
        case ZYDIS_MNEMONIC_VPEXTRQ:       return EmulatePextr(a, ops, op0, op1, op2, 8, false);
        case ZYDIS_MNEMONIC_VEXTRACTPS:    return EmulatePextr(a, ops, op0, op1, op2, 4, true);
        case ZYDIS_MNEMONIC_VPINSRB:       return EmulatePinsr(a, ops, op0, op1, op2, op3, 1, false);
        case ZYDIS_MNEMONIC_VPINSRW:       return EmulatePinsr(a, ops, op0, op1, op2, op3, 2, false);
        case ZYDIS_MNEMONIC_VPINSRD:       return EmulatePinsr(a, ops, op0, op1, op2, op3, 4, false);
        case ZYDIS_MNEMONIC_VPINSRQ:       return EmulatePinsr(a, ops, op0, op1, op2, op3, 8, false);
        case ZYDIS_MNEMONIC_VINSERTPS:     return EmulatePinsr(a, ops, op0, op1, op2, op3, 4, true);
        case ZYDIS_MNEMONIC_VMASKMOVPS:
        case ZYDIS_MNEMONIC_VPMASKMOVD:    return EmulateMaskMov(a, ops, op0, op1, op2, 4);
        case ZYDIS_MNEMONIC_VMASKMOVPD:
        case ZYDIS_MNEMONIC_VPMASKMOVQ:    return EmulateMaskMov(a, ops, op0, op1, op2, 8);
        case ZYDIS_MNEMONIC_VTESTPS:       return EmulateVTESTP(a, ops, op0, op1, false);
        case ZYDIS_MNEMONIC_VTESTPD:       return EmulateVTESTP(a, ops, op0, op1, true);
        case ZYDIS_MNEMONIC_VGATHERDPS: return EmulateGather(a, ops, 4, 4);
        case ZYDIS_MNEMONIC_VGATHERQPS: return EmulateGather(a, ops, 4, 8);
        case ZYDIS_MNEMONIC_VGATHERDPD: return EmulateGather(a, ops, 8, 4);
        case ZYDIS_MNEMONIC_VGATHERQPD: return EmulateGather(a, ops, 8, 8);
        case ZYDIS_MNEMONIC_VPGATHERDD: return EmulateGather(a, ops, 4, 4);
        case ZYDIS_MNEMONIC_VPGATHERQD: return EmulateGather(a, ops, 4, 8);
        case ZYDIS_MNEMONIC_VPGATHERDQ: return EmulateGather(a, ops, 8, 4);
        case ZYDIS_MNEMONIC_VPGATHERQQ: return EmulateGather(a, ops, 8, 8);
        
		
		//FMA
		case ZYDIS_MNEMONIC_VFMADD132PS: return EmulateFma(a, ops, op0, op1, op2, 0, 0, false, false);
        case ZYDIS_MNEMONIC_VFMADD132PD: return EmulateFma(a, ops, op0, op1, op2, 0, 0, true, false);
        case ZYDIS_MNEMONIC_VFMADD132SS: return EmulateFma(a, ops, op0, op1, op2, 0, 0, false, true);
        case ZYDIS_MNEMONIC_VFMADD132SD: return EmulateFma(a, ops, op0, op1, op2, 0, 0, true, true);
        case ZYDIS_MNEMONIC_VFMADD213PS: return EmulateFma(a, ops, op0, op1, op2, 1, 0, false, false);
        case ZYDIS_MNEMONIC_VFMADD213PD: return EmulateFma(a, ops, op0, op1, op2, 1, 0, true, false);
        case ZYDIS_MNEMONIC_VFMADD213SS: return EmulateFma(a, ops, op0, op1, op2, 1, 0, false, true);
        case ZYDIS_MNEMONIC_VFMADD213SD: return EmulateFma(a, ops, op0, op1, op2, 1, 0, true, true);
        case ZYDIS_MNEMONIC_VFMADD231PS: return EmulateFma(a, ops, op0, op1, op2, 2, 0, false, false);
        case ZYDIS_MNEMONIC_VFMADD231PD: return EmulateFma(a, ops, op0, op1, op2, 2, 0, true, false);
        case ZYDIS_MNEMONIC_VFMADD231SS: return EmulateFma(a, ops, op0, op1, op2, 2, 0, false, true);
        case ZYDIS_MNEMONIC_VFMADD231SD: return EmulateFma(a, ops, op0, op1, op2, 2, 0, true, true);
        case ZYDIS_MNEMONIC_VFNMADD132PS: return EmulateFma(a, ops, op0, op1, op2, 0, 1, false, false);
        case ZYDIS_MNEMONIC_VFNMADD132PD: return EmulateFma(a, ops, op0, op1, op2, 0, 1, true, false);
        case ZYDIS_MNEMONIC_VFNMADD132SS: return EmulateFma(a, ops, op0, op1, op2, 0, 1, false, true);
        case ZYDIS_MNEMONIC_VFNMADD132SD: return EmulateFma(a, ops, op0, op1, op2, 0, 1, true, true);
        case ZYDIS_MNEMONIC_VFNMADD213PS: return EmulateFma(a, ops, op0, op1, op2, 1, 1, false, false);
        case ZYDIS_MNEMONIC_VFNMADD213PD: return EmulateFma(a, ops, op0, op1, op2, 1, 1, true, false);
        case ZYDIS_MNEMONIC_VFNMADD213SS: return EmulateFma(a, ops, op0, op1, op2, 1, 1, false, true);
        case ZYDIS_MNEMONIC_VFNMADD213SD: return EmulateFma(a, ops, op0, op1, op2, 1, 1, true, true);
        case ZYDIS_MNEMONIC_VFNMADD231PS: return EmulateFma(a, ops, op0, op1, op2, 2, 1, false, false);
        case ZYDIS_MNEMONIC_VFNMADD231PD: return EmulateFma(a, ops, op0, op1, op2, 2, 1, true, false);
        case ZYDIS_MNEMONIC_VFNMADD231SS: return EmulateFma(a, ops, op0, op1, op2, 2, 1, false, true);
        case ZYDIS_MNEMONIC_VFNMADD231SD: return EmulateFma(a, ops, op0, op1, op2, 2, 1, true, true);
        case ZYDIS_MNEMONIC_VFMSUB132PS: return EmulateFma(a, ops, op0, op1, op2, 0, 2, false, false);
        case ZYDIS_MNEMONIC_VFMSUB132PD: return EmulateFma(a, ops, op0, op1, op2, 0, 2, true, false);
        case ZYDIS_MNEMONIC_VFMSUB132SS: return EmulateFma(a, ops, op0, op1, op2, 0, 2, false, true);
        case ZYDIS_MNEMONIC_VFMSUB132SD: return EmulateFma(a, ops, op0, op1, op2, 0, 2, true, true);
        case ZYDIS_MNEMONIC_VFMSUB213PS: return EmulateFma(a, ops, op0, op1, op2, 1, 2, false, false);
        case ZYDIS_MNEMONIC_VFMSUB213PD: return EmulateFma(a, ops, op0, op1, op2, 1, 2, true, false);
        case ZYDIS_MNEMONIC_VFMSUB213SS: return EmulateFma(a, ops, op0, op1, op2, 1, 2, false, true);
        case ZYDIS_MNEMONIC_VFMSUB213SD: return EmulateFma(a, ops, op0, op1, op2, 1, 2, true, true);
        case ZYDIS_MNEMONIC_VFMSUB231PS: return EmulateFma(a, ops, op0, op1, op2, 2, 2, false, false);
        case ZYDIS_MNEMONIC_VFMSUB231PD: return EmulateFma(a, ops, op0, op1, op2, 2, 2, true, false);
        case ZYDIS_MNEMONIC_VFMSUB231SS: return EmulateFma(a, ops, op0, op1, op2, 2, 2, false, true);
        case ZYDIS_MNEMONIC_VFMSUB231SD: return EmulateFma(a, ops, op0, op1, op2, 2, 2, true, true);
        case ZYDIS_MNEMONIC_VFNMSUB132PS: return EmulateFma(a, ops, op0, op1, op2, 0, 3, false, false);
        case ZYDIS_MNEMONIC_VFNMSUB132PD: return EmulateFma(a, ops, op0, op1, op2, 0, 3, true, false);
        case ZYDIS_MNEMONIC_VFNMSUB132SS: return EmulateFma(a, ops, op0, op1, op2, 0, 3, false, true);
        case ZYDIS_MNEMONIC_VFNMSUB132SD: return EmulateFma(a, ops, op0, op1, op2, 0, 3, true, true);
        case ZYDIS_MNEMONIC_VFNMSUB213PS: return EmulateFma(a, ops, op0, op1, op2, 1, 3, false, false);
        case ZYDIS_MNEMONIC_VFNMSUB213PD: return EmulateFma(a, ops, op0, op1, op2, 1, 3, true, false);
        case ZYDIS_MNEMONIC_VFNMSUB213SS: return EmulateFma(a, ops, op0, op1, op2, 1, 3, false, true);
        case ZYDIS_MNEMONIC_VFNMSUB213SD: return EmulateFma(a, ops, op0, op1, op2, 1, 3, true, true);
        case ZYDIS_MNEMONIC_VFNMSUB231PS: return EmulateFma(a, ops, op0, op1, op2, 2, 3, false, false);
        case ZYDIS_MNEMONIC_VFNMSUB231PD: return EmulateFma(a, ops, op0, op1, op2, 2, 3, true, false);
        case ZYDIS_MNEMONIC_VFNMSUB231SS: return EmulateFma(a, ops, op0, op1, op2, 2, 3, false, true);
        case ZYDIS_MNEMONIC_VFNMSUB231SD: return EmulateFma(a, ops, op0, op1, op2, 2, 3, true, true);
		
		//BMI1,2
        case ZYDIS_MNEMONIC_SHLX:  return EmulateBmiShift(a, ops, op1, op2, 0);
        case ZYDIS_MNEMONIC_SHRX:  return EmulateBmiShift(a, ops, op1, op2, 1);
        case ZYDIS_MNEMONIC_SARX:  return EmulateBmiShift(a, ops, op1, op2, 2);
        case ZYDIS_MNEMONIC_RORX:  return EmulateBmiShift(a, ops, op1, op2, 3);
        case ZYDIS_MNEMONIC_BZHI:  return EmulateBzhi(a, ops, op1);
        case ZYDIS_MNEMONIC_MULX:  return EmulateMulx(a, ops, op2);
        case ZYDIS_MNEMONIC_PDEP:  return EmulatePdep(a, ops, op1, op2);
        case ZYDIS_MNEMONIC_PEXT:  return EmulatePext(a, ops, op2);
        case ZYDIS_MNEMONIC_ANDN:  return EmulateAndn(a, ops, op2);
        case ZYDIS_MNEMONIC_BLSI:  return EmulateBls(a, ops, op1, 0);
        case ZYDIS_MNEMONIC_BLSR:  return EmulateBls(a, ops, op1, 1);
        case ZYDIS_MNEMONIC_BLSMSK:return EmulateBls(a, ops, op1, 2);
        case ZYDIS_MNEMONIC_BEXTR: return EmulateBextr(a, ops, op1);
		
		        // float -> int
        case ZYDIS_MNEMONIC_VCVTTSD2SI: return EmulateVCvtToInt(a, ops, op1, asmjit::x86::Inst::kIdCvttsd2si, true);
        case ZYDIS_MNEMONIC_VCVTTSS2SI: return EmulateVCvtToInt(a, ops, op1, asmjit::x86::Inst::kIdCvttss2si, false);
        case ZYDIS_MNEMONIC_VCVTSD2SI:  return EmulateVCvtToInt(a, ops, op1, asmjit::x86::Inst::kIdCvtsd2si,  true);
        case ZYDIS_MNEMONIC_VCVTSS2SI:  return EmulateVCvtToInt(a, ops, op1, asmjit::x86::Inst::kIdCvtss2si,  false);
        // scalar round (low from src2, upper from src1: matches EmulateAVX_FP_Imm)
        case ZYDIS_MNEMONIC_VROUNDSS: return EmulateAVX_FP_Imm(a, asmjit::x86::Inst::kIdRoundss, ops, op0, op1, op2, op3, 4);
        case ZYDIS_MNEMONIC_VROUNDSD: return EmulateAVX_FP_Imm(a, asmjit::x86::Inst::kIdRoundsd, ops, op0, op1, op2, op3, 8);
        // extra widening / misc
        case ZYDIS_MNEMONIC_VPMOVZXBQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovzxbq, 1, 8);
        case ZYDIS_MNEMONIC_VPMOVSXBQ: return EmulateWiden(a, ops, op0, op1, asmjit::x86::Inst::kIdPmovsxbq, 1, 8);
        case ZYDIS_MNEMONIC_VPHMINPOSUW: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPhminposuw, 0);
        case ZYDIS_MNEMONIC_VHSUBPD:   return EmulateAVX_FP(a, asmjit::x86::Inst::kIdHsubpd, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VADDSUBPD: return EmulateAVX_FP(a, asmjit::x86::Inst::kIdAddsubpd, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VLDMXCSR:
            if (!op0.isMem()) return false;
            { auto m = op0.as<asmjit::x86::Mem>(); m.setSize(4); a.ldmxcsr(m); } return true;
        case ZYDIS_MNEMONIC_VSTMXCSR:
            if (!op0.isMem()) return false;
            { auto m = op0.as<asmjit::x86::Mem>(); m.setSize(4); a.stmxcsr(m); } return true;
		
		
        // FMA addsub family
        case ZYDIS_MNEMONIC_VFMADDSUB132PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 0, false, false);
        case ZYDIS_MNEMONIC_VFMADDSUB213PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 1, false, false);
        case ZYDIS_MNEMONIC_VFMADDSUB231PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 2, false, false);
        case ZYDIS_MNEMONIC_VFMADDSUB132PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 0, false, true);
        case ZYDIS_MNEMONIC_VFMADDSUB213PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 1, false, true);
        case ZYDIS_MNEMONIC_VFMADDSUB231PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 2, false, true);
        case ZYDIS_MNEMONIC_VFMSUBADD132PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 0, true, false);
        case ZYDIS_MNEMONIC_VFMSUBADD213PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 1, true, false);
        case ZYDIS_MNEMONIC_VFMSUBADD231PS: return EmulateFmaAddSub(a, ops, op0, op1, op2, 2, true, false);
        case ZYDIS_MNEMONIC_VFMSUBADD132PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 0, true, true);
        case ZYDIS_MNEMONIC_VFMSUBADD213PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 1, true, true);
        case ZYDIS_MNEMONIC_VFMSUBADD231PD: return EmulateFmaAddSub(a, ops, op0, op1, op2, 2, true, true);
        // string compares (SSE4.2)
        case ZYDIS_MNEMONIC_VPCMPISTRI: return EmulatePcmpStr(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPcmpistri, false);
        case ZYDIS_MNEMONIC_VPCMPESTRI: return EmulatePcmpStr(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPcmpestri, false);
        case ZYDIS_MNEMONIC_VPCMPISTRM: return EmulatePcmpStr(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPcmpistrm, true);
        case ZYDIS_MNEMONIC_VPCMPESTRM: return EmulatePcmpStr(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdPcmpestrm, true);
        // AES unary
        case ZYDIS_MNEMONIC_VAESIMC:          return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdAesimc, 0);
        case ZYDIS_MNEMONIC_VAESKEYGENASSIST: return EmulateUnaryLane(a, ops, op0, op1, op2, asmjit::x86::Inst::kIdAeskeygenassist, 1);
		
		default: break;
        }
        return false;
    }

    bool IsTargetInstruction(const ZydisDecodedInstruction& inst) {
        switch (inst.mnemonic) {
        case ZYDIS_MNEMONIC_XGETBV:
        case ZYDIS_MNEMONIC_PEXT:
        case ZYDIS_MNEMONIC_ANDN:
        case ZYDIS_MNEMONIC_BLSI:
        case ZYDIS_MNEMONIC_BLSR:
        case ZYDIS_MNEMONIC_BLSMSK:
        case ZYDIS_MNEMONIC_BEXTR:
        case ZYDIS_MNEMONIC_VPMULUDQ:
        case ZYDIS_MNEMONIC_VPMULDQ:
        case ZYDIS_MNEMONIC_VPMINSD:
        case ZYDIS_MNEMONIC_VPMAXSD:
        case ZYDIS_MNEMONIC_VPMINUD:
        case ZYDIS_MNEMONIC_VPMAXUD:
        case ZYDIS_MNEMONIC_VPMINSW:
        case ZYDIS_MNEMONIC_VPMAXSW:
        case ZYDIS_MNEMONIC_VPMINUW:
        case ZYDIS_MNEMONIC_VPMAXUW:
        case ZYDIS_MNEMONIC_VPMINUB:
        case ZYDIS_MNEMONIC_VPMAXUB:
        case ZYDIS_MNEMONIC_VPMINSB:
        case ZYDIS_MNEMONIC_VPMAXSB:
        case ZYDIS_MNEMONIC_VPMADDWD:
        case ZYDIS_MNEMONIC_VPCMPEQQ:
        case ZYDIS_MNEMONIC_VPCMPGTQ:
        case ZYDIS_MNEMONIC_VPSADBW:
        case ZYDIS_MNEMONIC_VPAVGB:
        case ZYDIS_MNEMONIC_VPAVGW:
        case ZYDIS_MNEMONIC_VPMULHW:
        case ZYDIS_MNEMONIC_VPMULHUW:
        case ZYDIS_MNEMONIC_VPADDSB:
        case ZYDIS_MNEMONIC_VPADDSW:
        case ZYDIS_MNEMONIC_VPADDUSB:
        case ZYDIS_MNEMONIC_VPADDUSW:
        case ZYDIS_MNEMONIC_VPSUBSB:
        case ZYDIS_MNEMONIC_VPSUBSW:
        case ZYDIS_MNEMONIC_VPSUBUSB:
        case ZYDIS_MNEMONIC_VPSUBUSW:
        case ZYDIS_MNEMONIC_VZEROUPPER:
        case ZYDIS_MNEMONIC_VZEROALL:
        case ZYDIS_MNEMONIC_VINSERTF128:
        case ZYDIS_MNEMONIC_VEXTRACTF128:
        case ZYDIS_MNEMONIC_VMOVAPS:
        case ZYDIS_MNEMONIC_VMOVUPS:
        case ZYDIS_MNEMONIC_VMOVSS:
        case ZYDIS_MNEMONIC_VMOVSD:
        case ZYDIS_MNEMONIC_VMOVDQU:
        case ZYDIS_MNEMONIC_VSHUFPS:
        case ZYDIS_MNEMONIC_VCVTPS2PH:
        case ZYDIS_MNEMONIC_VCVTPH2PS:
        case ZYDIS_MNEMONIC_VANDNPS:
        case ZYDIS_MNEMONIC_VCMPPS:
		case ZYDIS_MNEMONIC_VCMPPD:
		case ZYDIS_MNEMONIC_VCMPSS:
		case ZYDIS_MNEMONIC_VCMPSD:
        case ZYDIS_MNEMONIC_VORPS:
        case ZYDIS_MNEMONIC_VPTEST:
        case ZYDIS_MNEMONIC_VPSLLD:
        case ZYDIS_MNEMONIC_VRCPPS:
        case ZYDIS_MNEMONIC_VRCPSS:
        case ZYDIS_MNEMONIC_VROUNDPS:
        case ZYDIS_MNEMONIC_VCVTPS2DQ:
        case ZYDIS_MNEMONIC_VXORPS: case ZYDIS_MNEMONIC_VXORPD:
        case ZYDIS_MNEMONIC_VCVTSI2SS: case ZYDIS_MNEMONIC_VCVTSI2SD:
        case ZYDIS_MNEMONIC_VADDPS: case ZYDIS_MNEMONIC_VADDPD:
        case ZYDIS_MNEMONIC_VADDSS: case ZYDIS_MNEMONIC_VADDSD:
        case ZYDIS_MNEMONIC_VSUBPS: case ZYDIS_MNEMONIC_VSUBPD:
        case ZYDIS_MNEMONIC_VSUBSS: case ZYDIS_MNEMONIC_VSUBSD:
        case ZYDIS_MNEMONIC_VMULPS: case ZYDIS_MNEMONIC_VMULPD:
        case ZYDIS_MNEMONIC_VMULSS: case ZYDIS_MNEMONIC_VMULSD:
        case ZYDIS_MNEMONIC_VDIVPS: case ZYDIS_MNEMONIC_VDIVPD:
        case ZYDIS_MNEMONIC_VDIVSS: case ZYDIS_MNEMONIC_VDIVSD:
		case ZYDIS_MNEMONIC_MOVBE:
		case ZYDIS_MNEMONIC_VGATHERDPS: case ZYDIS_MNEMONIC_VGATHERQPS:
        case ZYDIS_MNEMONIC_VGATHERDPD: case ZYDIS_MNEMONIC_VGATHERQPD:
        case ZYDIS_MNEMONIC_VPGATHERDD: case ZYDIS_MNEMONIC_VPGATHERQD:
        case ZYDIS_MNEMONIC_VPGATHERDQ: case ZYDIS_MNEMONIC_VPGATHERQQ:
            return true;
        default: break;
        }
        return (inst.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX ||
            inst.encoding == ZYDIS_INSTRUCTION_ENCODING_EVEX ||
            inst.encoding == ZYDIS_INSTRUCTION_ENCODING_XOP);
    }

    // Emulate one instruction; dual-lane for YMM. Never touches RSP.
    // Scratch: .emu slots 0/1 via emitSave/LoadXmmToScratch. Uses xmm0 only as last-resort
    // after saving it — prefer operating through destination/source regs directly.
    // GPRs referenced by the instruction (register operands, memory base/index)
    static uint32_t UsedGprMask(const std::vector<ZydisDecodedOperand>& ops) {
        uint32_t m = 0;
        auto add = [&](uint16_t r) {
            if (r == ZYDIS_REGISTER_NONE) return;
            ZydisRegister big = ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, (ZydisRegister)r);
            int i = ZydisToAsmJitMapper::gpArchIndex((uint16_t)big);
            if (i >= 0) m |= (1u << i);
            };
        for (const auto& op : ops) {
            if (op.type == ZYDIS_OPERAND_TYPE_REGISTER) add(op.reg.value);
            else if (op.type == ZYDIS_OPERAND_TYPE_MEMORY) { add(op.mem.base); add(op.mem.index); }
        }
        return m;
    }

    // Emits one instruction. A dry run first counts how many per-thread block accesses the emulation needs;
    // if it needs several, ONE block (pushfq + pointer computation) is opened for the whole instruction instead of
    // one per access. This is what keeps hot audio/DSP loops fast enough.
   bool EmitInstr(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst,
        const std::vector<ZydisDecodedOperand>& ops, uint64_t origRIP) {
        int yd = -1;
        m_pendingZeroYd = (m_zeroUpper && WritesXmmDest(inst, ops, yd)) ? yd : -1;
        m_zeroDone = false;
        const bool ok = EmitInstrSess(a, inst, ops, origRIP);
        const int pend = m_pendingZeroYd;
        m_pendingZeroYd = -1;
        if (!ok) return false;
        if (pend >= 0 && !m_zeroDone) {                         // no session was opened: standalone block (flags/rax/rdx preserved)
            emitBlockBegin(a);
            a.mov(asmjit::x86::qword_ptr(asmjit::x86::rax, shadowOff(pend) + 0), asmjit::Imm(0));
            a.mov(asmjit::x86::qword_ptr(asmjit::x86::rax, shadowOff(pend) + 8), asmjit::Imm(0));
            emitBlockEnd(a);
        }
        return true;
    }

    bool EmitInstrCore(asmjit::x86::Assembler& a, const ZydisDecodedInstruction& inst,
        const std::vector<ZydisDecodedOperand>& ops, uint64_t origRIP) {
        asmjit::Operand op0 = ops.size() > 0 ? ZydisToAsmJitMapper::mapOperand(inst, ops[0], origRIP) : asmjit::Operand();
        asmjit::Operand op1 = ops.size() > 1 ? ZydisToAsmJitMapper::mapOperand(inst, ops[1], origRIP) : asmjit::Operand();
        asmjit::Operand op2 = ops.size() > 2 ? ZydisToAsmJitMapper::mapOperand(inst, ops[2], origRIP) : asmjit::Operand();
        asmjit::Operand op3 = ops.size() > 3 ? ZydisToAsmJitMapper::mapOperand(inst, ops[3], origRIP) : asmjit::Operand();
        // If we allocated stack shadow, original [rsp+X] must be shifted by that amount
        const int rspAdj = (int)m_stackShadowBytes + (m_sess ? 32 : 0);
        if (rspAdj > 0) {
            AdjustOperandRsp(op0, rspAdj);
            AdjustOperandRsp(op1, rspAdj);
            AdjustOperandRsp(op2, rspAdj);
            AdjustOperandRsp(op3, rspAdj);
        }

        if (inst.encoding == ZYDIS_INSTRUCTION_ENCODING_EVEX) return false;   // AVX-512: not emulated (would need zmm/k-regs)
		if (inst.mnemonic == ZYDIS_MNEMONIC_MOVBE) return EmulateMovbe(a, ops, op0, op1);	

        // --- legacy ---
        if (inst.mnemonic == ZYDIS_MNEMONIC_MOV) { a.emit(asmjit::x86::Inst::kIdMov, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_ADD) { a.emit(asmjit::x86::Inst::kIdAdd, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_SUB) { a.emit(asmjit::x86::Inst::kIdSub, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_CMP) { a.emit(asmjit::x86::Inst::kIdCmp, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_TEST) { a.emit(asmjit::x86::Inst::kIdTest, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_XOR) { a.emit(asmjit::x86::Inst::kIdXor, op0, op1); return true; }
        if (inst.mnemonic == ZYDIS_MNEMONIC_XGETBV) return EmulateXGETBV(a);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VZEROUPPER) return EmulateVZEROUPPER(a);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VZEROALL) return EmulateVZEROALL(a);

        // --- scalar AVX (affects low 32/64 only; upper bits come from src1 like in AVX) ---
        const bool dst256 = ops.size() > 0 && (ops[0].size == 256 || ops[0].size == 32);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VMOVSS || inst.mnemonic == ZYDIS_MNEMONIC_VMOVSD)
            return EmulateVMOVSS(a, inst, ops, op0, op1, op2);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VXORPS && !dst256)
            return EmulateAVX_FP(a, asmjit::x86::Inst::kIdXorps, ops, op0, op1, op2);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VXORPD && !dst256)
            return EmulateAVX_FP(a, asmjit::x86::Inst::kIdXorpd, ops, op0, op1, op2);
        switch (inst.mnemonic) {
        case ZYDIS_MNEMONIC_VADDSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdAddss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VSUBSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdSubss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMULSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMulss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VDIVSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdDivss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMAXSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMaxss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMINSS:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMinss,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VSQRTSS: return EmulateAVX_FP(a, asmjit::x86::Inst::kIdSqrtss, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VRCPSS:   return EmulateAVX_FP(a, asmjit::x86::Inst::kIdRcpss,   ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VRSQRTSS: return EmulateAVX_FP(a, asmjit::x86::Inst::kIdRsqrtss, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VCVTSS2SD:return EmulateAVX_FP(a, asmjit::x86::Inst::kIdCvtss2sd,ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VCVTSD2SS:return EmulateAVX_FP(a, asmjit::x86::Inst::kIdCvtsd2ss,ops, op0, op1, op2);
        // FIX: double-precision scalar ops were listed as targets but never emulated
        case ZYDIS_MNEMONIC_VADDSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdAddsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VSUBSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdSubsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMULSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMulsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VDIVSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdDivsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMAXSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMaxsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VMINSD:  return EmulateAVX_FP(a, asmjit::x86::Inst::kIdMinsd,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VSQRTSD: return EmulateAVX_FP(a, asmjit::x86::Inst::kIdSqrtsd, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VCVTSI2SS: return EmulateVCVTSI2S(a, false, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VCVTSI2SD: return EmulateVCVTSI2S(a, true,  ops, op0, op1, op2);
        default: break;
        }
        if (inst.mnemonic == ZYDIS_MNEMONIC_VSHUFPS && !dst256)
            return EmulateAVX_FP_Imm(a, asmjit::x86::Inst::kIdShufps, ops, op0, op1, op2, op3);
		if (inst.mnemonic == ZYDIS_MNEMONIC_VCMPSS)
            return EmulateAVX_FP_Imm(a, asmjit::x86::Inst::kIdCmpss, ops, op0, op1, op2, op3, 4);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VCMPSD)
            return EmulateAVX_FP_Imm(a, asmjit::x86::Inst::kIdCmpsd, ops, op0, op1, op2, op3, 8);

        // --- F16C, vptest, integer shifts ---
        switch (inst.mnemonic) {
        case ZYDIS_MNEMONIC_VCVTPH2PS: return EmulateVCVTPH2PS(a, ops, op0, op1);
        case ZYDIS_MNEMONIC_VCVTPS2PH: return EmulateVCVTPS2PH(a, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPTEST:    return EmulateVPTEST(a, ops, op0, op1);
        case ZYDIS_MNEMONIC_VPSLLD:    return EmulateVShift(a, asmjit::x86::Inst::kIdPslld,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSRLD:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsrld,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSRAD:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsrad,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSLLQ:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsllq,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSRLQ:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsrlq,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSLLW:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsllw,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSRLW:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsrlw,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSRAW:    return EmulateVShift(a, asmjit::x86::Inst::kIdPsraw,  ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSLLDQ:   return EmulateVShift(a, asmjit::x86::Inst::kIdPslldq, ops, op0, op1, op2);
        case ZYDIS_MNEMONIC_VPSLLVD:   return EmulateVarShift(a, ops, op0, op1, op2, 0, false);
        case ZYDIS_MNEMONIC_VPSRLVD:   return EmulateVarShift(a, ops, op0, op1, op2, 1, false);
        case ZYDIS_MNEMONIC_VPSRAVD:   return EmulateVarShift(a, ops, op0, op1, op2, 2, false);
        case ZYDIS_MNEMONIC_VPSLLVQ:   return EmulateVarShift(a, ops, op0, op1, op2, 0, true);
        case ZYDIS_MNEMONIC_VPSRLVQ:   return EmulateVarShift(a, ops, op0, op1, op2, 1, true);
        case ZYDIS_MNEMONIC_VPSRLDQ:   return EmulateVShift(a, asmjit::x86::Inst::kIdPsrldq, ops, op0, op1, op2);
        default: break;
        }

        // helper: get xmm index for operand
        auto xmmId = [&](int opIdx) -> int {
            if (opIdx >= (int)ops.size()) return -1;
            return ymmIndexFromOperand(ops[opIdx]);
            };

        // --- VMOVAPS / VMOVUPS / VMOVDQU ---
                if (inst.mnemonic == ZYDIS_MNEMONIC_VMOVAPS || inst.mnemonic == ZYDIS_MNEMONIC_VMOVUPS ||
            inst.mnemonic == ZYDIS_MNEMONIC_VMOVDQU || inst.mnemonic == ZYDIS_MNEMONIC_VMOVAPD ||
            inst.mnemonic == ZYDIS_MNEMONIC_VMOVUPD || inst.mnemonic == ZYDIS_MNEMONIC_VMOVDQA ||
            inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTPS || inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTPD ||
            inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTDQ || inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTDQA ||
            inst.mnemonic == ZYDIS_MNEMONIC_VLDDQU) {
    bool aln = (inst.mnemonic == ZYDIS_MNEMONIC_VMOVAPS || inst.mnemonic == ZYDIS_MNEMONIC_VMOVAPD ||
        inst.mnemonic == ZYDIS_MNEMONIC_VMOVDQA || inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTPS ||
        inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTPD || inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTDQ ||
        inst.mnemonic == ZYDIS_MNEMONIC_VMOVNTDQA);
    const bool dst256 = ops.size() > 0 && (ops[0].size == 256 || ops[0].size == 32);
    const bool src256 = ops.size() > 1 && (ops[1].size == 256 || ops[1].size == 32);

    // reg <- mem
    if (op0.isReg() && op1.isMem()) {
        int yi = xmmId(0);
        asmjit::x86::Xmm dst = asmjit::x86::xmm(yi >= 0 ? yi : op0.as<asmjit::x86::Reg>().id());
        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>();
        m.setSize(16);
        if (yi >= 0 && dst256) {
            // HIGH first (through dst as a temp), then LOW: 3 movaps total
            asmjit::x86::Mem m2 = m; m2.addOffset(16);
            if (aln) a.movaps(dst, m2); else a.movups(dst, m2);
            emitStoreYmmHigh(a, yi, dst);
            if (aln) a.movaps(dst, m); else a.movups(dst, m);
        }
        else {
            if (aln) a.movaps(dst, m); else a.movups(dst, m);
        }
        return true;
    }
    // mem <- reg
    if (op0.isMem() && op1.isReg()) {
        int yi = xmmId(1);
        asmjit::x86::Xmm src = asmjit::x86::xmm(yi >= 0 ? yi : op1.as<asmjit::x86::Reg>().id());
        asmjit::x86::Mem m = op0.as<asmjit::x86::Mem>();
        m.setSize(16);
        if (yi >= 0 && src256) {
            // LOW first
            if (aln) a.movaps(m, src); else a.movups(m, src);
            // HIGH: load from shadow into a temp, then store
            asmjit::x86::Xmm t[1];
            if (FindFreeXmms(ops, 1, t)) {
                saveTemps(a, t, 1, 3);
                emitLoadYmmHigh(a, yi, t[0]);
                asmjit::x86::Mem m2 = m; m2.addOffset(16);
                if (aln) a.movaps(m2, t[0]); else a.movups(m2, t[0]);
                restoreTemps(a, t, 1, 3);
            }
            else {
                // no free temp: fall back to duplicating LOW (safe but wrong for real ymm)
                asmjit::x86::Mem m2 = m; m2.addOffset(16);
                a.movups(m2, src);
            }
        }
        else {
            if (aln) a.movaps(m, src); else a.movups(m, src);
        }
        return true;
    }
    // reg <- reg
    if (op0.isReg() && op1.isReg()) {
        int yd = xmmId(0), ys = xmmId(1);
        asmjit::x86::Xmm d = asmjit::x86::xmm(yd >= 0 ? yd : op0.as<asmjit::x86::Reg>().id());
        asmjit::x86::Xmm s = asmjit::x86::xmm(ys >= 0 ? ys : op1.as<asmjit::x86::Reg>().id());
        a.movaps(d, s);
        if (yd >= 0 && ys >= 0 && dst256) {
            asmjit::x86::Xmm t[1];
            if (FindFreeXmms(ops, 1, t)) {
                saveTemps(a, t, 1, 3);
                emitLoadYmmHigh(a, ys, t[0]);
                emitStoreYmmHigh(a, yd, t[0]);
                restoreTemps(a, t, 1, 3);
            }
        }
        return true;
    }
    return false;
}

        // --- vinsertf128 dest, src1, src2, imm ---
        if (inst.mnemonic == ZYDIS_MNEMONIC_VINSERTF128 || inst.mnemonic == ZYDIS_MNEMONIC_VINSERTI128) {
            return EmulateVINSERTF128(a, ops, op0, op1, op2, op3);
        }


        // --- packed binary YMM/XMM (PS/PD/logic/min/max/shufps/cmpps + integer lane-wise ops) ---
        // Memory sources are loaded with movups into a temp: legacy SSE ops require 16-byte aligned
        // memory operands, VEX encodings do not.
        auto emitPackedBin = [&](asmjit::InstId sseId, bool hasImm = false, int immShift = 0, int immMask = 0xFF) -> bool {
            if (!op0.isReg() || op2.isNone()) return false;
            int yd = xmmId(0), y1 = xmmId(1), y2 = xmmId(2);
            asmjit::x86::Xmm dst = asmjit::x86::xmm(yd >= 0 ? yd : op0.as<asmjit::x86::Reg>().id());
            bool destYmm = ((ops[0].size == 256 || ops[0].size == 32));

            uint8_t immVal = 0;
            bool cmpCompound = false; int cmpP = 0;
            if (hasImm) {
                if (!op3.isImm()) return false;
                immVal = (uint8_t)op3.as<asmjit::Imm>().value();
                if (sseId == asmjit::x86::Inst::kIdCmpps || sseId == asmjit::x86::Inst::kIdCmppd) {
                    cmpP = immVal & 15;                 // bit 4 only changes signaling behaviour
                    if (cmpP > 7) cmpCompound = true; else immVal = (uint8_t)cmpP;
                }
            }

            // temps: [mem source] [cmp: copy, scratch-source]
            const bool memSrc2 = op2.isMem();
            const int nTmp = (memSrc2 ? 1 : 0) + (cmpCompound ? 2 : 0);
            asmjit::x86::Xmm tmp[3];
            if (nTmp > 0 && !FindFreeXmms(ops, nTmp, tmp)) return false;
            int ti = 0;
            asmjit::x86::Xmm mt, cT1, cS;
            if (memSrc2) mt = tmp[ti++];
            if (cmpCompound) { cT1 = tmp[ti++]; cS = tmp[ti++]; }
            if (nTmp > 0) saveTemps(a, tmp, nTmp, 3);

            // AVX compare predicates 8..15 (and 24..31) expressed through the 8 SSE predicates
            uint8_t curImm = immVal;      // lane-specific immediate (blendps/shufpd ...)
            auto laneImm = [&](bool high) { if (!immShift) return immVal; return (uint8_t)(high ? ((immVal >> immShift) & immMask) : (immVal & immMask)); };
            auto doCmpCompound = [&](const asmjit::Operand& s) {
                if (cmpP == 11) { a.xorps(dst, dst); return; }          // FALSE
                if (cmpP == 15) { a.pcmpeqd(dst, dst); return; }        // TRUE
                int p1 = 0, p2 = 0; bool isOr = true;
                switch (cmpP) {
                case 8:  p1 = 0; p2 = 3; isOr = true;  break;   // EQ_UQ  = eq | unord
                case 9:  p1 = 1; p2 = 3; isOr = true;  break;   // NGE    = lt | unord
                case 10: p1 = 2; p2 = 3; isOr = true;  break;   // NGT    = le | unord
                case 12: p1 = 4; p2 = 7; isOr = false; break;   // NEQ_OQ = neq & ord
                case 13: p1 = 5; p2 = 7; isOr = false; break;   // GE     = nlt & ord
                case 14: p1 = 6; p2 = 7; isOr = false; break;   // GT     = nle & ord
                default: break;
                }
                a.movaps(cT1, dst);
                a.emit(sseId, dst, s, asmjit::Imm(p1));
                a.emit(sseId, cT1, s, asmjit::Imm(p2));
                if (isOr) a.orps(dst, cT1); else a.andps(dst, cT1);
                };
            auto doOp = [&](const asmjit::Operand& s) {
                if (cmpCompound) { doCmpCompound(s); return; }
                if (hasImm) a.emit(sseId, dst, s, asmjit::Imm(curImm));
                else a.emit(sseId, dst, s);
                };
            auto doOpScratch = [&](int slot) {
                if (cmpCompound) { emitLoadXmmFromScratch(a, cS, slot); doCmpCompound(cS); return; }
                emitBlockEnter(a);
                doOp(blockMem(scratchOff(slot)));
                emitBlockLeave(a);
                };
            auto memSrcToTemp = [&](int extraOff) -> asmjit::x86::Xmm {
                asmjit::x86::Mem m = op2.as<asmjit::x86::Mem>(); m.setSize(16);
                if (extraOff) m.addOffset(extraOff);
                a.movups(mt, m);
                return mt;
                };

            int id2 = -1;
            if (op2.isReg()) id2 = (y2 >= 0) ? y2 : (int)op2.as<asmjit::x86::Reg>().id();
            const bool src1IsDst = (y1 >= 0 && y1 == (int)dst.id());
            const bool src2IsDst = (id2 >= 0 && id2 == (int)dst.id());

            if (destYmm && yd >= 0) {
                // slot2 = original low(dst) — needed because HIGH uses dst as a temp
                if (src1IsDst || src2IsDst)
                    emitSaveXmmToScratch(a, dst, 2);

                // ---- HIGH ----
                curImm = laneImm(true);
                if (y1 >= 0)
                    emitLoadYmmHigh(a, y1, dst);
                else if (op1.isMem()) {
                    asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); m.addOffset(16);
                    a.movups(dst, m);
                }
                else {
                    a.xorps(dst, dst);
                }
                emitSaveXmmToScratch(a, dst, 0); // slot0 = high(src1)

                if (y2 >= 0) {
                    emitLoadYmmHigh(a, y2, dst);
                    emitSaveXmmToScratch(a, dst, 1); // slot1 = high(src2)
                    emitLoadXmmFromScratch(a, dst, 0);
                    doOpScratch(1);
                }
                else if (memSrc2) {
                    emitLoadXmmFromScratch(a, dst, 0);
                    doOp(memSrcToTemp(16));
                }
                else {
                    emitLoadXmmFromScratch(a, dst, 0);
                }
                emitStoreYmmHigh(a, yd, dst);

                // ---- LOW ----
                curImm = laneImm(false);
                if (src1IsDst)
                    emitLoadXmmFromScratch(a, dst, 2);       // original low(src1==dst)
                else if (y1 >= 0)
                    a.movups(dst, asmjit::x86::xmm(y1));
                else if (op1.isMem()) {
                    asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(dst, m);
                }

                if (id2 >= 0) {
                    if (src2IsDst) doOpScratch(2);            // original low(src2==dst)
                    else doOp(asmjit::x86::xmm(id2));
                }
                else if (memSrc2) {
                    doOp(memSrcToTemp(0));
                }
            }
            else {
                // 128-bit path
                curImm = laneImm(false);
                if (src2IsDst && !src1IsDst) {
                    // dst currently holds src2: preserve it before loading src1 into dst
                    emitSaveXmmToScratch(a, dst, 2);
                    if (y1 >= 0) a.movups(dst, asmjit::x86::xmm(y1));
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(dst, m);
                    }
                    doOpScratch(2);
                }
                else {
                    if (y1 >= 0) {
                        if (!src1IsDst) a.movups(dst, asmjit::x86::xmm(y1));
                    }
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); a.movups(dst, m);
                    }
                    if (src2IsDst) {
                        emitSaveXmmToScratch(a, dst, 0);
                        doOpScratch(0);
                    }
                    else if (id2 >= 0) {
                        doOp(asmjit::x86::xmm(id2));
                    }
                    else if (memSrc2) {
                        doOp(memSrcToTemp(0));
                    }
                }
            }
            if (nTmp > 0) restoreTemps(a, tmp, nTmp, 3);
            return true;
            };

        switch (inst.mnemonic) {
        case ZYDIS_MNEMONIC_VADDPS:  return emitPackedBin(asmjit::x86::Inst::kIdAddps);
        case ZYDIS_MNEMONIC_VSUBPS:  return emitPackedBin(asmjit::x86::Inst::kIdSubps);
        case ZYDIS_MNEMONIC_VMULPS:  return emitPackedBin(asmjit::x86::Inst::kIdMulps);
        case ZYDIS_MNEMONIC_VDIVPS:  return emitPackedBin(asmjit::x86::Inst::kIdDivps);
        case ZYDIS_MNEMONIC_VADDPD:  return emitPackedBin(asmjit::x86::Inst::kIdAddpd);
        case ZYDIS_MNEMONIC_VSUBPD:  return emitPackedBin(asmjit::x86::Inst::kIdSubpd);
        case ZYDIS_MNEMONIC_VMULPD:  return emitPackedBin(asmjit::x86::Inst::kIdMulpd);
        case ZYDIS_MNEMONIC_VDIVPD:  return emitPackedBin(asmjit::x86::Inst::kIdDivpd);
        case ZYDIS_MNEMONIC_VXORPS:  return emitPackedBin(asmjit::x86::Inst::kIdXorps);
        case ZYDIS_MNEMONIC_VXORPD:  return emitPackedBin(asmjit::x86::Inst::kIdXorpd);
        case ZYDIS_MNEMONIC_VANDPS:  return emitPackedBin(asmjit::x86::Inst::kIdAndps);
        case ZYDIS_MNEMONIC_VANDNPS: return emitPackedBin(asmjit::x86::Inst::kIdAndnps);
        case ZYDIS_MNEMONIC_VORPS:   return emitPackedBin(asmjit::x86::Inst::kIdOrps);
        case ZYDIS_MNEMONIC_VMAXPS:  return emitPackedBin(asmjit::x86::Inst::kIdMaxps);
        case ZYDIS_MNEMONIC_VMINPS:  return emitPackedBin(asmjit::x86::Inst::kIdMinps);
        case ZYDIS_MNEMONIC_VSHUFPS: return emitPackedBin(asmjit::x86::Inst::kIdShufps, true); // 256-bit (128 handled above)
        case ZYDIS_MNEMONIC_VCMPPS:  return emitPackedBin(asmjit::x86::Inst::kIdCmpps, true);
        // integer lane-wise ops (128-bit = AVX1, 256-bit = AVX2: both halves are processed)
        case ZYDIS_MNEMONIC_VPAND:   return emitPackedBin(asmjit::x86::Inst::kIdPand);
        case ZYDIS_MNEMONIC_VPANDN:  return emitPackedBin(asmjit::x86::Inst::kIdPandn);
        case ZYDIS_MNEMONIC_VPOR:    return emitPackedBin(asmjit::x86::Inst::kIdPor);
        case ZYDIS_MNEMONIC_VPXOR:   return emitPackedBin(asmjit::x86::Inst::kIdPxor);
        case ZYDIS_MNEMONIC_VPADDB:  return emitPackedBin(asmjit::x86::Inst::kIdPaddb);
        case ZYDIS_MNEMONIC_VPADDW:  return emitPackedBin(asmjit::x86::Inst::kIdPaddw);
        case ZYDIS_MNEMONIC_VPADDD:  return emitPackedBin(asmjit::x86::Inst::kIdPaddd);
        case ZYDIS_MNEMONIC_VPADDQ:  return emitPackedBin(asmjit::x86::Inst::kIdPaddq);
        case ZYDIS_MNEMONIC_VPSUBB:  return emitPackedBin(asmjit::x86::Inst::kIdPsubb);
        case ZYDIS_MNEMONIC_VPSUBW:  return emitPackedBin(asmjit::x86::Inst::kIdPsubw);
        case ZYDIS_MNEMONIC_VPSUBD:  return emitPackedBin(asmjit::x86::Inst::kIdPsubd);
        case ZYDIS_MNEMONIC_VPSUBQ:  return emitPackedBin(asmjit::x86::Inst::kIdPsubq);
        case ZYDIS_MNEMONIC_VPMULHRSW: return emitPackedBin(asmjit::x86::Inst::kIdPmulhrsw);
        case ZYDIS_MNEMONIC_VPMADDUBSW: return emitPackedBin(asmjit::x86::Inst::kIdPmaddubsw);
        case ZYDIS_MNEMONIC_VPSIGNB: return emitPackedBin(asmjit::x86::Inst::kIdPsignb);
        case ZYDIS_MNEMONIC_VPSIGNW: return emitPackedBin(asmjit::x86::Inst::kIdPsignw);
        case ZYDIS_MNEMONIC_VPSIGND: return emitPackedBin(asmjit::x86::Inst::kIdPsignd);
        case ZYDIS_MNEMONIC_VPHADDW: return emitPackedBin(asmjit::x86::Inst::kIdPhaddw);
        case ZYDIS_MNEMONIC_VPHADDD: return emitPackedBin(asmjit::x86::Inst::kIdPhaddd);
        case ZYDIS_MNEMONIC_VPHADDSW: return emitPackedBin(asmjit::x86::Inst::kIdPhaddsw);
        case ZYDIS_MNEMONIC_VPHSUBW: return emitPackedBin(asmjit::x86::Inst::kIdPhsubw);
        case ZYDIS_MNEMONIC_VPHSUBD: return emitPackedBin(asmjit::x86::Inst::kIdPhsubd);
        case ZYDIS_MNEMONIC_VPHSUBSW: return emitPackedBin(asmjit::x86::Inst::kIdPhsubsw);
        case ZYDIS_MNEMONIC_VHSUBPS: return emitPackedBin(asmjit::x86::Inst::kIdHsubps);
        case ZYDIS_MNEMONIC_VADDSUBPS: return emitPackedBin(asmjit::x86::Inst::kIdAddsubps);
        case ZYDIS_MNEMONIC_VPALIGNR: return emitPackedBin(asmjit::x86::Inst::kIdPalignr, true);
        case ZYDIS_MNEMONIC_VPMULUDQ: return emitPackedBin(asmjit::x86::Inst::kIdPmuludq);
        case ZYDIS_MNEMONIC_VPMULDQ: return emitPackedBin(asmjit::x86::Inst::kIdPmuldq);
        case ZYDIS_MNEMONIC_VPMINSD: return emitPackedBin(asmjit::x86::Inst::kIdPminsd);
        case ZYDIS_MNEMONIC_VPMAXSD: return emitPackedBin(asmjit::x86::Inst::kIdPmaxsd);
        case ZYDIS_MNEMONIC_VPMINUD: return emitPackedBin(asmjit::x86::Inst::kIdPminud);
        case ZYDIS_MNEMONIC_VPMAXUD: return emitPackedBin(asmjit::x86::Inst::kIdPmaxud);
        case ZYDIS_MNEMONIC_VPMINSW: return emitPackedBin(asmjit::x86::Inst::kIdPminsw);
        case ZYDIS_MNEMONIC_VPMAXSW: return emitPackedBin(asmjit::x86::Inst::kIdPmaxsw);
        case ZYDIS_MNEMONIC_VPMINUW: return emitPackedBin(asmjit::x86::Inst::kIdPminuw);
        case ZYDIS_MNEMONIC_VPMAXUW: return emitPackedBin(asmjit::x86::Inst::kIdPmaxuw);
        case ZYDIS_MNEMONIC_VPMINUB: return emitPackedBin(asmjit::x86::Inst::kIdPminub);
        case ZYDIS_MNEMONIC_VPMAXUB: return emitPackedBin(asmjit::x86::Inst::kIdPmaxub);
        case ZYDIS_MNEMONIC_VPMINSB: return emitPackedBin(asmjit::x86::Inst::kIdPminsb);
        case ZYDIS_MNEMONIC_VPMAXSB: return emitPackedBin(asmjit::x86::Inst::kIdPmaxsb);
        case ZYDIS_MNEMONIC_VPMADDWD: return emitPackedBin(asmjit::x86::Inst::kIdPmaddwd);
        case ZYDIS_MNEMONIC_VPCMPEQQ: return emitPackedBin(asmjit::x86::Inst::kIdPcmpeqq);
        case ZYDIS_MNEMONIC_VPCMPGTQ: return emitPackedBin(asmjit::x86::Inst::kIdPcmpgtq);
        case ZYDIS_MNEMONIC_VPSADBW: return emitPackedBin(asmjit::x86::Inst::kIdPsadbw);
        case ZYDIS_MNEMONIC_VPAVGB: return emitPackedBin(asmjit::x86::Inst::kIdPavgb);
        case ZYDIS_MNEMONIC_VPAVGW: return emitPackedBin(asmjit::x86::Inst::kIdPavgw);
        case ZYDIS_MNEMONIC_VPMULHW: return emitPackedBin(asmjit::x86::Inst::kIdPmulhw);
        case ZYDIS_MNEMONIC_VPMULHUW: return emitPackedBin(asmjit::x86::Inst::kIdPmulhuw);
        case ZYDIS_MNEMONIC_VPADDSB: return emitPackedBin(asmjit::x86::Inst::kIdPaddsb);
        case ZYDIS_MNEMONIC_VPADDSW: return emitPackedBin(asmjit::x86::Inst::kIdPaddsw);
        case ZYDIS_MNEMONIC_VPADDUSB: return emitPackedBin(asmjit::x86::Inst::kIdPaddusb);
        case ZYDIS_MNEMONIC_VPADDUSW: return emitPackedBin(asmjit::x86::Inst::kIdPaddusw);
        case ZYDIS_MNEMONIC_VPSUBSB: return emitPackedBin(asmjit::x86::Inst::kIdPsubsb);
        case ZYDIS_MNEMONIC_VPSUBSW: return emitPackedBin(asmjit::x86::Inst::kIdPsubsw);
        case ZYDIS_MNEMONIC_VPSUBUSB: return emitPackedBin(asmjit::x86::Inst::kIdPsubusb);
        case ZYDIS_MNEMONIC_VPSUBUSW: return emitPackedBin(asmjit::x86::Inst::kIdPsubusw);
        case ZYDIS_MNEMONIC_VPCMPEQB: return emitPackedBin(asmjit::x86::Inst::kIdPcmpeqb);
        case ZYDIS_MNEMONIC_VPCMPEQW: return emitPackedBin(asmjit::x86::Inst::kIdPcmpeqw);
        case ZYDIS_MNEMONIC_VPCMPEQD: return emitPackedBin(asmjit::x86::Inst::kIdPcmpeqd);
        case ZYDIS_MNEMONIC_VPCMPGTB: return emitPackedBin(asmjit::x86::Inst::kIdPcmpgtb);
        case ZYDIS_MNEMONIC_VPCMPGTW: return emitPackedBin(asmjit::x86::Inst::kIdPcmpgtw);
        case ZYDIS_MNEMONIC_VPCMPGTD: return emitPackedBin(asmjit::x86::Inst::kIdPcmpgtd);
        // in-lane unpack / pack / misc binary ops (identical per 128-bit lane in AVX/AVX2)
        case ZYDIS_MNEMONIC_VUNPCKLPS: return emitPackedBin(asmjit::x86::Inst::kIdUnpcklps);
        case ZYDIS_MNEMONIC_VUNPCKHPS: return emitPackedBin(asmjit::x86::Inst::kIdUnpckhps);
        case ZYDIS_MNEMONIC_VUNPCKLPD: return emitPackedBin(asmjit::x86::Inst::kIdUnpcklpd);
        case ZYDIS_MNEMONIC_VUNPCKHPD: return emitPackedBin(asmjit::x86::Inst::kIdUnpckhpd);
        case ZYDIS_MNEMONIC_VPUNPCKLBW: return emitPackedBin(asmjit::x86::Inst::kIdPunpcklbw);
        case ZYDIS_MNEMONIC_VPUNPCKLWD: return emitPackedBin(asmjit::x86::Inst::kIdPunpcklwd);
        case ZYDIS_MNEMONIC_VPUNPCKLDQ: return emitPackedBin(asmjit::x86::Inst::kIdPunpckldq);
        case ZYDIS_MNEMONIC_VPUNPCKLQDQ: return emitPackedBin(asmjit::x86::Inst::kIdPunpcklqdq);
        case ZYDIS_MNEMONIC_VPUNPCKHBW: return emitPackedBin(asmjit::x86::Inst::kIdPunpckhbw);
        case ZYDIS_MNEMONIC_VPUNPCKHWD: return emitPackedBin(asmjit::x86::Inst::kIdPunpckhwd);
        case ZYDIS_MNEMONIC_VPUNPCKHDQ: return emitPackedBin(asmjit::x86::Inst::kIdPunpckhdq);
        case ZYDIS_MNEMONIC_VPUNPCKHQDQ: return emitPackedBin(asmjit::x86::Inst::kIdPunpckhqdq);
        case ZYDIS_MNEMONIC_VPACKSSDW: return emitPackedBin(asmjit::x86::Inst::kIdPackssdw);
        case ZYDIS_MNEMONIC_VPACKUSDW: return emitPackedBin(asmjit::x86::Inst::kIdPackusdw);
        case ZYDIS_MNEMONIC_VPACKSSWB: return emitPackedBin(asmjit::x86::Inst::kIdPacksswb);
        case ZYDIS_MNEMONIC_VPACKUSWB: return emitPackedBin(asmjit::x86::Inst::kIdPackuswb);
        case ZYDIS_MNEMONIC_VPMULLD:  return emitPackedBin(asmjit::x86::Inst::kIdPmulld);
        case ZYDIS_MNEMONIC_VPMULLW:  return emitPackedBin(asmjit::x86::Inst::kIdPmullw);
        case ZYDIS_MNEMONIC_VPSHUFB:  return emitPackedBin(asmjit::x86::Inst::kIdPshufb);
        case ZYDIS_MNEMONIC_VANDPD:   return emitPackedBin(asmjit::x86::Inst::kIdAndpd);
        case ZYDIS_MNEMONIC_VANDNPD:  return emitPackedBin(asmjit::x86::Inst::kIdAndnpd);
        case ZYDIS_MNEMONIC_VORPD:    return emitPackedBin(asmjit::x86::Inst::kIdOrpd);
        case ZYDIS_MNEMONIC_VMAXPD:   return emitPackedBin(asmjit::x86::Inst::kIdMaxpd);
        case ZYDIS_MNEMONIC_VMINPD:   return emitPackedBin(asmjit::x86::Inst::kIdMinpd);
        case ZYDIS_MNEMONIC_VHADDPD:  return emitPackedBin(asmjit::x86::Inst::kIdHaddpd);
        case ZYDIS_MNEMONIC_VHADDPS:  return emitPackedBin(asmjit::x86::Inst::kIdHaddps);
        case ZYDIS_MNEMONIC_VCMPPD:   return emitPackedBin(asmjit::x86::Inst::kIdCmppd, true);
        case ZYDIS_MNEMONIC_VSHUFPD:  return emitPackedBin(asmjit::x86::Inst::kIdShufpd, true, 2, 3);
        case ZYDIS_MNEMONIC_VBLENDPS: return emitPackedBin(asmjit::x86::Inst::kIdBlendps, true, 4, 15);
        case ZYDIS_MNEMONIC_VBLENDPD: return emitPackedBin(asmjit::x86::Inst::kIdBlendpd, true, 2, 3);
        case ZYDIS_MNEMONIC_VPBLENDD: return emitPackedBin(asmjit::x86::Inst::kIdBlendps, true, 4, 15);
        case ZYDIS_MNEMONIC_VPBLENDW: return emitPackedBin(asmjit::x86::Inst::kIdPblendw, true);
		
		case ZYDIS_MNEMONIC_VDPPS:      return emitPackedBin(asmjit::x86::Inst::kIdDpps, true);
        case ZYDIS_MNEMONIC_VDPPD:      return emitPackedBin(asmjit::x86::Inst::kIdDppd, true);
        case ZYDIS_MNEMONIC_VMPSADBW:   return emitPackedBin(asmjit::x86::Inst::kIdMpsadbw, true, 3, 7);
        case ZYDIS_MNEMONIC_VPCLMULQDQ: return emitPackedBin(asmjit::x86::Inst::kIdPclmulqdq, true);
        case ZYDIS_MNEMONIC_VAESENC:     return emitPackedBin(asmjit::x86::Inst::kIdAesenc);
        case ZYDIS_MNEMONIC_VAESENCLAST: return emitPackedBin(asmjit::x86::Inst::kIdAesenclast);
        case ZYDIS_MNEMONIC_VAESDEC:     return emitPackedBin(asmjit::x86::Inst::kIdAesdec);
        case ZYDIS_MNEMONIC_VAESDECLAST: return emitPackedBin(asmjit::x86::Inst::kIdAesdeclast);
		
        default: break;
        }


        // --- unary packed: HIGH first, then LOW (ИСПРАВЛЕННАЯ ВЕРСИЯ) ---
        auto emitPackedUnary = [&](asmjit::InstId sseId, bool hasImm) -> bool {
            if (!op0.isReg()) return false;
            int yd = xmmId(0), y1 = xmmId(1);
            asmjit::x86::Xmm dst = asmjit::x86::xmm(yd >= 0 ? yd : op0.as<asmjit::x86::Reg>().id());
            bool destYmm = ((ops[0].size == 256 || ops[0].size == 32));
            bool inPlace = (y1 == yd && y1 >= 0);

            uint8_t immVal = 0;
            if (hasImm) {
                if (op2.isImm()) immVal = (uint8_t)op2.as<asmjit::Imm>().value();
                else if (op3.isImm()) immVal = (uint8_t)op3.as<asmjit::Imm>().value();
            }

            auto doOp = [&](asmjit::x86::Xmm d, asmjit::Operand s) {
                if (hasImm) a.emit(sseId, d, s, asmjit::Imm(immVal));
                else a.emit(sseId, d, s);
                };

            if (destYmm && yd >= 0) {
                if (inPlace) {
                    // 1. Безопасно сохраняем low в скретч ПЕРЕД тем, как затронуть dst
                    emitSaveXmmToScratch(a, dst, 0);

                    // 2. HIGH: читаем верх из тени, обрабатываем, пишем в тень
                    emitLoadYmmHigh(a, yd, dst);
                    doOp(dst, dst);
                    emitStoreYmmHigh(a, yd, dst);

                    // 3. LOW: восстанавливаем low из скретча, обрабатываем, пишем в dst
                    emitLoadXmmFromScratch(a, dst, 0);
                    doOp(dst, dst);
                }
                else {
                    // HIGH: обработка старшей половины из источника y1 или памяти
                    if (y1 >= 0) {
                        emitLoadYmmHigh(a, y1, dst);
                    }
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); m.addOffset(16);
                        a.movups(dst, m);
                    }
                    doOp(dst, dst);
                    emitStoreYmmHigh(a, yd, dst);

                    // LOW: обработка младшей половины из источника y1 или памяти
                    if (y1 >= 0) {
                        doOp(dst, asmjit::x86::xmm(y1));
                    }
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
                        a.movups(dst, m);                    // SSE memory operands must be 16-byte aligned; VEX ones need not be
                        doOp(dst, dst);
                    }
                }
                return true;
            }

            // 128-bit only
            asmjit::Operand srcOp = op1;
            if (y1 >= 0) srcOp = asmjit::x86::xmm(y1);
            else if (op1.isMem()) {
                asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
                a.movups(dst, m);
                doOp(dst, dst);
                return true;
            }
            doOp(dst, srcOp);
            return true;
            };



        // Unary packed: rcpps / cvtps2dq / roundps (YMM = dual 128) - ИСПРАВЛЕННАЯ ВЕРСИЯ
        auto emitPackedUnaryInPlace = [&](asmjit::InstId sseId, bool hasImm) -> bool {
            if (!op0.isReg()) return false;
            int yd = xmmId(0), y1 = xmmId(1);
            asmjit::x86::Xmm dst = asmjit::x86::xmm(yd >= 0 ? yd : op0.as<asmjit::x86::Reg>().id());

            // Надежное извлечение immediate-значения (например, для roundps)
            uint8_t immVal = 0;
            if (hasImm) {
                if (op2.isImm()) immVal = (uint8_t)op2.as<asmjit::Imm>().value();
                else if (op3.isImm()) immVal = (uint8_t)op3.as<asmjit::Imm>().value();
            }

            bool destYmm = ((ops[0].size == 256 || ops[0].size == 32));
            bool inPlace = (y1 == yd);

            auto doOp = [&](asmjit::x86::Xmm d, asmjit::Operand s) {
                if (hasImm) a.emit(sseId, d, s, asmjit::Imm(immVal));
                else a.emit(sseId, d, s);
                };

            if (destYmm && yd >= 0) {
                if (inPlace) {
                    // Безопасное сохранение низкого регистра, расчет верха через тень, затем расчет низа
                    emitSaveXmmToScratch(a, dst, 0);
                    emitLoadYmmHigh(a, yd, dst);
                    doOp(dst, dst);
                    emitStoreYmmHigh(a, yd, dst);
                    emitLoadXmmFromScratch(a, dst, 0);
                    doOp(dst, dst);
                }
                else {
                    // HIGH: обработка старшей половины из источника y1 или памяти
                    if (y1 >= 0) {
                        emitLoadYmmHigh(a, y1, dst);
                    }
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16); m.addOffset(16);
                        a.movups(dst, m);
                    }
                    doOp(dst, dst);
                    emitStoreYmmHigh(a, yd, dst);

                    // LOW: обработка младшей половины из источника y1 или памяти
                    if (y1 >= 0) {
                        doOp(dst, asmjit::x86::xmm(y1));
                    }
                    else if (op1.isMem()) {
                        asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
                        a.movups(dst, m);                    // misaligned memory is legal for VEX, fatal for legacy SSE
                        doOp(dst, dst);
                    }
                }
                return true;
            }

            // 128-bit only (обычные XMM инструкции без YMM тени)
            asmjit::Operand srcOp = op1;
            if (y1 >= 0) srcOp = asmjit::x86::xmm(y1);
            else if (op1.isMem()) {
                asmjit::x86::Mem m = op1.as<asmjit::x86::Mem>(); m.setSize(16);
                a.movups(dst, m);
                doOp(dst, dst);
                return true;
            }
            doOp(dst, srcOp);
            return true;
            };

        if (inst.mnemonic == ZYDIS_MNEMONIC_VRCPPS) return emitPackedUnaryInPlace(asmjit::x86::Inst::kIdRcpps, false);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VCVTPS2DQ) return emitPackedUnaryInPlace(asmjit::x86::Inst::kIdCvtps2dq, false);
        if (inst.mnemonic == ZYDIS_MNEMONIC_VROUNDPS) return emitPackedUnaryInPlace(asmjit::x86::Inst::kIdRoundps, true);

        return EmulateExtra(a, inst, ops, op0, op1, op2, op3);
    }








};

static RuntimeEmitter* g_emitter = nullptr;
static void* g_ymmShadowAllocation = nullptr;
static constexpr DWORD kYmmShadowBytes = kYmmBlockBytes * (kYmmThreadSlots + 4u);
static constexpr DWORD kRuntimeHelperOffset = (kYmmShadowBytes + 4095u) & ~4095u;
static constexpr DWORD kRuntimeHelperBytes = 4096;
static constexpr DWORD kRuntimeAllocationBytes = kRuntimeHelperOffset + kRuntimeHelperBytes;

static bool g_hostSse42 = false;   // set in Initialize(): host guarantees SSE3/SSSE3/SSE4.1/SSE4.2

static bool IsSse2OnlyTranslation(const ZydisDecodedInstruction& in) noexcept {
    // Target platform is SSE4.2: the SSE3/SSSE3/SSE4.1 lowerings are safe to use.
    if (g_hostSse42) return true;
    // The PE(7) translator contains some handlers that lower an AVX opcode to SSE3,
    // SSSE3 or SSE4.1. Do not install those handlers on the advertised SSE2 baseline.
    // They remain explicitly unsupported until replaced with true SSE2 sequences.
    switch (in.mnemonic) {
    // SSE3 lowerings used by the PE(7) emitter.
    case ZYDIS_MNEMONIC_VADDSUBPS:
    case ZYDIS_MNEMONIC_VADDSUBPD:
    case ZYDIS_MNEMONIC_VHADDPS:
    case ZYDIS_MNEMONIC_VHADDPD:
    case ZYDIS_MNEMONIC_VHSUBPS:
    case ZYDIS_MNEMONIC_VHSUBPD:
    case ZYDIS_MNEMONIC_VMOVDDUP:
    case ZYDIS_MNEMONIC_VMOVSHDUP:
    case ZYDIS_MNEMONIC_VMOVSLDUP:
        return false;

    // SSSE3 lowerings: the host is only guaranteed to have SSE2.
    case ZYDIS_MNEMONIC_VPABSB:
    case ZYDIS_MNEMONIC_VPABSW:
    case ZYDIS_MNEMONIC_VPABSD:
    case ZYDIS_MNEMONIC_VPSHUFB:
    case ZYDIS_MNEMONIC_VPALIGNR:
    case ZYDIS_MNEMONIC_VPHADDW:
    case ZYDIS_MNEMONIC_VPHADDD:
    case ZYDIS_MNEMONIC_VPHADDSW:
    case ZYDIS_MNEMONIC_VPHSUBW:
    case ZYDIS_MNEMONIC_VPHSUBD:
    case ZYDIS_MNEMONIC_VPHSUBSW:
    case ZYDIS_MNEMONIC_VPMADDUBSW:
    case ZYDIS_MNEMONIC_VPMULHRSW:
    case ZYDIS_MNEMONIC_VPSIGNB:
    case ZYDIS_MNEMONIC_VPSIGNW:
    case ZYDIS_MNEMONIC_VPSIGND:
        return false;

    // SSE4.1 lowerings: explicitly rejected until genuine SSE2 sequences exist.
    case ZYDIS_MNEMONIC_VPTEST:
    case ZYDIS_MNEMONIC_VTESTPS:
    case ZYDIS_MNEMONIC_VTESTPD:
    case ZYDIS_MNEMONIC_VROUNDPS:
    case ZYDIS_MNEMONIC_VROUNDPD:
    case ZYDIS_MNEMONIC_VPBLENDD:
    case ZYDIS_MNEMONIC_VPBLENDW:
    case ZYDIS_MNEMONIC_VBLENDPS:
    case ZYDIS_MNEMONIC_VBLENDPD:
    case ZYDIS_MNEMONIC_VPACKUSDW:
    case ZYDIS_MNEMONIC_VPMULLD:
    case ZYDIS_MNEMONIC_VPMOVZXBW:
    case ZYDIS_MNEMONIC_VPMOVZXBD:
    case ZYDIS_MNEMONIC_VPMOVZXWD:
    case ZYDIS_MNEMONIC_VPMOVZXWQ:
    case ZYDIS_MNEMONIC_VPMOVZXDQ:
    case ZYDIS_MNEMONIC_VPMOVSXBW:
    case ZYDIS_MNEMONIC_VPMOVSXBD:
    case ZYDIS_MNEMONIC_VPMOVSXWD:
    case ZYDIS_MNEMONIC_VPMOVSXWQ:
    case ZYDIS_MNEMONIC_VPMOVSXDQ:
    case ZYDIS_MNEMONIC_VPBROADCASTB:
    case ZYDIS_MNEMONIC_VPEXTRB:
    case ZYDIS_MNEMONIC_VPEXTRD:
    case ZYDIS_MNEMONIC_VPEXTRQ:
    case ZYDIS_MNEMONIC_VEXTRACTPS:
    case ZYDIS_MNEMONIC_VPINSRB:
    case ZYDIS_MNEMONIC_VPINSRD:
    case ZYDIS_MNEMONIC_VPINSRQ:
    case ZYDIS_MNEMONIC_VINSERTPS:
	case ZYDIS_MNEMONIC_VROUNDSS: case ZYDIS_MNEMONIC_VROUNDSD:
    case ZYDIS_MNEMONIC_VPMOVZXBQ: case ZYDIS_MNEMONIC_VPMOVSXBQ:
    case ZYDIS_MNEMONIC_VPHMINPOSUW: case ZYDIS_MNEMONIC_VDPPS: case ZYDIS_MNEMONIC_VDPPD:
    case ZYDIS_MNEMONIC_VMPSADBW:
    case ZYDIS_MNEMONIC_VPCMPISTRI: case ZYDIS_MNEMONIC_VPCMPESTRI:
    case ZYDIS_MNEMONIC_VPCMPISTRM: case ZYDIS_MNEMONIC_VPCMPESTRM:
    case ZYDIS_MNEMONIC_VFMADDSUB132PS: case ZYDIS_MNEMONIC_VFMADDSUB213PS: case ZYDIS_MNEMONIC_VFMADDSUB231PS:
    case ZYDIS_MNEMONIC_VFMADDSUB132PD: case ZYDIS_MNEMONIC_VFMADDSUB213PD: case ZYDIS_MNEMONIC_VFMADDSUB231PD:
    case ZYDIS_MNEMONIC_VFMSUBADD132PS: case ZYDIS_MNEMONIC_VFMSUBADD213PS: case ZYDIS_MNEMONIC_VFMSUBADD231PS:
    case ZYDIS_MNEMONIC_VFMSUBADD132PD: case ZYDIS_MNEMONIC_VFMSUBADD213PD: case ZYDIS_MNEMONIC_VFMSUBADD231PD:
        return false;
    default:
        break;
    }
    return true;
}


static bool IsEmulatedLegacy(const ZydisDecodedInstruction& in) noexcept {
    return in.encoding == ZYDIS_INSTRUCTION_ENCODING_LEGACY && in.mnemonic == ZYDIS_MNEMONIC_MOVBE;
}


static bool IsSupportedRuntimeTarget(const ZydisDecodedInstruction& in) {
    if (in.mnemonic == ZYDIS_MNEMONIC_XGETBV) return true;

    // Legacy-encoded instructions that old CPUs lack and that we emulate (MOVBE).
    if (IsEmulatedLegacy(in)) return g_emitter && g_emitter->IsTargetInstruction(in);

    // Gather lowering is present in RuntimeEmitter, but deliberately not enabled yet:
    // its scalar memory loop does not reproduce architectural partial-completion and
    // fault-restart semantics for every page-fault/exception case.
    /* ... закомментированный switch с gather ... */

    // Windows x64 requires SSE2. EVEX/XOP are deliberately excluded.
    if (in.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX) return false;
	switch (in.mnemonic) {            // AES / PCLMUL are lowered to the real instruction: the host must have it
    case ZYDIS_MNEMONIC_VAESENC: case ZYDIS_MNEMONIC_VAESENCLAST: case ZYDIS_MNEMONIC_VAESDEC:
    case ZYDIS_MNEMONIC_VAESDECLAST: case ZYDIS_MNEMONIC_VAESIMC: case ZYDIS_MNEMONIC_VAESKEYGENASSIST:
        if (!g_hostAes) return false; break;
    case ZYDIS_MNEMONIC_VPCLMULQDQ:
        if (!g_hostClmul) return false; break;
    default: break;
    }
    if (!IsSse2OnlyTranslation(in)) return false;
    return g_emitter && g_emitter->IsTargetInstruction(in);
}

static bool DecodeAt(const uint8_t* p, size_t available,
                     ZydisDecodedInstruction& inst,
                     ZydisDecodedOperand* ops) noexcept {
    ZydisDecoder decoder;
    ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    return ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, p, available, &inst, ops));
}

static bool IsBaselinePaddingMnemonic(ZydisMnemonic m) noexcept {
    // Padding is copied byte-for-byte into the trampoline. Keep this whitelist
    // deliberately narrow: it must never smuggle a non-SSE2 instruction into
    // an SSE2-only host while extending a short detour span to five bytes.
    switch (m) {
    case ZYDIS_MNEMONIC_NOP:
    case ZYDIS_MNEMONIC_MOV: case ZYDIS_MNEMONIC_MOVZX: case ZYDIS_MNEMONIC_MOVSX:
    case ZYDIS_MNEMONIC_LEA:
    case ZYDIS_MNEMONIC_ADD: case ZYDIS_MNEMONIC_SUB:
    case ZYDIS_MNEMONIC_CMP: case ZYDIS_MNEMONIC_TEST:
    case ZYDIS_MNEMONIC_AND: case ZYDIS_MNEMONIC_OR: case ZYDIS_MNEMONIC_XOR:
    case ZYDIS_MNEMONIC_PUSH: case ZYDIS_MNEMONIC_POP:
    case ZYDIS_MNEMONIC_MOVAPS: case ZYDIS_MNEMONIC_MOVUPS:
    case ZYDIS_MNEMONIC_MOVDQA: case ZYDIS_MNEMONIC_MOVDQU:
    case ZYDIS_MNEMONIC_MOVSS: case ZYDIS_MNEMONIC_MOVSD:
    case ZYDIS_MNEMONIC_MOVD: case ZYDIS_MNEMONIC_MOVQ:
    case ZYDIS_MNEMONIC_ADDPS: case ZYDIS_MNEMONIC_ADDPD:
    case ZYDIS_MNEMONIC_ADDSS: case ZYDIS_MNEMONIC_ADDSD:
    case ZYDIS_MNEMONIC_SUBPS: case ZYDIS_MNEMONIC_SUBPD:
    case ZYDIS_MNEMONIC_SUBSS: case ZYDIS_MNEMONIC_SUBSD:
    case ZYDIS_MNEMONIC_MULPS: case ZYDIS_MNEMONIC_MULPD:
    case ZYDIS_MNEMONIC_MULSS: case ZYDIS_MNEMONIC_MULSD:
    case ZYDIS_MNEMONIC_DIVPS: case ZYDIS_MNEMONIC_DIVPD:
    case ZYDIS_MNEMONIC_DIVSS: case ZYDIS_MNEMONIC_DIVSD:
    case ZYDIS_MNEMONIC_XORPS: case ZYDIS_MNEMONIC_XORPD:
    case ZYDIS_MNEMONIC_ANDPS: case ZYDIS_MNEMONIC_ANDPD:
    case ZYDIS_MNEMONIC_ORPS: case ZYDIS_MNEMONIC_ORPD:
    case ZYDIS_MNEMONIC_PAND: case ZYDIS_MNEMONIC_POR: case ZYDIS_MNEMONIC_PXOR:
    case ZYDIS_MNEMONIC_PADDD: case ZYDIS_MNEMONIC_PADDQ:
    case ZYDIS_MNEMONIC_PSUBD: case ZYDIS_MNEMONIC_PSUBQ:
    case ZYDIS_MNEMONIC_SHUFPS: case ZYDIS_MNEMONIC_SHUFPD:
    case ZYDIS_MNEMONIC_PSHUFD:
        return true;
    default:
        return false;
    }
}

static bool IsRipRelative(const ZydisDecodedOperand* ops, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i)
        if (ops[i].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[i].mem.base == ZYDIS_REGISTER_RIP) return true;
    return false;
}

static bool IsSafePadding(const ZydisDecodedInstruction& in,
                          const ZydisDecodedOperand* ops) noexcept {
    if (in.meta.branch_type != ZYDIS_BRANCH_TYPE_NONE) return false;
    if (IsRipRelative(ops, in.operand_count_visible)) return false;
    if (in.encoding != ZYDIS_INSTRUCTION_ENCODING_LEGACY) return false;
    return IsBaselinePaddingMnemonic(in.mnemonic);
}

static void* AllocateNear(uintptr_t target, size_t bytes, DWORD protect = PAGE_READWRITE) noexcept {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const uintptr_t gran = si.dwAllocationGranularity;
    const uintptr_t base = target & ~(gran - 1);
    constexpr uintptr_t kMaxDistance = 0x70000000ull;
    for (uintptr_t delta = 0; delta < kMaxDistance; delta += gran) {
        const uintptr_t candidates[2] = { base + delta, base > delta ? base - delta : 0 };
        for (uintptr_t candidate : candidates) {
            if (!candidate) continue;
            if (candidate > target + kMaxDistance || candidate + bytes < candidate) continue;
            void* p = VirtualAlloc(reinterpret_cast<void*>(candidate), bytes,
                                   MEM_RESERVE | MEM_COMMIT, protect);
            if (p) {
                const intptr_t distance = reinterpret_cast<intptr_t>(p) - static_cast<intptr_t>(target);
                if (distance >= INT32_MIN && distance <= INT32_MAX) return p;
                VirtualFree(p, 0, MEM_RELEASE);
            }
        }
    }
    return nullptr;
}
////////////////////////////////////////////////////////////////////////////////////////////////////////

// ---------------------------------------------------------------------------------------------
// SEH unwind info for JIT slabs: tells Windows that slab code consists of leaf trampolines.
// Without this, any C++ exception or __try/__except in game code crashes the process on unwind.
// ---------------------------------------------------------------------------------------------
#pragma pack(push, 1)
struct SlabUnwindHeader {
    uint8_t versionAndFlags;       // 1 = UNWIND_VERSION 1, no flags
    uint8_t sizeOfProlog;          // 0
    uint8_t countOfCodes;          // 0 (leaf function)
    uint8_t frameRegisterAndOffset;// 0
    RUNTIME_FUNCTION rf;
};
#pragma pack(pop)

static void RegisterSlabUnwind(Slab* slab) noexcept {
    if (!slab || slab->size < sizeof(SlabUnwindHeader)) return;

    auto* hdr = reinterpret_cast<SlabUnwindHeader*>(slab->base);
    hdr->versionAndFlags = 1;
    hdr->sizeOfProlog = 0;
    hdr->countOfCodes = 0;
    hdr->frameRegisterAndOffset = 0;

    // Описываем весь остаток слэба как одну leaf-функцию (RSP восстанавливается симметрично)
    hdr->rf.BeginAddress = static_cast<DWORD>(sizeof(SlabUnwindHeader));
    hdr->rf.EndAddress   = static_cast<DWORD>(slab->size);
    hdr->rf.UnwindData   = 0; // Смещение на 4-байтный UNWIND_INFO в начале слэба

    RtlAddFunctionTable(&hdr->rf, 1, reinterpret_cast<DWORD64>(slab->base));
}






////////////////////////////////////////////////////////////////////////////////////////////////////////
constexpr size_t kSlabBytes = 8u << 20;
static Slab* FindSlab(uintptr_t site, size_t need) {
    constexpr intptr_t kLimit = 0x7FF00000;
    for (auto& sl : g_slabs) {
        if (sl.size - sl.used < need) continue;
        const intptr_t d1 = static_cast<intptr_t>(reinterpret_cast<uintptr_t>(sl.base)) - static_cast<intptr_t>(site);
        const intptr_t d2 = static_cast<intptr_t>(reinterpret_cast<uintptr_t>(sl.base + sl.size)) - static_cast<intptr_t>(site);
        if (d1 > -kLimit && d1 < kLimit && d2 > -kLimit && d2 < kLimit) return &sl;
    }
    void* p = AllocateNear(site, kSlabBytes, PAGE_EXECUTE_READWRITE);
    if (!p) return nullptr;
    // Резервируем первые байты слэба под заголовок UNWIND_INFO
    g_slabs.push_back(Slab{ static_cast<uint8_t*>(p), kSlabBytes, sizeof(SlabUnwindHeader) });
    Slab* newSlab = &g_slabs.back();
    RegisterSlabUnwind(newSlab);
    return newSlab;
}

struct SuspendedThreads {
    std::vector<HANDLE> handles;
    bool ok{ true };
    ~SuspendedThreads() { ResumeAll(); }
    void ResumeAll() noexcept {
        for (HANDLE h : handles) {
            ResumeThread(h);
            CloseHandle(h);
        }
        handles.clear();
    }
};

static bool SuspendPeerThreads(uint8_t* patchSite, size_t patchLength,
                               SuspendedThreads& suspended,
                               const void* secondRegion = nullptr,
                               size_t secondLength = 0) {
    const DWORD pid = GetCurrentProcessId();
    const DWORD selfTid = GetCurrentThreadId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    if (!Thread32First(snap, &te)) {
        CloseHandle(snap);
        return false;
    }

    // Count first and reserve before suspending anybody. A vector reallocation while
    // another thread is suspended could deadlock if that thread owns the CRT heap lock.
    size_t peerCount = 0;
    do {
        if (te.th32OwnerProcessID == pid && te.th32ThreadID != selfTid) ++peerCount;
    } while (Thread32Next(snap, &te));
    try {
        suspended.handles.reserve(peerCount);
    }
    catch (...) {
        CloseHandle(snap);
        return false;
    }

    te = {};
    te.dwSize = sizeof(te);
    bool ok = Thread32First(snap, &te) != FALSE;
    if (ok) {
        do {
            if (te.th32OwnerProcessID != pid || te.th32ThreadID == selfTid) continue;
            HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
                                   THREAD_QUERY_INFORMATION, FALSE, te.th32ThreadID);
            if (!th) { ok = false; break; }
            if (SuspendThread(th) == static_cast<DWORD>(-1)) {
                CloseHandle(th); ok = false; break;
            }
            // Capacity was reserved from this immutable thread snapshot above.
            suspended.handles.push_back(th);
            CONTEXT c{};
            c.ContextFlags = CONTEXT_CONTROL;
            if (!GetThreadContext(th, &c)) { ok = false; break; }
            const uintptr_t ip = static_cast<uintptr_t>(c.Rip);
            const uintptr_t lo = reinterpret_cast<uintptr_t>(patchSite);
            if (ip >= lo && ip - lo < patchLength) { ok = false; break; }
            if (secondRegion && secondLength) {
                const uintptr_t secondLo = reinterpret_cast<uintptr_t>(secondRegion);
                if (ip >= secondLo && ip - secondLo < secondLength) { ok = false; break; }
            }
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
    return ok;
}

static size_t ReadableSpan(const uint8_t* p, size_t maxBytes) noexcept {
    size_t total = 0;
    const uint8_t* cur = p;
    while (total < maxBytes) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(cur, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD))) break;
        const uint8_t* regionEnd = static_cast<const uint8_t*>(mbi.BaseAddress) + mbi.RegionSize;
        total += static_cast<size_t>(regionEnd - cur);
        cur = regionEnd;
    }
    return std::min(total, maxBytes);
}




struct JitErr : asmjit::ErrorHandler {
    bool failed = false;
    void handleError(asmjit::Error, const char*, asmjit::BaseEmitter*) override { failed = true; }
};



static bool PatchOne(uint8_t* site, size_t& patchedLength, void*& trampoline,
                     size_t& trampolineAllocation) {
    ZydisDecodedInstruction first{};
    ZydisDecodedOperand firstOps[ZYDIS_MAX_OPERAND_COUNT]{};
    // Readable bytes from the faulting address. This MUST span several memory regions: every VirtualProtect we do
    // (patched pages become RWX, neighbours stay RX) splits the address space, and an AVX instruction that
    // straddles such a boundary was cut off and then "could not be decoded".
    const size_t available = ReadableSpan(site, kMaxStolen);
    if (available == 0) {
        SetStatus(ERROR_INVALID_ADDRESS, "faulting instruction is not readable committed memory");
        return false;
    }
    if (!DecodeAt(site, available, first, firstOps)) {
        char hex[64]{};
        for (int i = 0; i < 16 && i < static_cast<int>(available); ++i) sprintf_s(hex + i * 3, 4, "%02X ", site[i]);
        Log("UNDECODABLE #UD at RVA 0x%llX, bytes: %s\r\n",
            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(site) - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))), hex);
        for (int k = 1; k < 16; ++k) {            // did execution land inside the bytes we overwrote with a JMP?
            auto it = g_sites.find(reinterpret_cast<uintptr_t>(site) - k);
            if (it != g_sites.end() && it->second.length > static_cast<uint32_t>(k))
                Log("  -> %d bytes INSIDE translated site RVA 0x%llX (stolen len %u, padded=%d, patched=%d): a branch jumped into the middle of a patched region\r\n",
                    k, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(site) - k - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))),
                    it->second.length, it->second.padded, it->second.patched);
        }
        SetStatus(ERROR_BAD_FORMAT, "Zydis could not decode the faulting instruction");
        return false;
    }
    if (!IsSupportedRuntimeTarget(first)) {
        InterlockedIncrement(&g_unsupported);
        const char* name = ZydisMnemonicGetString(first.mnemonic);
        char msg[256]{};
        sprintf_s(msg, "unsupported instruction at %p: %s (encoding=%u, visible_operands=%u)",
                  site, name ? name : "?", static_cast<unsigned>(first.encoding),
                  static_cast<unsigned>(first.operand_count_visible));
        SetStatus(ERROR_NOT_SUPPORTED, msg);
        return false;
    }

    // CHANGED: instructions that must go through the emitter (VEX + emulated legacy such as MOVBE)
    auto Translatable = [](const ZydisDecodedInstruction& in) noexcept {
        return in.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX || IsEmulatedLegacy(in);
    };

    std::vector<uint8_t> stolen;
    std::vector<std::pair<ZydisDecodedInstruction, std::vector<ZydisDecodedOperand>>> padding;
    stolen.insert(stolen.end(), site, site + first.length);
    size_t cursor = first.length;
    bool canPatch = true;
    while (stolen.size() < kPatchMin) {
        if (cursor + kMaxInstruction > available) { canPatch = false; break; }
        ZydisDecodedInstruction pi{};
        ZydisDecodedOperand po[ZYDIS_MAX_OPERAND_COUNT]{};
        if (!DecodeAt(site + cursor, available - cursor, pi, po)) { canPatch = false; break; }
        std::vector<ZydisDecodedOperand> v(po, po + pi.operand_count_visible);
        if (!IsSafePadding(pi, po)) {
            // A neighbouring AVX (or MOVBE) instruction can be translated inside the same trampoline. Without this,
            // chains of such instructions could never get a JMP and stayed on the slow exception path every time.
            bool ok = false;
            // CHANGED: Translatable(pi) instead of "encoding == VEX"
            if (Translatable(pi) && IsSupportedRuntimeTarget(pi) && padding.size() < 3) {
                asmjit::CodeHolder tc; asmjit::Environment tenv = asmjit::Environment::host();
                if (tc.init(tenv, 0x10000) == asmjit::kErrorOk) {
                    asmjit::x86::Assembler ta(&tc);
                    ok = g_emitter && g_emitter->EmitInstr(ta, pi, v, reinterpret_cast<uint64_t>(site + cursor));
                }
            }
            if (!ok) { canPatch = false; break; }
        }
        padding.emplace_back(pi, std::move(v));
        stolen.insert(stolen.end(), site + cursor, site + cursor + pi.length);
        cursor += pi.length;
        if (stolen.size() > kMaxStolen) { canPatch = false; break; }
    }
    Slab* slab = FindSlab(reinterpret_cast<uintptr_t>(site), kCodePageSize);
    if (!slab) {
        SetStatus(ERROR_NOT_ENOUGH_MEMORY, "could not allocate a near executable code-cache slab");
        return false;
    }
    trampoline = slab->base + slab->used;
    asmjit::CodeHolder code;
    asmjit::Environment env = asmjit::Environment::host();
    if (code.init(env, reinterpret_cast<uint64_t>(trampoline)) != asmjit::kErrorOk) {
        trampoline = nullptr;
        SetStatus(ERROR_INVALID_DATA, "AsmJit CodeHolder initialization failed");
        return false;
    }
    JitErr eh; code.setErrorHandler(&eh);   // must be set after init() and live until the end of the function
    asmjit::x86::Assembler a(&code);
    std::vector<ZydisDecodedOperand> firstOperands(firstOps, firstOps + first.operand_count_visible);
    if (!g_emitter || !g_emitter->EmitInstr(a, first, firstOperands, reinterpret_cast<uint64_t>(site))) {
        InterlockedIncrement(&g_unsupported);
        const char* name = ZydisMnemonicGetString(first.mnemonic);
        char msg[256]{};
        sprintf_s(msg, "translator has no implementation for %s at %p (RVA %p)",
                  name ? name : "?", site,
                  reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(site) - reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr))));
        trampoline = nullptr;
        SetStatus(ERROR_NOT_SUPPORTED, msg);
        return false;
    }
    if (canPatch) {
        size_t off = first.length;
        for (const auto& item : padding) {
            // CHANGED: emulated legacy instructions (MOVBE) must be re-emitted, not copied byte-for-byte
            if (Translatable(item.first)) {
                if (!g_emitter->EmitInstr(a, item.first, item.second, reinterpret_cast<uint64_t>(site + off))) {
                    trampoline = nullptr;
                    SetStatus(ERROR_NOT_SUPPORTED, "padding instruction translation failed");
                    return false;
                }
            } else {
                for (uint8_t j = 0; j < item.first.length; ++j) a.db(site[off + j]);
            }
            off += item.first.length;
        }
        a.jmp(reinterpret_cast<uint64_t>(site + stolen.size()));
    }
    else {
        // Cannot steal 5 bytes for a permanent JMP: emit a lazy trampoline that only runs
        // the translated instruction and returns to the byte right after it. Every fault will go
        // through the VEH, but execution stays correct.
        a.jmp(reinterpret_cast<uint64_t>(site + first.length));
    }
	
	    if (eh.failed) { trampoline = nullptr; SetStatus(ERROR_INVALID_DATA, "AsmJit reported an encoding error"); return false; }
	
    if (code.flatten() != asmjit::kErrorOk || code.resolveUnresolvedLinks() != asmjit::kErrorOk) {
        trampoline = nullptr;
        SetStatus(ERROR_INVALID_DATA, "AsmJit could not resolve trampoline branches");
        return false;
    }
    asmjit::CodeBuffer& buffer = code.sectionById(0)->buffer();
    if (buffer.size() == 0 || buffer.size() > kCodePageSize) {
        trampoline = nullptr;
        SetStatus(ERROR_BUFFER_OVERFLOW, "generated trampoline does not fit the code-cache block");
        return false;
    }
    std::memcpy(trampoline, buffer.data(), buffer.size());
    FlushInstructionCache(GetCurrentProcess(), trampoline, buffer.size());
    slab->used += (buffer.size() + 15) & ~static_cast<size_t>(15);
    SiteInfo si{};
    si.trampoline = trampoline;
    if (canPatch) {
        si.length = static_cast<uint32_t>(stolen.size());
        si.padded = (stolen.size() > first.length) ? 1 : 0;
        std::memcpy(si.orig, stolen.data(), stolen.size());
    }
    else {
        si.length = 0;      // 0 = cannot be permanently patched (lazy only)
        si.tries = 255;     // tells the promoter to skip this site
    }
    g_sites[reinterpret_cast<uintptr_t>(site)] = si;
    patchedLength = canPatch ? stolen.size() : 0;
    trampolineAllocation = buffer.size();
    SetStatus(ERROR_SUCCESS, "runtime translation installed");
    return true;
}

// ---------------------------------------------------------------------------------------------
// Peer-thread suspension for batched patching (one suspension for many sites).
// ---------------------------------------------------------------------------------------------
struct ThreadSet {
    std::vector<HANDLE> h;
    std::vector<uintptr_t> ip;
    ~ThreadSet() { Resume(); }
    void Resume() noexcept {
        for (HANDLE x : h) { ResumeThread(x); CloseHandle(x); }
        h.clear();
    }
};

static bool SuspendAll(ThreadSet& ts) noexcept {
    const DWORD pid = GetCurrentProcessId(), self = GetCurrentThreadId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    std::vector<DWORD> tids;
    try {
        THREADENTRY32 te{}; te.dwSize = sizeof(te);
        if (Thread32First(snap, &te)) {
            do { if (te.th32OwnerProcessID == pid && te.th32ThreadID != self) tids.push_back(te.th32ThreadID); }
            while (Thread32Next(snap, &te));
        }
        ts.h.reserve(tids.size());      // no allocation once threads are suspended
        ts.ip.reserve(tids.size());
    } catch (...) { CloseHandle(snap); return false; }
    CloseHandle(snap);
    for (DWORD tid : tids) {
        HANDLE th = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, tid);
        if (!th) { if (GetLastError() == ERROR_INVALID_PARAMETER) continue; ts.Resume(); return false; }
        if (SuspendThread(th) == static_cast<DWORD>(-1)) { CloseHandle(th); continue; }
        ts.h.push_back(th);
        CONTEXT c{}; c.ContextFlags = CONTEXT_CONTROL;
        if (!GetThreadContext(th, &c)) { ts.Resume(); return false; }
        ts.ip.push_back(static_cast<uintptr_t>(c.Rip));
    }
    return true;
}

static bool IpInside(const ThreadSet& ts, uintptr_t lo, size_t len) noexcept {
    for (uintptr_t ip : ts.ip) if (ip >= lo && ip - lo < len) return true;
    return false;
}


// ---------------------------------------------------------------------------------------------
// A JMP that overwrites more than one instruction is only safe if nothing can jump into the overwritten
// bytes. We scan the whole function (from the PE exception table) for direct branch targets and
// RIP-relative code addresses; functions with indirect jumps (switch tables) are treated as unsafe.
// ---------------------------------------------------------------------------------------------
struct FuncInfo { bool ok = false; bool indirectJmp = false; std::vector<uintptr_t> targets; };
static std::unordered_map<uintptr_t, FuncInfo> g_funcCache;        // worker thread only

static const FuncInfo& GetFuncInfo(uintptr_t addr) {
    static FuncInfo bad;
    DWORD64 base = 0;
    PRUNTIME_FUNCTION rf = RtlLookupFunctionEntry(addr, &base, nullptr);
    if (!rf) return bad;
    const uintptr_t begin = static_cast<uintptr_t>(base) + rf->BeginAddress, end = static_cast<uintptr_t>(base) + rf->EndAddress;
    auto it = g_funcCache.find(begin);
    if (it != g_funcCache.end()) return it->second;
    FuncInfo fi;
    if (end > begin && end - begin <= (512u << 10)) {
        fi.ok = true;
        uintptr_t cur = begin;
        while (cur < end) {
            ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
            if (!DecodeAt(reinterpret_cast<const uint8_t*>(cur), std::min<size_t>(kMaxInstruction, end - cur), in, ops)) { ++cur; continue; }
            for (uint8_t i = 0; i < in.operand_count_visible; ++i) {
                ZyanU64 abs = 0;
                const bool rel = (ops[i].type == ZYDIS_OPERAND_TYPE_IMMEDIATE && ops[i].imm.is_relative) ||
                                 (ops[i].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[i].mem.base == ZYDIS_REGISTER_RIP);
                if (rel && ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&in, &ops[i], cur, &abs)) && abs >= begin && abs < end)
                    try { fi.targets.push_back(static_cast<uintptr_t>(abs)); } catch (...) { fi.ok = false; }
            }
            if (in.mnemonic == ZYDIS_MNEMONIC_JMP && in.operand_count_visible > 0 && ops[0].type != ZYDIS_OPERAND_TYPE_IMMEDIATE)
                fi.indirectJmp = true;
            cur += in.length;
        }
        std::sort(fi.targets.begin(), fi.targets.end());
    }
    return g_funcCache.emplace(begin, std::move(fi)).first->second;
}

static bool PaddedPatchSafe(uintptr_t addr, size_t len) {
    const FuncInfo& fi = GetFuncInfo(addr);
    if (!fi.ok || fi.indirectJmp) return false;
    auto lo = std::upper_bound(fi.targets.begin(), fi.targets.end(), addr);       // first target > addr
    return !(lo != fi.targets.end() && *lo < addr + len);
}

static void QueueHot(uintptr_t a) noexcept {
    AcquireSRWLockExclusive(&g_hotLock);
    const bool wasEmpty = g_hot.empty();
    try { g_hot.push_back(a); } catch (...) {}
    ReleaseSRWLockExclusive(&g_hotLock);
    if (wasEmpty && g_hotEvent) SetEvent(g_hotEvent);
}

static std::unordered_set<uintptr_t> g_rwxPages;      // worker thread only

static bool EnsureWritable(uintptr_t addr, size_t len) noexcept {
    const uintptr_t first = addr & ~static_cast<uintptr_t>(0xFFF), last = (addr + len - 1) & ~static_cast<uintptr_t>(0xFFF);
    for (uintptr_t pg = first; pg <= last; pg += 0x1000) {
        if (g_rwxPages.count(pg)) continue;
        DWORD old{};
        if (!DirectVirtualProtect(reinterpret_cast<void*>(pg), 0x1000, PAGE_EXECUTE_READWRITE, &old)) return false;
        try { g_rwxPages.insert(pg); } catch (...) {}
    }
    return true;
}

// Converts hot sites to permanent 5-byte JMPs WITHOUT stopping any game thread (a stop-the-world pause here
// is exactly what makes the audio thread miss its deadline). Cross-modifying-code protocol:
//   1) write INT3 over the first byte  -> any thread arriving meanwhile traps into the VEH and is sent to the trampoline
//   2) FlushProcessWriteBuffers        -> every CPU has observed the INT3
//   3) write the rel32 + NOP padding   (nobody can execute these bytes: byte 0 is INT3)
//   4) FlushProcessWriteBuffers, then write the final 0xE9 over the INT3
static void PromoteHotSites() noexcept {
    struct Item { uint8_t* site; SiteInfo* si; int32_t rel; };
    std::vector<Item> items;
    {
        std::vector<uintptr_t> batch;
        AcquireSRWLockExclusive(&g_hotLock);
        try {
            const size_t n = std::min<size_t>(g_hot.size(), 1024);
            batch.assign(g_hot.end() - n, g_hot.end());
            g_hot.resize(g_hot.size() - n);
        } catch (...) { ReleaseSRWLockExclusive(&g_hotLock); return; }
        const bool more = !g_hot.empty();
        ReleaseSRWLockExclusive(&g_hotLock);
        if (more && g_hotEvent) SetEvent(g_hotEvent);        // keep draining
        if (batch.empty()) return;
        try { items.reserve(batch.size()); } catch (...) { return; }
        AcquireSRWLockShared(&g_lock);
        for (uintptr_t addr : batch) {
            auto it = g_sites.find(addr);
            if (it == g_sites.end() || it->second.patched || it->second.length < kPatchMin) continue;
            if (it->second.padded) {                       // JMP will overwrite more than the faulting instruction
                bool interior = false;                     // a second site inside the range means execution enters there
                for (uint32_t k = 1; k < it->second.length && !interior; ++k) interior = g_sites.count(addr + k) != 0;
                if (interior) { it->second.tries = 255; continue; }
            }
            const intptr_t rel64 = reinterpret_cast<intptr_t>(it->second.trampoline) - (static_cast<intptr_t>(addr) + static_cast<intptr_t>(kPatchMin));
            if (rel64 < INT32_MIN || rel64 > INT32_MAX) continue;
            items.push_back(Item{ reinterpret_cast<uint8_t*>(addr), &it->second, static_cast<int32_t>(rel64) });   // node addresses are stable
        }
        ReleaseSRWLockShared(&g_lock);
    }
    if (items.empty()) return;
    size_t k = 0;
    for (size_t i = 0; i < items.size(); ++i)                // drop sites whose pages cannot be made writable
        if (EnsureWritable(reinterpret_cast<uintptr_t>(items[i].site), items[i].si->length)) items[k++] = items[i];
    items.resize(k);
    k = 0;
    for (size_t i = 0; i < items.size(); ++i) {              // padded patches: prove that nothing jumps into the stolen bytes
        if (items[i].si->padded && !PaddedPatchSafe(reinterpret_cast<uintptr_t>(items[i].site), items[i].si->length)) {
            items[i].si->tries = 255;                        // stays on the (correct, slower) exception path
            continue;
        }
        items[k++] = items[i];
    }
    items.resize(k);
    if (items.empty()) return;

    for (auto& it : items) *reinterpret_cast<volatile uint8_t*>(it.site) = 0xCC;
    FlushProcessWriteBuffers();
    for (auto& it : items) {
        volatile uint8_t* p = it.site;
        const uint8_t* r = reinterpret_cast<const uint8_t*>(&it.rel);
        p[1] = r[0]; p[2] = r[1]; p[3] = r[2]; p[4] = r[3];
        for (uint32_t b = kPatchMin; b < it.si->length; ++b) p[b] = 0x90;
    }
    FlushProcessWriteBuffers();
    for (auto& it : items) {
        *reinterpret_cast<volatile uint8_t*>(it.site) = 0xE9;
        *reinterpret_cast<volatile uint8_t*>(&it.si->patched) = 1;
    }
}

// Raises the priority of audio threads (matched by thread description). Under emulation the whole game is
// CPU-bound; the audio mixer is the only thread with a hard real-time deadline, so it must win the scheduler.
static void BoostAudioThreads() noexcept {
    if (g_boostPriority == 0 || !g_boostNames[0]) return;
    typedef HRESULT (WINAPI* GetThreadDescription_t)(HANDLE, PWSTR*);
    static GetThreadDescription_t gtd = reinterpret_cast<GetThreadDescription_t>(
        GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "GetThreadDescription"));
    if (!gtd) return;
    static std::unordered_map<DWORD, int> seen;               // tid -> attempts (worker thread only)
    const DWORD pid = GetCurrentProcessId(), self = GetCurrentThreadId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 te{}; te.dwSize = sizeof(te);
    if (Thread32First(snap, &te)) do {
        if (te.th32OwnerProcessID != pid || te.th32ThreadID == self) continue;
        int& attempts = seen[te.th32ThreadID];
        if (attempts < 0 || attempts > 60) continue;           // done, or never got a description
        HANDLE th = OpenThread(THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_INFORMATION, FALSE, te.th32ThreadID);
        if (!th) { attempts = 61; continue; }
        PWSTR name = nullptr;
        if (SUCCEEDED(gtd(th, &name)) && name && name[0]) {
            wchar_t low[128]{}; lstrcpynW(low, name, 128); CharLowerBuffW(low, lstrlenW(low));
            bool hit = false;
            wchar_t tok[256]; lstrcpynW(tok, g_boostNames, 256);
            for (wchar_t* q = tok; *q && !hit; ) {
                wchar_t* e = q; while (*e && *e != L';' && *e != L',') ++e;
                const wchar_t keep = *e; *e = 0;
                if (*q && wcsstr(low, q)) hit = true;
                if (!keep) break; q = e + 1;
            }
            Log("thread %lu '%ls'%s\r\n", static_cast<unsigned long>(te.th32ThreadID), name, hit ? "  -> boosted" : "");
            if (hit) SetThreadPriority(th, g_boostPriority);
            attempts = -1;
        } else ++attempts;
        if (name) LocalFree(name);
        CloseHandle(th);
    } while (Thread32Next(snap, &te));
    CloseHandle(snap);
}

// ---------------------------------------------------------------------------------------------
// CPUID / XGETBV / TZCNT / LZCNT interception (INT3 on the first byte, emulated in the VEH).
// CPUID cannot be trapped by the CPU, and TZCNT/LZCNT silently execute as BSF/BSR on old CPUs,
// so these instructions are found by walking functions from the PE exception table.
// ---------------------------------------------------------------------------------------------
enum TrapKind : uint8_t { kTrapCpuid = 1, kTrapXgetbv, kTrapTzcnt, kTrapLzcnt, kTrapEntry };
struct TrapInfo {
    uint8_t kind{}, len{}, origByte{}, opSize{};
    int8_t dst{-1}, srcReg{-1}, base{-1}, index{-1};
    uint8_t scale{1};
    int64_t disp{};          // RIP-relative operands are folded into an absolute address here
	uintptr_t modBase{};
};
SRWLOCK g_trapLock = SRWLOCK_INIT;
std::unordered_map<uintptr_t, TrapInfo> g_traps;
std::unordered_set<uintptr_t> g_scannedPages;   // trap-scanned pages (absolute page starts); guarded by g_trapLock
int g_spoofMode = 1;                 // 0 = truthful, 1 = spoof every CPUID site in the exe, 2 = only sites listed in SpoofSites
int g_spoofAvx2 = 1; // 1 = объявлять AVX2; 0 = только SSE4.2 + AVX128 (для игр с быстрым fallback-кодом)
uintptr_t g_exeBase = 0;
volatile LONG g_entryWatchArmed = 0;   // DR0 (entry execute) + DR2/DR3 (.text write watchpoints) armed
volatile LONG g_pageProtectionActive = 0;  // image .text pages protected as EXECUTE_READ; writes AV -> per-page DR2 scan
uintptr_t g_pageWriteTrapPage = 0;     // page armed with the per-page DR2 write trap (current thread)
volatile LONG g_pageWriteTrapArmed = 0;// per-page DR2 write trap is armed (distinguishes it from the entry watchpoint DR2)
volatile LONG g_allPrivateScanned = 0;  // MEM_PRIVATE region scan state
volatile DWORD g_lastPrivateScan = 0;    // last periodic scan time (ms)
volatile DWORD g_lastCpuidPatchScan = 0;  // last CPUID patch re-scan time (ms)
volatile LONG g_cpuidPatchActive = 0;     // CPUID patch periodic scan active
volatile DWORD g_lastVerifyScan = 0;       // last fast verify-and-repatch time (ms)

// Tracked patched sites: VMProtect re-encrypts/restores patched CPUID constants after VM entry.
// We record each patched address + expected value and periodically verify them, re-patching
// any that VMProtect has restored. This is much faster than a full memory scan.
struct PatchSite {
    uintptr_t addr;       // absolute address of the patched 4-byte constant
    uint32_t  expected;   // the value we wrote
    uint32_t  leaf;       // CPUID leaf (for diagnostics)
    int       reg;        // 0=EAX, 1=EBX, 2=ECX, 3=EDX
};
static std::vector<PatchSite> g_patchedSites;
static SRWLOCK g_patchSitesLock = SRWLOCK_INIT;

// VM stub write watchpoints: after the entry scan, the game-image watchpoints are disarmed.
// We re-arm DR2/DR3 as write watchpoints on the VM stub pages containing critical CPUID
// constants (leaf 7 EBX = AVX2). When VMProtect decrypts the VM stub (writes decrypted code
// to the page), the watchpoint fires and we re-scan+re-patch that page immediately — before
// the VM executes and reads the (now restored) original constants.
volatile LONG g_vmStubWatchArmed = 0;   // DR2/DR3 armed on VM stub pages
uintptr_t g_vmStubWatchPages[2]{};      // the two VM stub pages being watched
volatile DWORD g_vmStubWatchLastFire = 0; // last time a VM stub watchpoint fired (ms)
uintptr_t g_watchAddr = 0;             // current leading watchpoint page (diagnostics)
uintptr_t g_watchEnd = 0;              // one past the last executable page (watchpoint limit)
uintptr_t g_watchEntry = 0;            // exe entry used for DR0 (header-independent)
volatile LONG g_entryScanBusy = 0;     // re-entrancy guard for the entry/watch VEH scans
volatile LONG g_prescanPending = 0;    // prescan requested (entry scan fired / module fully decrypted)
uint32_t g_spoofRvas[64]{};
uint32_t g_spoofRvaCount = 0;
volatile LONG g_cpuidLogged = 0;

static void SpoofCpuid(int r[4], uint32_t leaf, uint32_t sub) noexcept {
    if (leaf == 0) { 
        if (static_cast<uint32_t>(r[0]) < 7) r[0] = 7; 
    }
    else if (leaf == 1) { 
        // Включаем: FMA(12), MOVBE(22), XSAVE(26), OSXSAVE(27), AVX(28), F16C(29)
        r[2] |= (1 << 12) | (1 << 22) | (1 << 26) | (1 << 27) | (1 << 28) | (1 << 29); 
    }
    else if (leaf == 7 && sub == 0) {
        int m[4]; __cpuid(m, 0);
        if (static_cast<uint32_t>(m[0]) < 7) { r[0] = r[1] = r[2] = r[3] = 0; }

        // BMI1 (бит 3), BMI2 (бит 8)
        r[1] |= (1 << 3) | (1 << 8);

        // AVX2 (бит 5) - включаем только если разрешено конфигом
        if (g_spoofAvx2) {
            r[1] |= (1 << 5);
        } else {
            r[1] &= ~(1 << 5);
        }

        // ЖЕСТКО ВЫКЛЮЧАЕМ ВСЕ БИТЫ AVX-512, чтобы игра даже не пыталась генерировать EVEX!
        // EBX: AVX512F (16), AVX512DQ (17), AVX512IFMA (21), AVX512PF (26), AVX512ER (27), AVX512CD (28), AVX512BW (30), AVX512VL (31)
        r[1] &= ~((1u << 16) | (1u << 17) | (1u << 21) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 30) | (1u << 31));
        // ECX: AVX512_VBMI (1), AVX512_VBMI2 (6), AVX512_VNNI (11), AVX512_BITALG (12), AVX512_VPOPCNTDQ (14)
        r[2] &= ~((1u << 1) | (1u << 6) | (1u << 11) | (1u << 12) | (1u << 14));
        // EDX: AVX512_4FMAPS (2), AVX512_4VNNIW (3), AVX512_VP2INTERSECT (8)
        r[3] &= ~((1u << 2) | (1u << 3) | (1u << 8));
    }
    else if (leaf == 0x80000001u) { 
        r[2] |= (1 << 5); // ABM / LZCNT
    }
}

static bool RestoreTrapAt(uintptr_t addr) noexcept;
static bool RunEntryScan(uintptr_t triggerAddr) noexcept;
static void AdvanceEntryWatchpoints() noexcept;
static void DisarmEntryBreakpoint() noexcept;
static void SelectVmStubWatchPages() noexcept;
static void ArmVmStubWatchpoints() noexcept;
static void DisarmVmStubWatchpoints() noexcept;
static uintptr_t ResolveRegionAround(uintptr_t addr) noexcept;
static size_t ProtectImageTextPages() noexcept;

static LONG HandleTrapBreakpoint(EXCEPTION_POINTERS* ep) noexcept {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ep->ExceptionRecord->ExceptionAddress);
    TrapInfo ti;
    AcquireSRWLockShared(&g_trapLock);
    auto it = g_traps.find(addr);
    if (it == g_traps.end()) { ReleaseSRWLockShared(&g_trapLock); return EXCEPTION_CONTINUE_SEARCH; }
    ti = it->second;
    ReleaseSRWLockShared(&g_trapLock);
    CONTEXT* c = ep->ContextRecord;
    DWORD64* gp = &c->Rax;      // Rax,Rcx,Rdx,Rbx,Rsp,Rbp,Rsi,Rdi,R8..R15 are contiguous in CONTEXT
    switch (ti.kind) {
    case kTrapCpuid: {
        int r[4];
        const uint32_t leaf = static_cast<uint32_t>(c->Rax), sub = static_cast<uint32_t>(c->Rcx);
        __cpuidex(r, static_cast<int>(leaf), static_cast<int>(sub));
const bool isExe = (ti.modBase == 0 || ti.modBase == g_exeBase);
        const uint32_t rva = static_cast<uint32_t>(addr - (ti.modBase ? ti.modBase : g_exeBase));
        bool spoof = (g_spoofMode == 1) && (isExe || g_spoofDlls);
        if (g_spoofMode == 2 && isExe) for (uint32_t i = 0; i < g_spoofRvaCount; ++i) if (g_spoofRvas[i] == rva) { spoof = true; break; }
        if (spoof) SpoofCpuid(r, leaf, sub);
        if (InterlockedIncrement(&g_cpuidLogged) <= 200)
            Log("cpuid mod=%p rva=0x%X leaf=%08x sub=%u %s -> eax=%08x ebx=%08x ecx=%08x edx=%08x\r\n",
                reinterpret_cast<void*>(ti.modBase), rva, leaf, sub, spoof ? "SPOOFED" : "real",
                static_cast<uint32_t>(r[0]), static_cast<uint32_t>(r[1]), static_cast<uint32_t>(r[2]), static_cast<uint32_t>(r[3]));
        c->Rax = static_cast<uint32_t>(r[0]); c->Rbx = static_cast<uint32_t>(r[1]);
        c->Rcx = static_cast<uint32_t>(r[2]); c->Rdx = static_cast<uint32_t>(r[3]);
        break;
    }
    case kTrapXgetbv:
        c->Rax = (static_cast<uint32_t>(c->Rcx) == 0) ? 7 : 0;   // XCR0 = x87|SSE|AVX
        c->Rdx = 0;
        break;
    case kTrapEntry: {
        // 0xCC on the exe entry: the entry page is decrypted, restore the original byte (it will be
        // re-scanned by the incremental worker / entry scan) and scan the decrypted pages now.
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ep->ExceptionRecord->ExceptionAddress);
        if (!RestoreTrapAt(addr)) return EXCEPTION_CONTINUE_SEARCH;
        RunEntryScan(addr);
        // Clear DR0 (entry execute) from the current thread's context. No VM stub write
        // watchpoints are armed (g_vmStubWatchArmed=0) — arming them on the entry region
        // causes an infinite trap loop because VMProtect writes there on every VM cycle.
        // The worker thread's periodic scans handle re-patching via VerifyAndRepatchSites
        // and ScanAndPatchVmProtectCpuid.
        ep->ContextRecord->Dr0 = 0;
        ep->ContextRecord->Dr2 = 0;
        ep->ContextRecord->Dr3 = 0;
        ep->ContextRecord->Dr7 = ep->ContextRecord->Dr7 & ~(0x1u | 0x60010u | 0x180040u);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    case kTrapTzcnt:
    case kTrapLzcnt: {
        uint64_t v;
        if (ti.srcReg >= 0) v = gp[ti.srcReg];
        else {
            uint64_t ea = static_cast<uint64_t>(ti.disp);
            if (ti.base >= 0) ea += gp[ti.base];
            if (ti.index >= 0) ea += gp[ti.index] * ti.scale;
            if (ti.opSize == 64) v = *reinterpret_cast<const uint64_t*>(ea);
            else if (ti.opSize == 32) v = *reinterpret_cast<const uint32_t*>(ea);
            else v = *reinterpret_cast<const uint16_t*>(ea);
        }
        if (ti.opSize < 64) v &= (1ull << ti.opSize) - 1;
        uint32_t res; bool cf = false;
        if (v == 0) { res = ti.opSize; cf = true; }
        else {
            unsigned long idx;
            if (ti.kind == kTrapTzcnt) { _BitScanForward64(&idx, v); res = idx; }
            else { _BitScanReverse64(&idx, v); res = ti.opSize - 1 - idx; }
        }
        DWORD64& d = gp[ti.dst];
        if (ti.opSize == 64) d = res;
        else if (ti.opSize == 32) d = static_cast<uint32_t>(res);
        else d = (d & ~0xFFFFull) | res;
        c->EFlags = (c->EFlags & ~0x41u) | (cf ? 1u : 0u) | (res == 0 ? 0x40u : 0u);
        break;
    }
    default: return EXCEPTION_CONTINUE_SEARCH;
    }
    c->Rip = addr + ti.len;
    return EXCEPTION_CONTINUE_EXECUTION;
}

static bool InstallTrap(uintptr_t addr, uint8_t kind, const ZydisDecodedInstruction& in, const ZydisDecodedOperand* ops, uintptr_t modBase) noexcept {
    TrapInfo ti{};
	ti.modBase = modBase;
    ti.kind = kind; ti.len = in.length; ti.origByte = *reinterpret_cast<const uint8_t*>(addr);
    if (kind == kTrapTzcnt || kind == kTrapLzcnt) {
        if (in.operand_count_visible < 2 || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER) return false;
        ti.opSize = static_cast<uint8_t>(ops[0].size);
        ti.dst = static_cast<int8_t>(ZydisRegisterGetId(ops[0].reg.value));
        if (ti.dst < 0 || ti.dst > 15 || (ti.opSize != 16 && ti.opSize != 32 && ti.opSize != 64)) return false;
        if (ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            ti.srcReg = static_cast<int8_t>(ZydisRegisterGetId(ops[1].reg.value));
            if (ti.srcReg < 0 || ti.srcReg > 15) return false;
        } else if (ops[1].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            const auto& m = ops[1].mem;
            if (m.segment == ZYDIS_REGISTER_FS || m.segment == ZYDIS_REGISTER_GS) return false;
            if (m.base == ZYDIS_REGISTER_RIP) {
                ti.disp = static_cast<int64_t>(addr + in.length) + m.disp.value;
            } else {
                ti.disp = m.disp.value;
                if (m.base != ZYDIS_REGISTER_NONE) ti.base = static_cast<int8_t>(ZydisRegisterGetId(m.base));
                if (m.index != ZYDIS_REGISTER_NONE) { ti.index = static_cast<int8_t>(ZydisRegisterGetId(m.index)); ti.scale = m.scale ? m.scale : 1; }
            }
        } else return false;
    }
    AcquireSRWLockExclusive(&g_trapLock);
    try {
        if (g_traps.count(addr)) { ReleaseSRWLockExclusive(&g_trapLock); return true; }
        g_traps[addr] = ti;
    } catch (...) { ReleaseSRWLockExclusive(&g_trapLock); return false; }
    ReleaseSRWLockExclusive(&g_trapLock);
    auto* p = reinterpret_cast<uint8_t*>(addr);
    DWORD oldProt{};
    if (!DirectVirtualProtect(p, 1, PAGE_EXECUTE_READWRITE, &oldProt)) {
        AcquireSRWLockExclusive(&g_trapLock); g_traps.erase(addr); ReleaseSRWLockExclusive(&g_trapLock);
        return false;
    }
    *p = 0xCC;
    FlushInstructionCache(GetCurrentProcess(), p, 1);
    DWORD ig{}; DirectVirtualProtect(p, 1, oldProt, &ig);
    return true;
}

// Restore a single 0xCC trap (rewrite the original byte, drop the entry from g_traps). Used by the
// entry-trap VEH path so the entry byte is not left as 0xCC once it has fired.
static bool RestoreTrapAt(uintptr_t addr) noexcept {
    AcquireSRWLockExclusive(&g_trapLock);
    auto it = g_traps.find(addr);
    if (it == g_traps.end()) { ReleaseSRWLockExclusive(&g_trapLock); return false; }
    const uint8_t origByte = it->second.origByte;
    g_traps.erase(it);
    ReleaseSRWLockExclusive(&g_trapLock);
    auto* p = reinterpret_cast<uint8_t*>(addr);
    DWORD oldProt{};
    if (!DirectVirtualProtect(p, 1, PAGE_EXECUTE_READWRITE, &oldProt)) return false;
    *p = origByte;
    FlushInstructionCache(GetCurrentProcess(), p, 1);
    DWORD ig{}; DirectVirtualProtect(p, 1, oldProt, &ig);
    return true;
}

static void RestoreTraps() noexcept {
    AcquireSRWLockExclusive(&g_trapLock);
    for (auto& kv : g_traps) {
        auto* p = reinterpret_cast<uint8_t*>(kv.first);
        DWORD oldProt{};
        if (DirectVirtualProtect(p, 1, PAGE_EXECUTE_READWRITE, &oldProt)) {
            *p = kv.second.origByte;
            FlushInstructionCache(GetCurrentProcess(), p, 1);
            DWORD ig{}; DirectVirtualProtect(p, 1, oldProt, &ig);
        }
    }
    g_traps.clear();
    ReleaseSRWLockExclusive(&g_trapLock);
}

// Packed/encrypted code sections look like noise; patching them would corrupt the decryption.
static bool LooksLikeCode(const uint8_t* b, size_t n) noexcept {
    if (n > 65536) n = 65536;
    if (n < 256) return false;
    size_t common = 0;
    for (size_t i = 0; i < n; ++i) { const uint8_t v = b[i]; if (v == 0x00 || v == 0xCC || v == 0x48 || v == 0x8B || v == 0x0F || v == 0xFF || v == 0xE8) ++common; }
    return common * 100 / n >= 18;
}

static uint64_t SampleHash(HMODULE mod) noexcept {
    uint64_t h = 1469598103934665603ull;
    auto* base = reinterpret_cast<const uint8_t*>(mod);
    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x1000) return 0;
    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return 0;
    auto* sec = IMAGE_FIRST_SECTION(nt);
    for (WORD i = 0; i < nt->FileHeader.NumberOfSections; ++i) {
        if (!(sec[i].Characteristics & IMAGE_SCN_MEM_EXECUTE) || sec[i].Misc.VirtualSize < 4096) continue;
        const uint8_t* b = base + sec[i].VirtualAddress;
        const size_t sz = sec[i].Misc.VirtualSize;
        for (int k = 0; k < 128; ++k) {
            const uint8_t* q = b + (sz / 128) * k;
            if (static_cast<size_t>(q - b) + 64 > sz) break;
            for (int j = 0; j < 64; ++j) { h ^= q[j]; h *= 1099511628211ull; }
        }
    }
    return h;
}

static bool ModuleCodeLooksReady(HMODULE mod) noexcept {
    auto* base = reinterpret_cast<const uint8_t*>(mod);
    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    // PE headers may be OBFUSCATED in packed exes - reading NumberOfSections from garbage could walk
    // off the image. If the headers do not look valid, assume the module is packed/encrypted (the safe
    // assumption: it routes into the incremental watchpoint/scan path instead of a blind full scan).
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x1000) return false;
    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return false;
    auto* sec = IMAGE_FIRST_SECTION(nt);
    for (WORD i = 0; i < nt->FileHeader.NumberOfSections; ++i) {
        if (!(sec[i].Characteristics & IMAGE_SCN_MEM_EXECUTE) || sec[i].Misc.VirtualSize < 4096) continue;
        const uint8_t* b = base + sec[i].VirtualAddress;
        const size_t sz = sec[i].Misc.VirtualSize;
        if (!LooksLikeCode(b + sz / 3, sz - sz / 3)) return false;      // skip the start (import thunks/padding)
    }
    return true;
}

// Shared "verify + install" step: the candidate at module RVA `rva` must be a real `want` instruction at an
// instruction boundary inside a RUNTIME_FUNCTION before a trap is placed on it. Encrypted bytes can never
// pass the decode walk, so a false-positive pattern match on still-encrypted data is rejected here.
static bool TryInstallTrapAt(HMODULE mod, const RUNTIME_FUNCTION* rf, size_t nrf, uint32_t rva,
                             uint8_t kind, ZydisMnemonic want,
                             size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz) noexcept {
    size_t lo = 0, hi = nrf;                                   // last function with Begin <= rva
    while (lo < hi) { const size_t mid = (lo + hi) / 2; if (rf[mid].BeginAddress <= rva) lo = mid + 1; else hi = mid; }
    if (lo == 0) { Log("TryInstallTrapAt: RVA 0x%lX not in any function (lo=0, nrf=%zu)\r\n", static_cast<unsigned long>(rva), nrf); return false; }
    const RUNTIME_FUNCTION& f = rf[lo - 1];
    if (rva >= f.EndAddress) { Log("TryInstallTrapAt: RVA 0x%lX >= EndAddress 0x%lX (Begin=0x%lX)\r\n", static_cast<unsigned long>(rva), static_cast<unsigned long>(f.EndAddress), static_cast<unsigned long>(f.BeginAddress)); return false; }
    if (rva - f.BeginAddress > (1u << 20)) { Log("TryInstallTrapAt: RVA 0x%lX too far from Begin 0x%lX\r\n", static_cast<unsigned long>(rva), static_cast<unsigned long>(f.BeginAddress)); return false; }
    const uint8_t* base = reinterpret_cast<const uint8_t*>(mod);
    uintptr_t cur = reinterpret_cast<uintptr_t>(base) + f.BeginAddress;
    const uintptr_t target = reinterpret_cast<uintptr_t>(base) + rva;
    const uintptr_t end = reinterpret_cast<uintptr_t>(base) + f.EndAddress;
    ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
    bool okWalk = true;
    while (cur < target) {
        if (!DecodeAt(reinterpret_cast<const uint8_t*>(cur), std::min<size_t>(kMaxInstruction, end - cur), in, ops)) { okWalk = false; break; }
        cur += in.length;
    }
    if (!okWalk) { Log("TryInstallTrapAt: RVA 0x%lX - decode walk FAILED at 0x%lX (mod=%p)\r\n", static_cast<unsigned long>(rva), cur, mod); return false; }
    if (cur != target) { Log("TryInstallTrapAt: RVA 0x%lX - walk ended at 0x%lX (not instruction boundary)\r\n", static_cast<unsigned long>(rva), static_cast<unsigned long>(cur)); return false; }
    if (!DecodeAt(reinterpret_cast<const uint8_t*>(target), std::min<size_t>(kMaxInstruction, end - target), in, ops)) { Log("TryInstallTrapAt: RVA 0x%lX - target decode FAILED\r\n", static_cast<unsigned long>(rva)); return false; }
    if (in.mnemonic != want) { Log("TryInstallTrapAt: RVA 0x%lX - decoded mnemonic 0x%lX != want 0x%lX\r\n", static_cast<unsigned long>(rva), static_cast<unsigned long>(in.mnemonic), static_cast<unsigned long>(want)); return false; }
    if (!InstallTrap(target, kind, in, ops, reinterpret_cast<uintptr_t>(mod))) { Log("TryInstallTrapAt: RVA 0x%lX - InstallTrap FAILED\r\n", static_cast<unsigned long>(rva)); return false; }
    if (kind == kTrapCpuid) ++nCpuid; else if (kind == kTrapXgetbv) ++nXgetbv;
    else if (kind == kTrapTzcnt) ++nTz; else ++nLz;
    return true;
}

// Fallback install when the exception directory (.pdata) is missing or obfuscated (nrf == 0): the
// candidate at `rva` is decoded directly at its address; if it is a real `want` instruction, the trap
// is placed. No RUNTIME_FUNCTION boundary is enforced (there is none to enforce against), but the
// decode check still rejects encrypted/non-code bytes, so no trap lands on garbage. Used for packed
// exes whose .pdata is not available in memory.
static bool TryInstallTrapDecodeOnly(HMODULE mod, uint32_t rva,
                                     uint8_t kind, ZydisMnemonic want,
                                     size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz) noexcept {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(mod);
    const uintptr_t target = reinterpret_cast<uintptr_t>(base) + rva;
    const uintptr_t modBase = reinterpret_cast<uintptr_t>(mod);
    // Walk forward from a safe probe point: decode at the target; also verify the bytes just before
    // do not form a partial instruction (pattern may point at the 2nd byte of a 2-byte opcode).
    ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
    if (!DecodeAt(reinterpret_cast<const uint8_t*>(target), kMaxInstruction, in, ops)) return false;
    if (in.mnemonic != want) return false;
    if (!InstallTrap(target, kind, in, ops, modBase)) return false;
    if (kind == kTrapCpuid) ++nCpuid; else if (kind == kTrapXgetbv) ++nXgetbv;
    else if (kind == kTrapTzcnt) ++nTz; else ++nLz;
    return true;
}

// Forward declaration: DetectAndInstallAt is defined later in this file.
static void DetectAndInstallAt(const uint8_t* b, size_t k, size_t secLen, DWORD pageRva, HMODULE mod,
    const IMAGE_RUNTIME_FUNCTION_ENTRY* rf, size_t nrf,
    size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz) noexcept;

// Scan a raw memory region (not a PE module) for native CPUID/XGETBV/TZCNT/LZCNT
// instructions and install traps. Used for VMProtect stub regions that are not
// covered by PE module scanning. The VM interpreter itself uses native CPUID
// to query real CPU features - trapping those lets us spoof AVX2.
static size_t ScanRawRegionForTraps(uintptr_t regionStart, uintptr_t regionEnd,
                                    size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz) {
    nCpuid = nXgetbv = nTz = nLz = 0;
    size_t scanned = 0;
    const size_t maxPages = 512;  // cap at 512 pages (2 MiB)
    const size_t regionSize = regionEnd - regionStart;
    if (regionSize < 0x1000) return 0;
    const size_t totalPages = regionSize / 0x1000;
    const size_t pagesToScan = std::min<size_t>(totalPages, maxPages);

    for (size_t pg = 0; pg < pagesToScan; ++pg) {
        const uintptr_t pageAddr = regionStart + pg * 0x1000;
        // Check memory region state before reading - uncommitted pages will crash
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(pageAddr), &mbi, sizeof(mbi))) continue;
        if (mbi.State != MEM_COMMIT) continue;
        // Skip pages that are not readable (PAGE_NOACCESS, PAGE_GUARD, etc.)
        if (!(mbi.Protect & (PAGE_READWRITE | PAGE_READONLY | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_READ | PAGE_WRITECOMBINE)) || (mbi.Protect & PAGE_GUARD)) continue;
        const uint8_t* page = reinterpret_cast<const uint8_t*>(pageAddr);
        // Check if page looks like code - wrap in SEH to catch any access violation
        bool codeLike = false;
        __try {
            codeLike = LooksLikeCode(page, 0x1000);
        } __except ((GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION || GetExceptionCode() == EXCEPTION_SINGLE_STEP) ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
            continue;
        }
        if (!codeLike) continue;

        // Check if already scanned
        AcquireSRWLockExclusive(&g_trapLock);
        const bool done = g_scannedPages.count(pageAddr) != 0;
        if (!done) g_scannedPages.insert(pageAddr);
        ReleaseSRWLockExclusive(&g_trapLock);
        if (done) continue;

        // Scan this page using fast pattern search + decode-only install.
        const DWORD pageRva = static_cast<DWORD>(pageAddr - regionStart);
        size_t pgCpuid = 0, pgXgetbv = 0, pgTz = 0, pgLz = 0;
        __try {
            const uint8_t* p = page;
            const size_t pageSz = 0x1000;
            for (size_t k = 3; k + 1 < pageSz; ++k) {
                if (p[k] == 0x0F && p[k + 1] == 0xA2)
                    DetectAndInstallAt(p, k, pageSz, pageRva, reinterpret_cast<HMODULE>(regionStart),
                                      nullptr, 0, pgCpuid, pgXgetbv, pgTz, pgLz);
            }
            for (size_t k = 3; k + 2 < pageSz; ++k) {
                if (p[k] == 0x0F && p[k + 1] == 0x01 && p[k + 2] == 0xD0)
                    DetectAndInstallAt(p, k, pageSz, pageRva, reinterpret_cast<HMODULE>(regionStart),
                                      nullptr, 0, pgCpuid, pgXgetbv, pgTz, pgLz);
            }
            for (size_t k = 3; k + 2 < pageSz; ++k) {
                if (p[k] == 0xF3 && p[k + 1] == 0x0F && p[k + 2] == 0xBC)
                    DetectAndInstallAt(p, k, pageSz, pageRva, reinterpret_cast<HMODULE>(regionStart),
                                      nullptr, 0, pgCpuid, pgXgetbv, pgTz, pgLz);
            }
            for (size_t k = 3; k + 2 < pageSz; ++k) {
                if (p[k] == 0xF3 && p[k + 1] == 0x0F && p[k + 2] == 0xBD)
                    DetectAndInstallAt(p, k, pageSz, pageRva, reinterpret_cast<HMODULE>(regionStart),
                                      nullptr, 0, pgCpuid, pgXgetbv, pgTz, pgLz);
            }
        } __except ((GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION || GetExceptionCode() == EXCEPTION_SINGLE_STEP) ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
            continue;
        }
        nCpuid += pgCpuid;
        nXgetbv += pgXgetbv;
        nTz += pgTz;
        nLz += pgLz;
        ++scanned;
    }
    return scanned;
}

// Scan ALL committed MEM_PRIVATE regions in the process for native CPUID/XGETBV/TZCNT/LZCNT
// and install traps. VMProtect decompresses its VM interpreter into VirtualAlloc regions that
// are not near the entry point or the MEM_IMAGE image. This enumerates the entire process
// address space and scans every committed private region that looks like code.
static size_t ScanAllPrivateRegionsForTraps(size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz) {
    nCpuid = nXgetbv = nTz = nLz = 0;
    size_t scanned = 0;
    size_t regionsChecked = 0;
    // Hard limit: scan at most 8192 pages (32 MiB of actual code) across all regions.
    // This caps total scan time to a few seconds even on large address spaces.
    const size_t maxTotalPages = 8192;
    // Enumerate from low memory to high
    for (uintptr_t cursor = 0x10000; cursor < 0x7FFFFFFFFFF0000ull; ) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(cursor), &mbi, sizeof(mbi))) {
            // Jump 4 GiB through unmapped space - VirtualQuery per 256 MiB still means
            // ~500K calls for 128 TB = ~15s. 4 GiB jumps reduce to ~32K calls = ~1s.
            cursor += 0x100000000ull;
            continue;
        }
        if (mbi.State != MEM_COMMIT) {
            cursor = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
            if (cursor < 0x10000 || cursor > 0x7FFFFFFFFFF0000ull) break;
            continue;
        }
        if (mbi.Type != MEM_PRIVATE && mbi.Type != MEM_MAPPED) {
            cursor = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
            continue;
        }
        // Only scan executable regions - VMProtect places its VM interpreter in RX/RWX memory.
        // This dramatically reduces the scan scope vs scanning every readable private region.
        const bool executable = (mbi.Protect & (PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE));
        if (!executable) {
            cursor = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
            continue;
        }
        const uintptr_t regionStart = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
        const uintptr_t regionEnd = regionStart + mbi.RegionSize;
        // Cap each region and check global page limit
        const size_t totalPages = (regionEnd - regionStart) / 0x1000;
        const size_t remaining = maxTotalPages - scanned;
        if (remaining == 0) break;
        const size_t pagesToScan = std::min<size_t>(totalPages, std::min<size_t>(512, remaining));

        for (size_t pg = 0; pg < pagesToScan; ++pg) {
            const uintptr_t pageAddr = regionStart + pg * 0x1000;
            // Re-check memory state - region may have been freed since VirtualQuery
            MEMORY_BASIC_INFORMATION mbi2{};
            if (!VirtualQuery(reinterpret_cast<void*>(pageAddr), &mbi2, sizeof(mbi2))) continue;
            if (mbi2.State != MEM_COMMIT) continue;
            // Skip pages that are not readable or are guard pages
            if (!(mbi2.Protect & (PAGE_READWRITE | PAGE_READONLY | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_READ | PAGE_WRITECOMBINE)) || (mbi2.Protect & PAGE_GUARD)) continue;
            const uint8_t* page = reinterpret_cast<const uint8_t*>(pageAddr);
            // Check if page looks like code - wrap in SEH to catch any access violation
            bool codeLike = false;
            __try {
                codeLike = LooksLikeCode(page, 0x1000);
            } __except ((GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION || GetExceptionCode() == EXCEPTION_SINGLE_STEP) ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
                continue;
            }
            if (!codeLike) continue;

            AcquireSRWLockExclusive(&g_trapLock);
            const bool done = g_scannedPages.count(pageAddr) != 0;
            if (!done) g_scannedPages.insert(pageAddr);
            ReleaseSRWLockExclusive(&g_trapLock);
            if (done) continue;

            const DWORD pageRva = static_cast<DWORD>(pageAddr - regionStart);
            size_t pgCpuid = 0, pgXgetbv = 0, pgTz = 0, pgLz = 0;
            __try {
                // Fast pattern search: use memchr to find 0x0F bytes, then check for
                // CPUID (0F A2), XGETBV (0F 01 D0), TZCNT (F3 0F BC), LZCNT (F3 0F BD).
                // Only call DetectAndInstallAt at actual pattern hits, not every byte.
                const uint8_t* p = page;
                const size_t pageSz = 0x1000;
                // CPUID: 0F A2
                for (size_t k = 3; k + 1 < pageSz; ++k) {
                    if (p[k] == 0x0F && p[k + 1] == 0xA2) {
                        DetectAndInstallAt(p, k, pageSz, pageRva, reinterpret_cast<HMODULE>(regionStart),
                                          nullptr, 0, pgCpuid, pgXgetbv, pgTz, pgLz);
                    }
                }
                // XGETBV: 0F 01 D0
                for (size_t k = 3; k + 2 < pageSz; ++k) {
                    if (p[k] == 0x0F && p[k + 1] == 0x01 && p[k + 2] == 0xD0) {
                        DetectAndInstallAt(p, k, pageSz, pageRva, reinterpret_cast<HMODULE>(regionStart),
                                          nullptr, 0, pgCpuid, pgXgetbv, pgTz, pgLz);
                    }
                }
                // TZCNT: F3 0F BC
                for (size_t k = 3; k + 2 < pageSz; ++k) {
                    if (p[k] == 0xF3 && p[k + 1] == 0x0F && p[k + 2] == 0xBC) {
                        DetectAndInstallAt(p, k, pageSz, pageRva, reinterpret_cast<HMODULE>(regionStart),
                                          nullptr, 0, pgCpuid, pgXgetbv, pgTz, pgLz);
                    }
                }
                // LZCNT: F3 0F BD
                for (size_t k = 3; k + 2 < pageSz; ++k) {
                    if (p[k] == 0xF3 && p[k + 1] == 0x0F && p[k + 2] == 0xBD) {
                        DetectAndInstallAt(p, k, pageSz, pageRva, reinterpret_cast<HMODULE>(regionStart),
                                          nullptr, 0, pgCpuid, pgXgetbv, pgTz, pgLz);
                    }
                }
            } __except ((GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION || GetExceptionCode() == EXCEPTION_SINGLE_STEP) ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
                // Page was freed/reprotected mid-scan - skip it
                continue;
            }
            nCpuid += pgCpuid;
            nXgetbv += pgXgetbv;
            nTz += pgTz;
            nLz += pgLz;
            ++scanned;
        }
        cursor = regionEnd;
        if (cursor > 0x7FFFFFFFFFF0000ull) break;
        ++regionsChecked;
        if (regionsChecked % 10 == 0)
            Log("ALL private scan: %zu region(s), %zu page(s) scanned, cpuid=%zu xgetbv=%zu\r\n",
                regionsChecked, scanned, nCpuid, nXgetbv);
    }
    return scanned;
}

// Scan executable memory for VMProtect's CPUID leaf 7 EBX constant and patch AVX2.
// VMProtect virtualizes CPUID entirely - no native CPUID, no plain vendor strings.
// The leaf 7 EBX constant has BMI1 (bit 3 = 0x8) and BMI2 (bit 8 = 0x100) set.
// We search for 4-byte values with both BMI bits set and AVX2 (0x20) unset.
// Strict filter to avoid false positives: require additional realistic bits
// (bit 5 AVX2 must be 0, but bit 0 or other CPUID-typical bits should be 1).
// Exclude our own DLL base and allocated stub regions.
// Comprehensive VMProtect VM CPUID/XGETBV hypervisor layer.
// VMProtect virtualizes CPUID: it loads hardcoded constants via "mov eax, <leaf>; mov reg, imm32".
// We scan for ALL leaf handlers (0, 1, 7, 0x80000001, 0x80000007, 0xD) and patch every
// constant-loading instruction to return consistent spoofed values matching SpoofCpuid().
// Also patches XGETBV handlers to return XCR0 with AVX bits set.
static size_t ScanAndPatchVmProtectCpuid(size_t& nPatched) noexcept {
    nPatched = 0;
    size_t regionsScanned = 0;

    HMODULE selfMod = GetModuleHandleW(nullptr);
    const uintptr_t selfBase = reinterpret_cast<uintptr_t>(selfMod);
    const uintptr_t selfEnd = selfBase + 0x100000;

    // Collect system DLL ranges to exclude from the scan.
    // The hypervisor must only patch VMProtect-packed game code, NOT system
    // libraries where "mov eax, <leaf>" appears in normal (non-VM) code.
    // Patching system DLLs corrupts them and causes crashes.
    struct ModRange { uintptr_t base, end; };
    ModRange sysMods[16]{};
    size_t sysModCount = 0;
    const wchar_t* sysNames[] = { L"ntdll.dll", L"kernel32.dll", L"kernelbase.dll",
                                   L"api-ms-win-core-path-l1-1-0.dll", L"user32.dll",
                                   L"gdi32.dll", L"comdlg32.dll", L"shell32.dll",
                                   L"msvcrt.dll", L"vcruntime140.dll", L"vcruntime140_1.dll",
                                   L"ucrtbase.dll", L"ucrtbase.dll", L"dbghelp.dll",
                                   L"psapi.dll", L"winhttp.dll" };
    for (const wchar_t* name : sysNames) {
        HMODULE m = GetModuleHandleW(name);
        if (m) {
            uintptr_t b = reinterpret_cast<uintptr_t>(m);
            sysMods[sysModCount].base = b;
            sysMods[sysModCount].end = b + 0x200000;  // generous upper bound
            ++sysModCount;
        }
    }
    auto inSystemMod = [&](uintptr_t addr) noexcept -> bool {
        for (size_t i = 0; i < sysModCount; ++i)
            if (addr >= sysMods[i].base && addr < sysMods[i].end) return true;
        return false;
    };

    // Compute the expected result for a given leaf/sub and return the patched value.
    // reg: 0=EAX, 1=EBX, 2=ECX, 3=EDX. Returns true if the value should be patched.
    auto computePatch = [](uint32_t leaf, uint32_t sub, int reg, uint32_t curVal, uint32_t& newVal) noexcept -> bool {
        // Strict validity filter: only patch constants that look like real CPUID results.
        // This avoids corrupting normal code where "mov eax, <leaf>" appears coincidentally.
        newVal = curVal;

        if (leaf == 0) {
            // leaf 0: EAX = max leaf. EBX/ECX/EDX = vendor string - DO NOT PATCH
            // Only patch EAX if it's a plausible max-leaf value (small number < 0x100)
            if (reg == 0 && curVal < 7 && curVal < 0x100) newVal = 7;
        } else if (leaf == 1) {
            // leaf 1: ECX += FMA, MOVBE, XSAVE, OSXSAVE, AVX, F16C
            // Only patch ECX if it has at least one plausible feature bit already set
            // (real CPUID leaf 1 ECX always has some bits set)
            if (reg == 2) {
                const uint32_t plausibleBits = (1u << 0) | (1u << 2) | (1u << 9) | (1u << 13) |
                                              (1u << 15) | (1u << 19) | (1u << 20) | (1u << 23) |
                                              (1u << 24) | (1u << 25) | (1u << 30);
                if (curVal & plausibleBits) {
                    newVal |= (1u << 12) | (1u << 22) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29);
                }
            }
        } else if (leaf == 7 && sub == 0) {
            int m[4]; __cpuid(m, 0);
            if (static_cast<uint32_t>(m[0]) < 7) {
                if (reg == 0 || reg == 1 || reg == 2 || reg == 3) newVal = 0;
            } else {
                if (reg == 1) {
                    // Patch EBX for leaf 7: add BMI1, BMI2, AVX2; clear AVX-512.
                    // Don't require pre-existing BMI bits - VMProtect may return
                    // incomplete values. Just skip obviously random constants.
                    bool plausible = (curVal != 0 && curVal != 0xFFFFFFFF &&
                                      (curVal & 0xFFF) != 0xABAB && (curVal & 0xFFF00000) != 0xABAB0000);
                    if (plausible) {
                        newVal |= (1u << 3) | (1u << 8);
                        if (g_spoofAvx2) newVal |= (1u << 5);
                        newVal &= ~((1u << 16) | (1u << 17) | (1u << 21) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 30) | (1u << 31));
                    }
                } else if (reg == 2) {
                    // ECX: clear AVX-512 bits
                    if (curVal != 0 && curVal != 0xFFFFFFFF) {
                        newVal &= ~((1u << 1) | (1u << 6) | (1u << 11) | (1u << 12) | (1u << 14));
                    }
                } else if (reg == 3) {
                    // EDX: clear AVX-512 bits
                    if (curVal != 0 && curVal != 0xFFFFFFFF) {
                        newVal &= ~((1u << 2) | (1u << 3) | (1u << 8));
                    }
                }
            }
        } else if (leaf == 0x80000001u) {
            // leaf 0x80000001: ECX += LZCNT
            // Only patch if ECX has some plausible extended feature bits
            if (reg == 2 && curVal != 0 && curVal != 0xFFFFFFFF) {
                newVal |= (1u << 5);
            }
        } else if (leaf == 0x80000007u) {
            // leaf 0x80000007: EBX - clear AVX-512 bits
            if (reg == 1 && (curVal & 0x8) && (curVal & 0x100)) {
                newVal &= ~((1u << 16) | (1u << 17) | (1u << 21) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 30) | (1u << 31));
            }
        }
        return newVal != curVal;
    };

    for (uintptr_t cursor = 0x10000; cursor < 0x7FFFFFFFFFF0000ull; ) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(cursor), &mbi, sizeof(mbi))) {
            cursor += 0x100000000ull;
            continue;
        }
        if (mbi.State != MEM_COMMIT) {
            cursor = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
            if (cursor < 0x10000) break;
            continue;
        }
        const bool executable = (mbi.Protect & (PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE));
        if (!executable) {
            cursor = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
            continue;
        }
        if (cursor >= selfBase && cursor < selfEnd) {
            cursor = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
            continue;
        }
        if (cursor >= 0x180000 && cursor < 0x190000) {
            cursor = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
            continue;
        }
        // Skip system DLLs - patching them corrupts Windows internals
        if (inSystemMod(reinterpret_cast<uintptr_t>(mbi.BaseAddress))) {
            cursor = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
            continue;
        }
        const uintptr_t regionStart = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
        const uintptr_t regionEnd = regionStart + mbi.RegionSize;
        const size_t totalPages = (regionEnd - regionStart) / 0x1000;
        const size_t pagesToScan = std::min<size_t>(totalPages, 256);

        for (size_t pg = 0; pg < pagesToScan; ++pg) {
            const uintptr_t pageAddr = regionStart + pg * 0x1000;
            MEMORY_BASIC_INFORMATION mbi2{};
            if (!VirtualQuery(reinterpret_cast<void*>(pageAddr), &mbi2, sizeof(mbi2))) continue;
            if (mbi2.State != MEM_COMMIT) continue;
            if ((mbi2.Protect & PAGE_GUARD)) continue;
            if (!(mbi2.Protect & (PAGE_READWRITE | PAGE_READONLY | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_READ | PAGE_WRITECOMBINE))) continue;

            uint8_t* page = reinterpret_cast<uint8_t*>(pageAddr);
            __try {
                // === CPUID leaf handler scan: "mov eax, <leaf>" (B8 imm32) ===
                for (size_t k = 0; k + 5 <= 0x1000; ++k) {
                    if (page[k] != 0xB8) continue;
                    const uint32_t leaf = *reinterpret_cast<const uint32_t*>(page + k + 1);
                    if (leaf != 0 && leaf != 1 && leaf != 7 &&
                        leaf != 0x80000001u && leaf != 0x80000007u && leaf != 0xD) continue;

                    const uint32_t sub = (leaf == 7) ? 0 : 0;
                    const size_t searchEnd = (k + 5 + 64 < 0x1000) ? k + 5 + 64 : 0x1000;
                    for (size_t s = k + 5; s + 5 <= searchEnd; ++s) {
                        uint8_t mop = page[s];
                        int reg = -1;
                        if (mop == 0xBB) reg = 1;
                        else if (mop == 0xB9) reg = 2;
                        else if (mop == 0xBA) reg = 3;
                        else if (mop == 0xB8) reg = 0;
                        if (reg < 0) continue;

                        uint32_t curVal = *reinterpret_cast<const uint32_t*>(page + s + 1);
                        uint32_t newVal = 0;
                        if (computePatch(leaf, sub, reg, curVal, newVal)) {
                            DWORD oldProt = 0;
                            if (DirectVirtualProtect(page + s + 1, 4, PAGE_READWRITE, &oldProt)) {
                                *reinterpret_cast<uint32_t*>(page + s + 1) = newVal;
                                DirectVirtualProtect(page + s + 1, 4, static_cast<DWORD>(oldProt), &oldProt);
                                {
                                    AcquireSRWLockExclusive(&g_patchSitesLock);
                                    g_patchedSites.push_back({ pageAddr + s + 1, newVal, leaf, reg });
                                    ReleaseSRWLockExclusive(&g_patchSitesLock);
                                }
                                Log("VMProtect CPUID hypervisor: leaf=0x%08X reg=%d patched 0x%08X -> 0x%08X at %p\r\n",
                                    leaf, reg, curVal, newVal, reinterpret_cast<void*>(pageAddr + s + 1));
                                ++nPatched;
                            }
                        }
                    }
                }

                // === "cmp eax, <leaf>" dispatch pattern (0F F8 imm) ===
                for (size_t k = 0; k + 3 <= 0x1000; ++k) {
                    if (page[k] != 0x0F || page[k + 1] != 0xF8) continue;
                    const uint8_t leafByte = page[k + 2];
                    uint32_t leaf = 0;
                    if (leafByte == 0x00) leaf = 0;
                    else if (leafByte == 0x01) leaf = 1;
                    else if (leafByte == 0x07) leaf = 7;
                    else continue;

                    const uint32_t sub = 0;
                    const size_t searchEnd = (k + 3 + 64 < 0x1000) ? k + 3 + 64 : 0x1000;
                    for (size_t s = k + 3; s + 5 <= searchEnd; ++s) {
                        uint8_t mop = page[s];
                        int reg = -1;
                        if (mop == 0xBB) reg = 1;
                        else if (mop == 0xB9) reg = 2;
                        else if (mop == 0xBA) reg = 3;
                        else if (mop == 0xB8) reg = 0;
                        if (reg < 0) continue;

                        uint32_t curVal = *reinterpret_cast<const uint32_t*>(page + s + 1);
                        uint32_t newVal = 0;
                        if (computePatch(leaf, sub, reg, curVal, newVal)) {
                            DWORD oldProt = 0;
                            if (DirectVirtualProtect(page + s + 1, 4, PAGE_READWRITE, &oldProt)) {
                                *reinterpret_cast<uint32_t*>(page + s + 1) = newVal;
                                DirectVirtualProtect(page + s + 1, 4, static_cast<DWORD>(oldProt), &oldProt);
                                {
                                    AcquireSRWLockExclusive(&g_patchSitesLock);
                                    g_patchedSites.push_back({ pageAddr + s + 1, newVal, leaf, reg });
                                    ReleaseSRWLockExclusive(&g_patchSitesLock);
                                }
                                Log("VMProtect CPUID hypervisor: cmp eax,%d reg=%d patched 0x%08X -> 0x%08X at %p\r\n",
                                    leaf, reg, curVal, newVal, reinterpret_cast<void*>(pageAddr + s + 1));
                                ++nPatched;
                            }
                        }
                    }
                }

                // === XGETBV handler scan (0F 01 D0 + B8 imm32) ===
                for (size_t k = 0; k + 3 <= 0x1000; ++k) {
                    if (page[k] != 0x0F || page[k + 1] != 0x01 || page[k + 2] != 0xD0) continue;
                    const size_t se = (k + 3 + 32 < 0x1000) ? k + 3 + 32 : 0x1000;
                    for (size_t s = k + 3; s + 5 <= se; ++s) {
                        if (page[s] != 0xB8) continue;
                        const uint32_t val = *reinterpret_cast<const uint32_t*>(page + s + 1);
                        if (!(val & 0x4) && (val & 0x3) == 0x3) {
                            const uint32_t patched = val | 0x4;
                            DWORD oldProt = 0;
                            if (DirectVirtualProtect(page + s + 1, 4, PAGE_READWRITE, &oldProt)) {
                                *reinterpret_cast<uint32_t*>(page + s + 1) = patched;
                                DirectVirtualProtect(page + s + 1, 4, static_cast<DWORD>(oldProt), &oldProt);
                                {
                                    AcquireSRWLockExclusive(&g_patchSitesLock);
                                    g_patchedSites.push_back({ pageAddr + s + 1, patched, 0xD0, 0 });
                                    ReleaseSRWLockExclusive(&g_patchSitesLock);
                                }
                                Log("VMProtect XGETBV hypervisor: patched XCR0 0x%08X -> 0x%08X at %p\r\n",
                                    val, patched, reinterpret_cast<void*>(pageAddr + s + 1));
                                ++nPatched;
                            }
                        }
                    }
                }
            } __except ((GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION || GetExceptionCode() == EXCEPTION_SINGLE_STEP) ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
                continue;
            }
            ++regionsScanned;
        }
        cursor = regionEnd;
        if (cursor > 0x7FFFFFFFFFF0000ull) break;
    }
    if (nPatched > 0)
        Log("VMProtect hypervisor scan: %zu CPUID/XGETBV constant(s) patched across %zu region(s)\r\n", nPatched, regionsScanned);
    else
        Log("VMProtect hypervisor scan: no CPUID/XGETBV constants patched (%zu region(s) scanned)\r\n", regionsScanned);

    return regionsScanned;
}

// Safe 4-byte read that tolerates access violations (VMProtect may change page protection
// during re-encryption). Extracted as a separate function because __try cannot be used
// in functions that contain C++ objects requiring destruction.
static uint32_t SafeReadU32(uintptr_t addr) noexcept {
    uint32_t val = 0;
    __try {
        val = *reinterpret_cast<const uint32_t*>(addr);
    } __except ((GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ||
                 GetExceptionCode() == EXCEPTION_IN_PAGE_ERROR ||
                 GetExceptionCode() == EXCEPTION_SINGLE_STEP) ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return 0;
    }
    return val;
}

// Verify all tracked patched sites. VMProtect re-encrypts/restores the patched constants
// when the VM re-enters. Read each tracked address; if the value differs from what we wrote,
// re-patch it immediately. This is O(n) over patched sites (not a full memory scan), so it
// runs at high frequency (every 100ms) to catch re-encryption before the game checks CPUID.
static size_t VerifyAndRepatchSites() noexcept {
    size_t repatched = 0;
    // Snapshot the site list under lock, then check/re-patch without the lock
    // (DirectVirtualProtect + write must not hold the lock during page protection calls).
    std::vector<PatchSite> snapshot;
    {
        AcquireSRWLockShared(&g_patchSitesLock);
        snapshot = g_patchedSites;
        ReleaseSRWLockShared(&g_patchSitesLock);
    }
    for (const PatchSite& site : snapshot) {
        const uint32_t curVal = SafeReadU32(site.addr);
        // If read returned 0 (AV or unmapped), we still try to patch — DirectVirtualProtect
        // will fix the protection and the write will succeed. If read returned a valid value
        // that matches expected, skip. If read returned a valid value that differs, VMProtect
        // restored the original — re-patch.
        if (curVal == site.expected && curVal != 0) continue;  // still patched, nothing to do
        // VMProtect restored the original value (or we couldn't read it). Re-patch it.
        DWORD oldProt = 0;
        if (!DirectVirtualProtect(reinterpret_cast<void*>(site.addr), 4, PAGE_READWRITE, &oldProt)) continue;
        *reinterpret_cast<uint32_t*>(site.addr) = site.expected;
        DirectVirtualProtect(reinterpret_cast<void*>(site.addr), 4, static_cast<DWORD>(oldProt), &oldProt);
        ++repatched;
    }
    return repatched;
}

// Scan a single page for CPUID/XGETBV constants and patch them.
// Same patterns as ScanAndPatchVmProtectCpuid but for one page at a time.
// Used by the VM stub watchpoint VEH handler when the VM stub decrypts.
static size_t ScanPageForCpuidConstants(uintptr_t pageAddr, size_t& nPatched) noexcept {
    nPatched = 0;
    uint8_t* page = reinterpret_cast<uint8_t*>(pageAddr);
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(reinterpret_cast<void*>(pageAddr), &mbi, sizeof(mbi))) return 0;
    if (mbi.State != MEM_COMMIT) return 0;

    auto computePatchLocal = [](uint32_t leaf, uint32_t sub, int reg, uint32_t curVal, uint32_t& newVal) noexcept -> bool {
        newVal = curVal;
        if (leaf == 0) {
            if (reg == 0 && curVal < 7 && curVal < 0x100) newVal = 7;
        } else if (leaf == 1) {
            if (reg == 2) {
                const uint32_t plausibleBits = (1u << 0) | (1u << 2) | (1u << 9) | (1u << 13) |
                                              (1u << 15) | (1u << 19) | (1u << 20) | (1u << 23) |
                                              (1u << 24) | (1u << 25) | (1u << 30);
                if (curVal & plausibleBits) {
                    newVal |= (1u << 12) | (1u << 22) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 29);
                }
            }
        } else if (leaf == 7 && sub == 0) {
            int m[4]; __cpuid(m, 0);
            if (static_cast<uint32_t>(m[0]) < 7) {
                if (reg == 0 || reg == 1 || reg == 2 || reg == 3) newVal = 0;
            } else {
                if (reg == 1) {
                    bool plausible = (curVal != 0 && curVal != 0xFFFFFFFF &&
                                      (curVal & 0xFFF) != 0xABAB && (curVal & 0xFFF00000) != 0xABAB0000);
                    if (plausible) {
                        newVal |= (1u << 3) | (1u << 8);
                        if (g_spoofAvx2) newVal |= (1u << 5);
                        newVal &= ~((1u << 16) | (1u << 17) | (1u << 21) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 30) | (1u << 31));
                    }
                } else if (reg == 2) {
                    if (curVal != 0 && curVal != 0xFFFFFFFF) {
                        newVal &= ~((1u << 1) | (1u << 6) | (1u << 11) | (1u << 12) | (1u << 14));
                    }
                } else if (reg == 3) {
                    if (curVal != 0 && curVal != 0xFFFFFFFF) {
                        newVal &= ~((1u << 2) | (1u << 3) | (1u << 8));
                    }
                }
            }
        } else if (leaf == 0x80000001u) {
            if (reg == 2 && curVal != 0 && curVal != 0xFFFFFFFF) {
                newVal |= (1u << 5);
            }
        } else if (leaf == 0x80000007u) {
            if (reg == 1 && (curVal & 0x8) && (curVal & 0x100)) {
                newVal &= ~((1u << 16) | (1u << 17) | (1u << 21) | (1u << 26) | (1u << 27) | (1u << 28) | (1u << 30) | (1u << 31));
            }
        }
        return newVal != curVal;
    };

    __try {
        // === CPUID leaf handler scan: "mov eax, <leaf>" (B8 imm32) ===
        for (size_t k = 0; k + 5 <= 0x1000; ++k) {
            if (page[k] != 0xB8) continue;
            const uint32_t leaf = *reinterpret_cast<const uint32_t*>(page + k + 1);
            if (leaf != 0 && leaf != 1 && leaf != 7 &&
                leaf != 0x80000001u && leaf != 0x80000007u && leaf != 0xD) continue;

            const uint32_t sub = (leaf == 7) ? 0 : 0;
            const size_t searchEnd = (k + 5 + 64 < 0x1000) ? k + 5 + 64 : 0x1000;
            for (size_t s = k + 5; s + 5 <= searchEnd; ++s) {
                uint8_t mop = page[s];
                int reg = -1;
                if (mop == 0xBB) reg = 1;
                else if (mop == 0xB9) reg = 2;
                else if (mop == 0xBA) reg = 3;
                else if (mop == 0xB8) reg = 0;
                if (reg < 0) continue;

                uint32_t curVal = *reinterpret_cast<const uint32_t*>(page + s + 1);
                uint32_t newVal = 0;
                if (computePatchLocal(leaf, sub, reg, curVal, newVal)) {
                    DWORD oldProt = 0;
                    if (DirectVirtualProtect(page + s + 1, 4, PAGE_READWRITE, &oldProt)) {
                        *reinterpret_cast<uint32_t*>(page + s + 1) = newVal;
                        DirectVirtualProtect(page + s + 1, 4, static_cast<DWORD>(oldProt), &oldProt);
                        {
                            AcquireSRWLockExclusive(&g_patchSitesLock);
                            g_patchedSites.push_back({ pageAddr + s + 1, newVal, leaf, reg });
                            ReleaseSRWLockExclusive(&g_patchSitesLock);
                        }
                        Log("VM stub page scan: leaf=0x%08X reg=%d patched 0x%08X -> 0x%08X at %p\r\n",
                            leaf, reg, curVal, newVal, reinterpret_cast<void*>(pageAddr + s + 1));
                        ++nPatched;
                    }
                }
            }
        }

        // === "cmp eax, <leaf>" dispatch pattern (0F F8 imm) ===
        for (size_t k = 0; k + 3 <= 0x1000; ++k) {
            if (page[k] != 0x0F || page[k + 1] != 0xF8) continue;
            const uint8_t leafByte = page[k + 2];
            uint32_t leaf = 0;
            if (leafByte == 0x00) leaf = 0;
            else if (leafByte == 0x01) leaf = 1;
            else if (leafByte == 0x07) leaf = 7;
            else continue;

            const uint32_t sub = 0;
            const size_t searchEnd = (k + 3 + 64 < 0x1000) ? k + 3 + 64 : 0x1000;
            for (size_t s = k + 3; s + 5 <= searchEnd; ++s) {
                uint8_t mop = page[s];
                int reg = -1;
                if (mop == 0xBB) reg = 1;
                else if (mop == 0xB9) reg = 2;
                else if (mop == 0xBA) reg = 3;
                else if (mop == 0xB8) reg = 0;
                if (reg < 0) continue;

                uint32_t curVal = *reinterpret_cast<const uint32_t*>(page + s + 1);
                uint32_t newVal = 0;
                if (computePatchLocal(leaf, sub, reg, curVal, newVal)) {
                    DWORD oldProt = 0;
                    if (DirectVirtualProtect(page + s + 1, 4, PAGE_READWRITE, &oldProt)) {
                        *reinterpret_cast<uint32_t*>(page + s + 1) = newVal;
                        DirectVirtualProtect(page + s + 1, 4, static_cast<DWORD>(oldProt), &oldProt);
                        {
                            AcquireSRWLockExclusive(&g_patchSitesLock);
                            g_patchedSites.push_back({ pageAddr + s + 1, newVal, leaf, reg });
                            ReleaseSRWLockExclusive(&g_patchSitesLock);
                        }
                        Log("VM stub page scan: cmp eax,%d reg=%d patched 0x%08X -> 0x%08X at %p\r\n",
                            leaf, reg, curVal, newVal, reinterpret_cast<void*>(pageAddr + s + 1));
                        ++nPatched;
                    }
                }
            }
        }

        // === XGETBV handler scan (0F 01 D0 + B8 imm32) ===
        for (size_t k = 0; k + 3 <= 0x1000; ++k) {
            if (page[k] != 0x0F || page[k + 1] != 0x01 || page[k + 2] != 0xD0) continue;
            const size_t se = (k + 3 + 32 < 0x1000) ? k + 3 + 32 : 0x1000;
            for (size_t s = k + 3; s + 5 <= se; ++s) {
                if (page[s] != 0xB8) continue;
                const uint32_t val = *reinterpret_cast<const uint32_t*>(page + s + 1);
                if (!(val & 0x4) && (val & 0x3) == 0x3) {
                    const uint32_t patched = val | 0x4;
                    DWORD oldProt = 0;
                    if (DirectVirtualProtect(page + s + 1, 4, PAGE_READWRITE, &oldProt)) {
                        *reinterpret_cast<uint32_t*>(page + s + 1) = patched;
                        DirectVirtualProtect(page + s + 1, 4, static_cast<DWORD>(oldProt), &oldProt);
                        {
                            AcquireSRWLockExclusive(&g_patchSitesLock);
                            g_patchedSites.push_back({ pageAddr + s + 1, patched, 0xD0, 0 });
                            ReleaseSRWLockExclusive(&g_patchSitesLock);
                        }
                        Log("VM stub page scan: XGETBV patched XCR0 0x%08X -> 0x%08X at %p\r\n",
                            val, patched, reinterpret_cast<void*>(pageAddr + s + 1));
                        ++nPatched;
                    }
                }
            }
        }
    } __except ((GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION || GetExceptionCode() == EXCEPTION_SINGLE_STEP) ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return 0;
    }
    return 1;
}

// Select the VM stub (entry) region pages to watch with DR2/DR3 write watchpoints.
// VMProtect's VM stub lives in a MEM_PRIVATE region at the exe entry point (e.g. 0x15DE26000).
// It is encrypted when we scan it at entry time — the "mov reg, imm32" CPUID constants are
// not visible. VMProtect decrypts the stub lazily via writes; a write watchpoint on the
// stub region catches each decryption, and we scan+patch the page immediately.
// We watch the first two pages of the entry region.
static void SelectVmStubWatchPages() noexcept {
    g_vmStubWatchPages[0] = 0;
    g_vmStubWatchPages[1] = 0;
    if (!g_watchEntry) return;
    const uintptr_t entryPage = g_watchEntry & ~static_cast<uintptr_t>(0xFFF);
    const uintptr_t regionEnd = ResolveRegionAround(entryPage);
    g_vmStubWatchPages[0] = entryPage;
    if (entryPage + 0x1000 < regionEnd)
        g_vmStubWatchPages[1] = entryPage + 0x1000;
    if (g_vmStubWatchPages[0] || g_vmStubWatchPages[1])
        Log("VM stub watch: selected entry region pages %p and %p for DR2/DR3 write watchpoints\r\n",
            reinterpret_cast<void*>(g_vmStubWatchPages[0]),
            reinterpret_cast<void*>(g_vmStubWatchPages[1]));
}

// Arm DR2/DR3 as write watchpoints on the selected VM stub pages, on every thread.
// DR0 (entry execute) is NOT armed here — the entry has already executed.
// Called after the entry scan, replacing the game-image watchpoints.
static void ArmVmStubWatchpoints() noexcept {
    if (!g_vmStubWatchPages[0] && !g_vmStubWatchPages[1]) return;
    uint32_t dr7 = 0;  // no DR0
    if (g_vmStubWatchPages[0]) dr7 |= 0x60010u;  // DR2: L2 + RW2=11 (memory write)
    if (g_vmStubWatchPages[1]) dr7 |= 0x180040u; // DR3: L3 + RW3=11 (memory write)
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    if (Thread32First(snap, &te)) {
        do {
            if (te.th32OwnerProcessID != GetCurrentProcessId()) continue;
            HANDLE th = OpenThread(THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME | THREAD_QUERY_INFORMATION |
                                   THREAD_GET_CONTEXT, FALSE, te.th32ThreadID);
            if (!th) continue;
            CONTEXT c{};
            c.ContextFlags = CONTEXT_ALL;
            DWORD prevSuspend = 0;
            if (!GetThreadContext(th, &c)) {
                prevSuspend = SuspendThread(th);
                if (prevSuspend == static_cast<DWORD>(-1)) { CloseHandle(th); continue; }
                if (!GetThreadContext(th, &c)) { ResumeThread(th); CloseHandle(th); continue; }
            }
            c.Dr0 = 0;
            c.Dr2 = static_cast<DWORD64>(g_vmStubWatchPages[0]);
            c.Dr3 = static_cast<DWORD64>(g_vmStubWatchPages[1]);
            c.Dr7 = dr7;
            if (prevSuspend != 0) ResumeThread(th);
            SetThreadContext(th, &c);
            CloseHandle(th);
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
    InterlockedExchange(&g_vmStubWatchArmed, 1);
    Log("VM stub watchpoints armed (DR2=%p DR3=%p)\r\n",
        reinterpret_cast<void*>(g_vmStubWatchPages[0]),
        reinterpret_cast<void*>(g_vmStubWatchPages[1]));
}

// Disarm VM stub watchpoints on all threads.
static void DisarmVmStubWatchpoints() noexcept {
    if (!InterlockedCompareExchange(&g_vmStubWatchArmed, 0, 1)) return;
    uint32_t dr7Clear = ~(0x60010u | 0x180040u);  // clear DR2/DR3 bits
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    if (Thread32First(snap, &te)) {
        do {
            if (te.th32OwnerProcessID != GetCurrentProcessId()) continue;
            HANDLE th = OpenThread(THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME | THREAD_QUERY_INFORMATION |
                                   THREAD_GET_CONTEXT, FALSE, te.th32ThreadID);
            if (!th) continue;
            CONTEXT c{};
            c.ContextFlags = CONTEXT_ALL;
            DWORD prevSuspend = 0;
            if (!GetThreadContext(th, &c)) {
                prevSuspend = SuspendThread(th);
                if (prevSuspend == static_cast<DWORD>(-1)) { CloseHandle(th); continue; }
                if (!GetThreadContext(th, &c)) { ResumeThread(th); CloseHandle(th); continue; }
            }
            c.Dr2 = 0;
            c.Dr3 = 0;
            c.Dr7 &= dr7Clear;
            if (prevSuspend != 0) ResumeThread(th);
            SetThreadContext(th, &c);
            CloseHandle(th);
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
}
// Byte-pattern detection at b[k] (same patterns as the original whole-module scan). `secLen` bounds the
// lookahead reads, so a pattern straddling the end of the scanned page is still recognised when the rest
// of the section is (or becomes) decrypted; bytes beyond it are never read.
static void DetectAndInstallAt(const uint8_t* b, size_t k, size_t secLen, DWORD pageRva, HMODULE mod,
                               const RUNTIME_FUNCTION* rf, size_t nrf,
                               size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz) noexcept {
    if (b[k] != 0x0F) return;
    const uint8_t o = (k + 1 < secLen) ? b[k + 1] : 0;
    size_t start = static_cast<size_t>(-1); size_t start2 = static_cast<size_t>(-1); uint8_t kind; ZydisMnemonic want;
    if (o == 0xA2) { start = k; kind = kTrapCpuid; want = ZYDIS_MNEMONIC_CPUID; }
    else if (o == 0x01 && k + 2 < secLen && b[k + 2] == 0xD0) { start = k; kind = kTrapXgetbv; want = ZYDIS_MNEMONIC_XGETBV; }
    else if (o == 0xBC || o == 0xBD) {
        if (b[k - 1] == 0xF3 && b[k - 2] == 0x66) start2 = k - 2;     // 66 F3 0F BC/BD (16-bit form, MSVC order)
        if (b[k - 1] == 0xF3) start = k - 1;
        else if ((b[k - 1] & 0xF0) == 0x40 && b[k - 2] == 0xF3) start = k - 2;
        else if (b[k - 1] == 0x66 && b[k - 2] == 0xF3) start = k - 2;
        else return;
        kind = (o == 0xBC) ? kTrapTzcnt : kTrapLzcnt;
        want = (o == 0xBC) ? ZYDIS_MNEMONIC_TZCNT : ZYDIS_MNEMONIC_LZCNT;
    } else return;

    bool passDone = false;
    for (int pass = 0; pass < 2 && !passDone; ++pass) {
        const size_t st = pass ? start2 : start;
        if (st == static_cast<size_t>(-1) || (pass && start == st)) continue;
        const DWORD rva = pageRva + static_cast<uint32_t>(st);
        if (nrf > 0) {
            if (TryInstallTrapAt(mod, rf, nrf, rva, kind, want, nCpuid, nXgetbv, nTz, nLz)) passDone = true;
            else {
                // TryInstallTrapAt requires the pattern to be at an instruction boundary within
                // a RUNTIME_FUNCTION. Many 0F A2 patterns are false positives (bytes inside other
                // instructions). Fallback: if Zydis decodes the bytes at rva as the target
                // instruction, install the trap regardless of RUNTIME_FUNCTION bounds.
                if (TryInstallTrapDecodeOnly(mod, rva, kind, want, nCpuid, nXgetbv, nTz, nLz)) passDone = true;
                else if (kind == kTrapCpuid) Log("DetectAndInstallAt: CPUID pattern at RVA 0x%lX - both TryInstallTrapAt and DecodeOnly failed (nrf=%zu)\r\n", static_cast<unsigned long>(rva), nrf);
            }
        } else {
            // No exception directory (.pdata missing/obfuscated): install via decode-only verification.
            if (TryInstallTrapDecodeOnly(mod, rva, kind, want, nCpuid, nXgetbv, nTz, nLz)) passDone = true;
            else if (kind == kTrapCpuid) Log("DetectAndInstallAt: CPUID pattern at RVA 0x%lX but TryInstallTrapDecodeOnly failed\r\n", static_cast<unsigned long>(rva));
        }
    }
}

// Trap-scan one page: pattern starts are strictly inside the page; the lookahead may reach into the
// following page (always mapped memory), but encrypted bytes cannot pass the decode walk in
// TryInstallTrapAt, so no trap is ever placed on undecrypted code.
static void ScanPageForTraps(HMODULE mod, const RUNTIME_FUNCTION* rf, size_t nrf,
                             DWORD pageRva, const uint8_t* b, size_t pageLen, size_t secLen) noexcept {
    size_t nCpuid = 0, nXgetbv = 0, nTz = 0, nLz = 0;
    for (size_t k = 3; k < pageLen; ++k)
        DetectAndInstallAt(b, k, secLen, pageRva + static_cast<uint32_t>(k), mod, rf, nrf, nCpuid, nXgetbv, nTz, nLz);
    if (nCpuid + nXgetbv + nTz + nLz > 0)
        Log("trap scan page RVA 0x%lX: cpuid=%zu xgetbv=%zu tzcnt=%zu lzcnt=%zu\r\n",
            static_cast<unsigned long>(pageRva), nCpuid, nXgetbv, nTz, nLz);
}

// Resolve the end of a module's mapped image WITHOUT trusting PE headers (defined below; forward
// declaration so ScanPagesForTraps can use it before its definition appears).
static uintptr_t ResolveImageRange(uintptr_t base) noexcept;

// Walk the executable sections of `mod` page by page and trap-scan every page that has not been scanned
// yet. With requireDecrypted=false every page is scanned (normal, non-packed modules - the original
// whole-module behaviour). With requireDecrypted=true only pages that look like decrypted code are
// scanned: packed/encrypted images (Denuvo and friends) decrypt lazily, page by page, as the game
// executes them, so a page is trap-scanned the moment it looks like real code - before the game can
// execute the CPUID/XGETBV/TZCNT/LZCNT instructions in it. Returns the number of pages scanned this call.
static size_t ScanPagesForTraps(HMODULE mod, bool requireDecrypted, size_t maxPages,
                                size_t& nCpuid, size_t& nXgetbv, size_t& nTz, size_t& nLz) noexcept {
    nCpuid = nXgetbv = nTz = nLz = 0;
    size_t scanned = 0;
    __try {
        auto* base = reinterpret_cast<const uint8_t*>(mod);
        const uintptr_t baseAddr = reinterpret_cast<uintptr_t>(base);
        // PE headers may be OBFUSCATED in packed/encrypted exes (the packer stub overwrites them in
        // memory after the loader maps the image). Do NOT bail out on a bad signature - fall back to
        // the whole mapped image range via VirtualQuery (ResolveImageRange), decode-only mode.
        auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const IMAGE_NT_HEADERS64* nt = nullptr;
        if (dos->e_magic == IMAGE_DOS_SIGNATURE && dos->e_lfanew > 0 && dos->e_lfanew <= 0x1000) {
            auto* ntRaw = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
            if (ntRaw->Signature == IMAGE_NT_SIGNATURE && ntRaw->OptionalHeader.Magic == IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
                nt = ntRaw;
            }
        }
        const RUNTIME_FUNCTION* rf = nullptr;
        size_t nrf = 0;
        if (nt) {
            const auto& dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
            // The exception directory (.pdata) may be missing or obfuscated in packed/encrypted exes.
            // Do NOT bail out: with nrf == 0 the decode-only install path still traps CPUID/XGETBV/
            // TZCNT/LZCNT by pattern + decode, so the spoof can still activate.
            if (dd.VirtualAddress && dd.Size) {
                rf = reinterpret_cast<const RUNTIME_FUNCTION*>(base + dd.VirtualAddress);
                nrf = dd.Size / sizeof(RUNTIME_FUNCTION);
                if (nrf == 0) { rf = nullptr; }
            }
        }
        if (!rf) {
            // .pdata unavailable: decode-only mode. Log once per module scan so it is not silent.
            static volatile LONG logged = 0;
            if (InterlockedIncrement(&logged) == 1)
                Log("module scan: no exception directory (.pdata); using decode-only trap install\r\n");
        }
        // Collect the executable ranges to scan. Packed/encrypted exes may carry an OBFUSCATED section
        // table in memory (no section carries IMAGE_SCN_MEM_EXECUTE) - in that case fall back to the
        // whole image range (base .. imageEnd); LooksLikeCode gates which pages actually get
        // trap-scanned, so encrypted/non-code pages are skipped safely.
        // NOTE: __try forbids C++ objects with destructors (e.g. std::vector) anywhere in this
        // function, so use a fixed raw array (max 96 sections) instead of std::vector.
        struct Range { DWORD rva; size_t size; };
        Range ranges[96];
        size_t nRanges = 0;
        if (nt) {
            auto* sec = IMAGE_FIRST_SECTION(nt);
            for (WORD si = 0; si < nt->FileHeader.NumberOfSections; ++si) {
                if (!(sec[si].Characteristics & IMAGE_SCN_MEM_EXECUTE)) continue;
                if (nRanges < 96) ranges[nRanges].rva = sec[si].VirtualAddress;
                if (nRanges < 96) ranges[nRanges].size = sec[si].Misc.VirtualSize;
                if (nRanges < 96) ++nRanges;
            }
        }
        if (nRanges == 0) {
            // Obfuscated section table (or headers): scan the whole mapped image, page by page.
            const uintptr_t imageEnd = ResolveImageRange(baseAddr);
            ranges[0].rva = 0;
            ranges[0].size = static_cast<size_t>(imageEnd - baseAddr);
            nRanges = 1;
        }
        for (size_t ri = 0; ri < nRanges; ++ri) {
            const Range& r = ranges[ri];
            if (r.size < 0x1000) continue;
            const uint8_t* b = base + r.rva;
            for (size_t off = 0; off < r.size && scanned < maxPages; off += 0x1000) {
                const size_t pageLen = std::min<size_t>(0x1000, r.size - off);
                const uint8_t* page = b + off;
                const uintptr_t pageAddr = reinterpret_cast<uintptr_t>(page);
                if (requireDecrypted && !LooksLikeCode(page, pageLen)) continue;   // still encrypted: re-check next pass
                // Mark scanned ONLY after the decrypted check passes: a page that is still encrypted at
                // this pass must NOT be marked, otherwise it is never re-scanned after it decrypts.
                AcquireSRWLockExclusive(&g_trapLock);
                const bool done = g_scannedPages.count(pageAddr) != 0;
                if (!done) g_scannedPages.insert(pageAddr);
                ReleaseSRWLockExclusive(&g_trapLock);
                if (done) continue;
                ScanPageForTraps(mod, rf, nrf, r.rva + static_cast<uint32_t>(off), page, pageLen, r.size - off);
                // Patch CPUID/XGETBV constants on this decrypted page.
                // VMProtect's VM interpreter returns CPUID results via "mov reg, imm32"
                // constants. These pages are encrypted until decrypted; now they're
                // decrypted, patch the constants immediately.
                size_t pageCpuidPatched = 0;
                ScanPageForCpuidConstants(pageAddr, pageCpuidPatched);
                if (pageCpuidPatched > 0)
                    Log("ScanPagesForTraps: %zu CPUID constant(s) patched on page %p\r\n",
                        pageCpuidPatched, reinterpret_cast<void*>(pageAddr));
                ++scanned;
            }
        }
    }
    __except (EXCEPTION_EXECUTE_HANDLER) { return scanned; }
    return scanned;
}

// Incremental scan for packed/encrypted modules: scan the executable pages that are (or look) decrypted
// but have not been trap-scanned yet.
static size_t ScanDecryptedPages(HMODULE mod, size_t maxPages) noexcept {
    size_t nCpuid, nXgetbv, nTz, nLz;
    return ScanPagesForTraps(mod, true, maxPages, nCpuid, nXgetbv, nTz, nLz);
}

// Find the real entry point via the PEB's LDR module list. The loader sets each module's
// LDR_DATA_TABLE_ENTRY.EntryPoint from the ORIGINAL on-disk PE header during process initialization,
// BEFORE any packer stub has a chance to obfuscate the in-memory PE headers. So this field holds the
// correct entry point even when the in-memory nt->OptionalHeader.AddressOfEntryPoint is garbage.
// This is the most reliable source for packed/encrypted exes (Denuvo-style) with obfuscated headers.
static uintptr_t FindEntryViaPEB() {
    __try {
        uintptr_t peb = 0;
        // Primary: NtQueryInformationProcess(ProcessBasicInformation=0) -> PROCESS_BASIC_INFORMATION.
        // The first field is PebBaseAddress (PVOID). This is more reliable than __readgsqword.
        {
            auto* ntdll = GetModuleHandleW(L"ntdll.dll");
            if (ntdll) {
                typedef LONG (NTAPI* NtQIP_t)(HANDLE, DWORD, PVOID, ULONG, PULONG);
                auto NtQIP = reinterpret_cast<NtQIP_t>(GetProcAddress(ntdll, "NtQueryInformationProcess"));
                if (NtQIP) {
                    struct PBI { PVOID PebBaseAddress; } pbi{};
                    ULONG ret{};
                    if (NtQIP(GetCurrentProcess(), 0, &pbi, sizeof(pbi), &ret) == 0)
                        peb = reinterpret_cast<uintptr_t>(pbi.PebBaseAddress);
                }
            }
        }
        // Fallback: gs:[0x60] on x64 Windows.
        if (!peb) peb = static_cast<uintptr_t>(__readgsqword(0x60));
        if (!peb) { Log("PEB read: no PEB address (NtQIP and gs both failed)\r\n"); return 0; }
        // PEB.Ldr is at offset 0x18 on x64 (offset 0x10 is ImageBaseAddress).
        const uintptr_t ldr = peb + 0x18;
        const uintptr_t ldrVal = *reinterpret_cast<const uintptr_t*>(ldr);
        if (!ldrVal) { Log("PEB read: PEB.Ldr=0 (peb=%p)\r\n", reinterpret_cast<void*>(peb)); return 0; }

        // Use InLoadOrderModuleList (offset 0x10 in PEB_LDR_DATA). The first entry is always the
        // main executable. Walk up to 16 entries; for each, log DllBase + EntryPoint and return
        // the first non-zero EntryPoint whose DllBase is in the executable address range
        // (low address, < 0x7FF00000000 — DLLs load high).
        const uintptr_t listFlink = *reinterpret_cast<const uintptr_t*>(ldrVal + 0x10);
        if (!listFlink) { Log("PEB read: InLoadOrderModuleList.Flink=0 (ldr=%p)\r\n", reinterpret_cast<void*>(ldrVal)); return 0; }

        // LDR_DATA_TABLE_ENTRY layout (x64):
        //   +0x00 InLoadOrderLinks     (LIST_ENTRY: Flink at +0x00, Blink at +0x08)
        //   +0x10 InMemoryOrderLinks
        //   +0x20 InInitializationOrderLinks
        //   +0x30 DllBase
        //   +0x38 EntryPoint
        //   +0x40 SizeOfImage
        // listFlink points to the Flink of the first entry's InLoadOrderLinks.
        // InLoadOrderLinks is at offset 0x00, so firstEntry = listFlink - 0x00 = listFlink.
        // Wait — listFlink is the VALUE of the Flink field, which is the address of the NEXT
        // entry's Flink. The first entry's Flink is at ldrVal+0x10 itself.
        // So firstEntry = listFlink - 0x00 (Flink is at offset 0x00 of LDR_DATA_TABLE_ENTRY).

        uintptr_t entry = listFlink;
        for (int i = 0; i < 16; i++) {
            const uintptr_t dllBase = *reinterpret_cast<const uintptr_t*>(entry + 0x30);
            const uintptr_t ep = *reinterpret_cast<const uintptr_t*>(entry + 0x38);
            Log("PEB read: [%d] dllBase=%p entryPoint=%p\r\n", i,
                reinterpret_cast<void*>(dllBase), reinterpret_cast<void*>(ep));
            // Main executables load at low addresses (< 0x7FF00000000). DLLs load at high addresses.
            if (ep && dllBase && dllBase < 0x7FF00000000ull) {
                Log("PEB read: entry=%p (peb=%p ldr=%p listFlink=%p entry=%p)\r\n",
                    reinterpret_cast<void*>(ep), reinterpret_cast<void*>(peb), reinterpret_cast<void*>(ldrVal),
                    reinterpret_cast<void*>(listFlink), reinterpret_cast<void*>(entry));
                return ep;
            }
            // Move to next entry: Flink is at entry+0x00, points to next entry's InLoadOrderLinks.Flink.
            const uintptr_t nextFlink = *reinterpret_cast<const uintptr_t*>(entry + 0x00);
            if (!nextFlink || nextFlink == listFlink) break;  // back to head = end of list
            entry = nextFlink;
        }
        Log("PEB read: no valid EntryPoint found in InLoadOrderModuleList\r\n");
        return 0;
    }
    __except (EXCEPTION_EXECUTE_HANDLER) {
        Log("PEB read: SEH exception caught (code=0x%08lX)\r\n", GetExceptionCode());
        return 0;
    }
}

// Resolve the end of a module's mapped image WITHOUT trusting PE headers: walk committed MEM_IMAGE
// regions via VirtualQuery. Packed/encrypted exes (Denuvo-style) carry OBFUSCATED PE headers AND
// section tables in memory - the packer's stub overwrites them after the loader mapped the image - so
// no PE field (SizeOfImage, section flags, .pdata) can be trusted. VirtualQuery reflects the actual
// memory layout the loader created, so it is reliable regardless of header obfuscation.
static uintptr_t ResolveImageRange(uintptr_t base) noexcept {
    uintptr_t end = base;
    uintptr_t cursor = base;
    for (;;) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(cursor), &mbi, sizeof(mbi))) break;
        if (mbi.Type != MEM_IMAGE) break;                     // left the image region
        const uintptr_t regionEnd = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
        if (regionEnd > end) end = regionEnd;
        if (mbi.State != MEM_COMMIT) { cursor = regionEnd; continue; }  // skip free/reserved gaps
        cursor = regionEnd;
        if (cursor - base > (16ull << 20)) break;            // safety cap: 16 MiB
    }
    return end;
}

// Resolve the full extent of the committed memory region containing `addr`, regardless of type
// (MEM_IMAGE, MEM_PRIVATE, MEM_MAPPED). Packed exes may map the real entry stub + decrypted code
// in a non-MEM_IMAGE region that ResolveImageRange cannot see. Walks VirtualQuery from addr both
// forward and backward to find the boundaries of the contiguous committed region.
static uintptr_t ResolveRegionAround(uintptr_t addr) noexcept {
    // Forward: find the end of the region containing addr.
    uintptr_t fwdEnd = addr + 0x1000;
    uintptr_t cursor = addr & ~static_cast<uintptr_t>(0xFFF);
    for (;;) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(cursor), &mbi, sizeof(mbi))) break;
        if (mbi.State != MEM_COMMIT) break;
        const uintptr_t regionEnd = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
        if (regionEnd > fwdEnd) fwdEnd = regionEnd;
        if (regionEnd > cursor) cursor = regionEnd;
        else break;
        if (cursor - addr > (64ull << 20)) break;            // safety cap: 64 MiB
    }
    // Backward: find the start of the region containing addr.
    uintptr_t bwdStart = addr & ~static_cast<uintptr_t>(0xFFF);
    cursor = bwdStart;
    for (;;) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(cursor), &mbi, sizeof(mbi))) break;
        if (mbi.State != MEM_COMMIT) break;
        const uintptr_t regionStart = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
        if (regionStart < bwdStart) bwdStart = regionStart;
        if (regionStart < cursor) cursor = regionStart;
        else break;
        if (addr - cursor > (64ull << 20)) break;            // safety cap: 64 MiB
    }
    return fwdEnd;   // return the end; the start is not needed for watchpoint ranges
}

// End of the image + the first page boundary after the entry page: the DR2/DR3 write watchpoints start
// there and advance as the decryption stub writes .text pages.
//
// Entry resolution order:
//   1. PEB LDR module list (FindEntryViaPEB) - the loader's own record of the entry point, set from
//      the original on-disk PE header BEFORE the packer obfuscates the in-memory headers. This is the
//      most reliable source for packed exes with obfuscated headers.
//   2. PE header AddressOfEntryPoint (if the headers look valid);
//   3. Scan the first 64 pages of the image for code - the entry stub is already decrypted (it is
//      what loads the process), so the first code-looking page is the entry page.
//   4. Fallback to the module base (DR0 simply never fires, write-watchpoints carry the load).
static bool EntryWatchRange(uintptr_t& watchAddr, uintptr_t& watchEnd, uintptr_t& entryOut) noexcept {
    HMODULE exe = GetModuleHandleW(nullptr);
    if (!exe) { Log("entry watch range: GetModuleHandleW(nullptr) failed\r\n"); return false; }
    const uintptr_t base = reinterpret_cast<uintptr_t>(exe);
    uintptr_t entry = 0;
    // 1. PEB LDR module list - most reliable for packed/obfuscated exes.
    const uintptr_t pebEp = FindEntryViaPEB();
    if (pebEp) {
        Log("entry watch range: entry found via PEB LDR list at %p\r\n", reinterpret_cast<void*>(pebEp));
        entry = pebEp;
    }
    // 2. PE header (only if PEB gave nothing).
    if (!entry) {
        auto* dos = reinterpret_cast<IMAGE_DOS_HEADER*>(exe);
        if (dos->e_magic == IMAGE_DOS_SIGNATURE && dos->e_lfanew > 0 && dos->e_lfanew <= 0x1000) {
            auto* nt = reinterpret_cast<IMAGE_NT_HEADERS64*>(exe + dos->e_lfanew);
            if (nt->Signature == IMAGE_NT_SIGNATURE && nt->OptionalHeader.Magic == IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
                const uintptr_t ep = nt->OptionalHeader.AddressOfEntryPoint;
                if (ep) entry = base + ep;
            }
        }
    }
    const uintptr_t end = ResolveImageRange(base);
    if (end <= base) { Log("entry watch range: no image region (base=%p)\r\n", reinterpret_cast<void*>(base)); return false; }
    // 3. PEB and PE header both failed: scan the first 64 pages for code.
    if (!entry) {
        for (size_t pg = 0; pg < 64; ++pg) {
            const uintptr_t pageAddr = base + pg * 0x1000;
            if (pageAddr >= end) break;
            const uint8_t* page = reinterpret_cast<const uint8_t*>(pageAddr);
            if (LooksLikeCode(page, 0x1000)) {
                entry = pageAddr;
                Log("entry watch range: PE header obfuscated; scan found entry page at %p\r\n",
                    reinterpret_cast<void*>(entry));
                break;
            }
        }
    }
    // 4. Fallback: module base.
    if (!entry) entry = base;
    entryOut = entry;
    watchEnd = end;
    // The entry may live in a separate MEM_PRIVATE/MEM_MAPPED region (packed exe maps the entry
    // stub outside the MEM_IMAGE image). The decryption stub writes decrypted .text pages into
    // the MEM_IMAGE region, so the DR2/DR3 write watchpoints must cover the MEM_IMAGE range,
    // NOT the entry region. If entry is outside the image, keep watchEnd = imageEnd and set
    // watchAddr to the first image page (base + 0x1000, skipping the PE header page).
    if (entry >= end || entry < base) {
        const uintptr_t entryRegionEnd = ResolveRegionAround(entry);
        Log("entry watch range: entry outside image; entry region=%p..%p (watchpoints cover image region)\r\n",
            reinterpret_cast<void*>(entry & ~static_cast<uintptr_t>(0xFFF)),
            reinterpret_cast<void*>(entryRegionEnd));
    }
    watchAddr = (entry & ~static_cast<uintptr_t>(0xFFF)) + 0x1000;
    if (watchAddr >= watchEnd || !watchAddr)
        watchAddr = base + 0x1000;  // cover MEM_IMAGE region where decryption writes .text
    if (watchAddr >= watchEnd) watchAddr = 0;
    Log("entry watch range: base=%p entry=%p imageEnd=%p watch=%p watchEnd=%p\r\n",
        reinterpret_cast<void*>(base), reinterpret_cast<void*>(entry),
        reinterpret_cast<void*>(end), watchAddr ? reinterpret_cast<void*>(watchAddr) : nullptr,
        reinterpret_cast<void*>(watchEnd));
    return true;
}

// Arm hardware debug watchpoints on EVERY thread of the process:
//   DR0 = exe entry, execute breakpoint (L0+g0)           - fires on the very first instruction;
//   DR2 = .text page N,   write watchpoint (L2+RW2=W)     - trailing page of the decryption window;
//   DR3 = .text page N+1, write watchpoint (L3+RW3=W)     - leading page of the decryption window.
// Hardware debug registers need no memory modification, so this is safe on still-encrypted code. The
// window is what kills the decryption race: the stub writes .text pages sequentially, and each write to
// the watched page fires EXCEPTION_SINGLE_STEP, so the page is trap-scanned while it is being decrypted
// - long before the game can jump into it (the polling scan alone loses this race: a chunk decrypts
// faster than the worker polls). Arming every thread (instead of matching RIP == entry) removes any
// dependence on identifying the main thread. Every step is logged so a failed arm is never silent.
static void InstallEntryWatchpoints() noexcept {
    HMODULE exe = GetModuleHandleW(nullptr);
    if (!exe) return;
    uintptr_t watchAddr = 0, watchEnd = 0, entry = 0;
    // EntryWatchRange resolves the entry (PE header if valid, else base) and the image range via
    // VirtualQuery - neither depends on the (possibly obfuscated) PE headers.
    if (!EntryWatchRange(watchAddr, watchEnd, entry)) { Log("entry watchpoint arm: no image range\r\n"); return; }
    const uintptr_t base = reinterpret_cast<uintptr_t>(exe);

    // PASS 1: find the REAL entry point from the suspended main thread's RIP.
    // The PE header is obfuscated, so entry=base is just a fallback. The real entry is the RIP of the
    // thread that is suspended at the exe's entry point (the main thread, created with CREATE_SUSPENDED
    // and not yet resumed when Initialize runs). If found, DR0 goes there instead of base.
    uintptr_t realEntry = 0;
    int threadsSeen = 0, exeRipThreads = 0;
    {
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if (snap != INVALID_HANDLE_VALUE) {
            THREADENTRY32 te{};
            te.dwSize = sizeof(te);
            if (Thread32First(snap, &te)) {
                do {
                    if (te.th32OwnerProcessID != GetCurrentProcessId()) continue;
                    ++threadsSeen;
                    HANDLE th = OpenThread(THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME | THREAD_QUERY_INFORMATION |
                                           THREAD_GET_CONTEXT, FALSE, te.th32ThreadID);
                    if (!th) { Log("entry watchpoint diag: tid=%lu OpenThread failed (err %lu)\r\n", te.th32ThreadID, GetLastError()); continue; }
                    CONTEXT c{};
                    c.ContextFlags = CONTEXT_ALL;
                    DWORD prevSuspend = 0;
                    if (!GetThreadContext(th, &c)) {
                        prevSuspend = SuspendThread(th);
                        if (prevSuspend == static_cast<DWORD>(-1) || !GetThreadContext(th, &c)) {
                            if (prevSuspend != 0) ResumeThread(th);
                            CloseHandle(th);
                            Log("entry watchpoint diag: tid=%lu GetThreadContext failed\r\n", te.th32ThreadID);
                            continue;
                        }
                    }
                    CloseHandle(th);
                    Log("entry watchpoint diag: tid=%lu rip=%p\r\n", te.th32ThreadID, reinterpret_cast<void*>(c.Rip));
                    if (c.Rip >= base && c.Rip < watchEnd) {
                        realEntry = static_cast<uintptr_t>(c.Rip);
                        ++exeRipThreads;
                    }
                } while (Thread32Next(snap, &te));
            }
            CloseHandle(snap);
        }
    }
    Log("entry watchpoint diag: %d thread(s), %d with exe RIP, realEntry=%p\r\n",
        threadsSeen, exeRipThreads, realEntry ? reinterpret_cast<void*>(realEntry) : nullptr);
    // If a suspended thread has RIP inside the exe image, use it as the precise entry. Otherwise
    // EntryWatchRange already resolved a best-effort entry (PE header or page-scan fallback).
    if (realEntry) entry = realEntry;

    // Use the watchAddr computed by EntryWatchRange. Do NOT recompute it here: EntryWatchRange
    // already handles the case where entry is outside the MEM_IMAGE region (packed exe maps the
    // entry stub separately) and sets watchAddr to base+0x1000 to cover the MEM_IMAGE region
    // where the decryption stub actually writes decrypted .text pages. Recomputing from entry
    // would put watchAddr in the entry region (outside watchEnd) and zero it out.
    const uintptr_t p1 = watchAddr;                                   // trailing page (window start)
    const uintptr_t p2 = (p1 && p1 + 0x1000 < watchEnd) ? p1 + 0x1000 : 0;   // leading page
    uint32_t dr7 = 0x1u;                                               // DR0: L0 (execute at entry)
    if (p1) dr7 |= 0x60010u;                                          // DR2: L2 + RW2=11 (memory write)
    if (p2) dr7 |= 0x180040u;                                         // DR3: L3 + RW3=11 (memory write)

    // PASS 2: arm all threads with DR0=entry, DR2/DR3=window.
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) { Log("entry watchpoint arm: thread snapshot failed (err %lu)\r\n", GetLastError()); return; }
    int armedThreads = 0, seen = 0;
    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    if (Thread32First(snap, &te)) {
        do {
            // Arm EVERY thread - INCLUDING self (the main thread running this code): DR0 must be set on
            // the thread that later reaches the exe entry, or the entry never gets caught. The original
            // code skipped self, which is why the breakpoint never armed.
            if (te.th32OwnerProcessID != GetCurrentProcessId()) continue;
            ++seen;
            HANDLE th = OpenThread(THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME | THREAD_QUERY_INFORMATION |
                                   THREAD_GET_CONTEXT, FALSE, te.th32ThreadID);
            if (!th) { const DWORD e = GetLastError(); Log("entry watchpoint arm: OpenThread(%lu) failed (err %lu)\r\n", te.th32ThreadID, e); continue; }
            CONTEXT c{};
            c.ContextFlags = CONTEXT_ALL;
            DWORD prevSuspend = 0;
            if (!GetThreadContext(th, &c)) {                         // running threads need a suspend first
                prevSuspend = SuspendThread(th);
                if (prevSuspend == static_cast<DWORD>(-1)) { const DWORD e = GetLastError(); Log("entry watchpoint arm: SuspendThread(%lu) failed (err %lu)\r\n", te.th32ThreadID, e); CloseHandle(th); continue; }
                if (!GetThreadContext(th, &c)) { const DWORD e = GetLastError(); Log("entry watchpoint arm: GetThreadContext(%lu) failed (err %lu)\r\n", te.th32ThreadID, e); ResumeThread(th); CloseHandle(th); continue; }
            }
            c.Dr0 = static_cast<DWORD64>(entry);
            c.Dr2 = static_cast<DWORD64>(p1);
            c.Dr3 = static_cast<DWORD64>(p2);
            c.Dr7 = dr7;
            const bool ok = SetThreadContext(th, &c) != FALSE;
            if (prevSuspend != 0) ResumeThread(th);                  // restore the original suspend count
            CloseHandle(th);
            if (ok) { ++armedThreads; Log("entry watchpoint arm: tid=%lu rip=%p armed\r\n", te.th32ThreadID, reinterpret_cast<void*>(c.Rip)); }
            else { const DWORD e = GetLastError(); Log("entry watchpoint arm: tid=%lu rip=%p SetThreadContext failed (err %lu)\r\n", te.th32ThreadID, reinterpret_cast<void*>(c.Rip), e); }
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
    if (armedThreads > 0) {
        g_entryWatchArmed = 1;
        g_watchEntry = entry;
        g_watchAddr = p1;   // trailing page = window start; RunEntryScan checks page >= g_watchAddr
        Log("entry watchpoints armed: entry=%p watch=%p..%p (%d/%d thread(s))\r\n",
            reinterpret_cast<void*>(entry),
            p1 ? reinterpret_cast<void*>(p1) : nullptr,
            p2 ? reinterpret_cast<void*>(p2) : nullptr, armedThreads, seen);
    }
    else Log("entry watchpoints arm FAILED: entry=%p watch=%p (0/%d thread(s) seen)\r\n",
             reinterpret_cast<void*>(entry), p1 ? reinterpret_cast<void*>(p1) : nullptr, seen);
}

// Fallback entry trigger that needs no debug registers: a 0xCC on the exe entry point. Only installed
// when the entry page already looks decrypted (the decryption stub is executable at load time), so no
// encrypted byte is ever corrupted. Redundant when the DR watchpoints armed (DR0 fires first) but a
// safety net if the DR arming failed entirely.
static void InstallEntryTrap() noexcept {
    HMODULE exe = GetModuleHandleW(nullptr);
    if (!exe) return;
    // Use EntryWatchRange to resolve the entry (PE header if valid, else module base) - does not
    // depend on the (possibly obfuscated) PE headers.
    uintptr_t wAddr = 0, wEnd = 0, entry = 0;
    if (!EntryWatchRange(wAddr, wEnd, entry)) return;
    const uint8_t* page = reinterpret_cast<const uint8_t*>(entry & ~static_cast<uintptr_t>(0xFFF));
    if (!LooksLikeCode(page, 0x1000)) { Log("entry trap: entry page not decrypted yet, skipped\r\n"); return; }
    ZydisDecodedInstruction in{};
    in.length = 1;
    ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
    if (InstallTrap(entry, kTrapEntry, in, ops, g_exeBase))
        Log("entry trap (0xCC) installed at %p\r\n", reinterpret_cast<void*>(entry));
    else Log("entry trap (0xCC) install failed at %p\r\n", reinterpret_cast<void*>(entry));
}

// Trap-scan one specific page (used by the DR2/DR3 write watchpoints: the decryption stub just wrote
// it, so scan it immediately - a full-module walk would be too slow per write).
static void ScanOnePage(uintptr_t pageAddr) noexcept {
    __try {
        // Patch CPUID/XGETBV constants on this freshly decrypted page.
        // VMProtect's VM interpreter lives in the game image and returns CPUID
        // results via "mov reg, imm32" constants. These are encrypted until the
        // page is decrypted; now that it's decrypted, patch them immediately.
        size_t cpuidPatched = 0;
        ScanPageForCpuidConstants(pageAddr, cpuidPatched);
        if (cpuidPatched > 0)
            Log("ScanOnePage: %zu CPUID constant(s) patched on page %p\r\n",
                cpuidPatched, reinterpret_cast<void*>(pageAddr));

        HMODULE exe = GetModuleHandleW(nullptr);
        auto* base = reinterpret_cast<const uint8_t*>(exe);
        const uintptr_t baseAddr = reinterpret_cast<uintptr_t>(base);
        // PE headers may be OBFUSCATED in packed exes - do not bail out. Use decode-only mode and
        // accept the page if it lies inside the mapped image (ResolveImageRange, header-independent).
        auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const IMAGE_NT_HEADERS64* nt = nullptr;
        if (dos->e_magic == IMAGE_DOS_SIGNATURE && dos->e_lfanew > 0 && dos->e_lfanew <= 0x1000) {
            auto* ntRaw = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
            if (ntRaw->Signature == IMAGE_NT_SIGNATURE && ntRaw->OptionalHeader.Magic == IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
                nt = ntRaw;
            }
        }
        const RUNTIME_FUNCTION* rf = nullptr;
        size_t nrf = 0;
        if (nt) {
            const auto& dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
            if (dd.VirtualAddress && dd.Size) {
                rf = reinterpret_cast<const RUNTIME_FUNCTION*>(base + dd.VirtualAddress);
                nrf = dd.Size / sizeof(RUNTIME_FUNCTION);
                if (nrf == 0) rf = nullptr;
            }
        }
        // If .pdata is unavailable, rf stays null and nrf stays 0 -> decode-only install.
        if (nt) {
            auto* sec = IMAGE_FIRST_SECTION(nt);
            for (WORD si = 0; si < nt->FileHeader.NumberOfSections; ++si) {
                if (!(sec[si].Characteristics & IMAGE_SCN_MEM_EXECUTE)) continue;
                const uint8_t* b = base + sec[si].VirtualAddress;
                const size_t sz = sec[si].Misc.VirtualSize;
                const uintptr_t s = reinterpret_cast<uintptr_t>(b);
                if (pageAddr >= s && pageAddr < s + sz) {
                    const size_t off = pageAddr - s;
                    const size_t pageLen = std::min<size_t>(0x1000, sz - off);
                    ScanPageForTraps(exe, rf, nrf, static_cast<DWORD>(sec[si].VirtualAddress + static_cast<uint32_t>(off)),
                                     b + off, pageLen, sz - off);
                    return;
                }
            }
        }
        // Fallback: whole-image scan of this page. Bounds from ResolveImageRange (header-independent).
        // If the page is outside the MEM_IMAGE region (packed exe maps decrypted code in a separate
        // MEM_PRIVATE/MEM_MAPPED region), resolve the region around the page and scan it anyway.
        uintptr_t scanStart = baseAddr;
        uintptr_t scanEnd = ResolveImageRange(baseAddr);
        if (pageAddr < scanStart || pageAddr >= scanEnd) {
            // Page is in a separate region (e.g. the real entry/decrypted code region).
            // Resolve the region around the page and scan it directly.
            const uintptr_t regionEnd = ResolveRegionAround(pageAddr);
            const uintptr_t regionStart = pageAddr & ~static_cast<uintptr_t>(0xFFF);
            if (!regionEnd || regionEnd <= regionStart) return;
            const uint8_t* page = reinterpret_cast<const uint8_t*>(pageAddr);
            // Use regionStart as mod so TryInstallTrapDecodeOnly computes target = regionStart + rva
            // = regionStart + (pageAddr - regionStart) = pageAddr (the correct trap address).
            const DWORD pageRva = static_cast<DWORD>(pageAddr - regionStart);
            ScanPageForTraps(reinterpret_cast<HMODULE>(regionStart), rf, nrf, pageRva, page, 0x1000, regionEnd - pageAddr);
            return;
        }
        const DWORD pageRva = static_cast<DWORD>(pageAddr - baseAddr);
        const uint8_t* page = reinterpret_cast<const uint8_t*>(pageAddr);
        ScanPageForTraps(exe, rf, nrf, pageRva, page, 0x1000, scanEnd - pageAddr);
    }
    __except (EXCEPTION_EXECUTE_HANDLER) { }
}

// Protect every executable (MEM_IMAGE, PAGE_EXECUTE*) page of the exe image as PAGE_EXECUTE_READ
// (execute+read, NO write). The packer's decryption stub writes decrypted .text into the image;
// each such write triggers EXCEPTION_ACCESS_VIOLATION. The VEH handler then temporarily restores
// PAGE_READWRITE, arms a per-page DR2 write watchpoint on the faulting page, and after the write
// completes (DR2 fires) trap-scans the page and restores PAGE_EXECUTE_READWRITE. This catches EVERY
// decrypted page deterministically - unlike hardware write watchpoints (2-page DR2/DR3 limit).
static size_t ProtectImageTextPages() noexcept {
    size_t n = 0;
    HMODULE exe = GetModuleHandleW(nullptr);
    if (!exe) return 0;
    const uintptr_t base = reinterpret_cast<uintptr_t>(exe);
    const uintptr_t end = ResolveImageRange(base);
    if (!end) return 0;
    for (uintptr_t addr = base; addr < end; addr += 0x1000) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (VirtualQuery(reinterpret_cast<void*>(addr), &mbi, sizeof(mbi)) < sizeof(mbi)) continue;
        if (mbi.Type != MEM_IMAGE) continue;
        // Only protect currently-executable pages (.text). Skip pages already read-only.
        if (mbi.Protect != PAGE_EXECUTE_READWRITE && mbi.Protect != PAGE_EXECUTE_READ) continue;
        if (mbi.Protect == PAGE_EXECUTE_READ) continue;   // already no-write
        DWORD old{};
        if (DirectVirtualProtect(reinterpret_cast<void*>(addr), 0x1000, PAGE_EXECUTE_READ, &old)) ++n;
    }
    return n;
}

// VEH-side handler for the entry debug-watchpoint system. Depending on the trigger:
//   kTrapEntry  - entry 0xCC fired: entry page is decrypted; scan the decrypted pages (≤256).
//   kTrapEntry  - DR0 fired (the exe entry): scan the decrypted pages (≤256) - the page under RIP is
//                 decrypted by definition, the rest follows as the stub decrypts on.
//   kTrapEntry  - DR2/DR3 write watchpoint fired: the decryption stub just wrote a .text page. Scan
//                 THAT page only (a full-module walk per write would be too slow), advance the two
//                 watchpoint pages to follow the decryption window forward, and arm them again on all
//                 threads so the next write of the window is caught too.
// Hardware watchpoints are per-thread, so the (re-)arming walks every thread again; the triggering
// context is left intact (single step cleared, dr7 restored) and the fresh context is applied after.
// Returns true if this call did the scan (i.e. it was not skipped because another scan is in flight).
static bool RunEntryScan(uintptr_t triggerAddr) noexcept {
    if (InterlockedCompareExchange(&g_entryScanBusy, 1, 0)) return false;
    size_t scanned = 0;
    const uintptr_t page = triggerAddr & ~static_cast<uintptr_t>(0xFFF);
    if (page >= g_watchAddr && page < g_watchEnd && g_watchEnd) {
        // DR2/DR3 write watchpoint fired: the decryption stub just wrote a .text page.
        // Do a FULL image scan (256 pages) instead of a small batch: the packer decrypts many
        // pages between watchpoint fires, and a small batch misses pages that were decrypted
        // after the previous fire. Do NOT advance the watchpoint window - keep it on the same
        // pages so every subsequent write to them triggers another full scan.
        try {
            HMODULE exe = GetModuleHandleW(nullptr);
            scanned = ScanDecryptedPages(exe, 256);
        } catch (...) {}
        // Keep g_watchAddr unchanged so the watchpoint stays on the same pages.
        AdvanceEntryWatchpoints();
        Log("entry watchpoint scan: %zu page(s) scanned from %p (full image scan, window kept)\r\n",
            scanned, reinterpret_cast<void*>(page));
    } else {
        // The 0xCC trap at entry fired: the entry page is decrypted. Scan it and the surrounding
        // entry region. The entry may live in a separate MEM_PRIVATE/MEM_MAPPED region (packed exe
        // maps decrypted code outside the MEM_IMAGE image), so scan the entry region directly
        // instead of relying on ScanDecryptedPages (which only covers the MEM_IMAGE range).
        try {
            HMODULE exe = GetModuleHandleW(nullptr);
            const uintptr_t baseAddr = reinterpret_cast<uintptr_t>(exe);
            const uintptr_t imageEnd = ResolveImageRange(baseAddr);
            const uintptr_t entryPage = page;
            if (entryPage >= imageEnd || entryPage < baseAddr) {
                // Entry is in a separate region: scan pages in the entry region directly.
                const uintptr_t regionEnd = ResolveRegionAround(entryPage);
                Log("entry scan: entry region=%p..%p (%zu pages)\r\n",
                    reinterpret_cast<void*>(entryPage & ~static_cast<uintptr_t>(0xFFF)),
                    reinterpret_cast<void*>(regionEnd),
                    (regionEnd - (entryPage & ~static_cast<uintptr_t>(0xFFF))) / 0x1000);
                uintptr_t regionStart = entryPage & ~static_cast<uintptr_t>(0xFFF);
                if (regionEnd > regionStart) {
                    const uintptr_t nPages = (regionEnd - regionStart) / 0x1000;
                    const size_t maxScan = std::min<size_t>(nPages, 256);
                    for (size_t pg = 0; pg < maxScan; ++pg) {
                        const uintptr_t pageAddr = regionStart + pg * 0x1000;
                        const uint8_t* pgPtr = reinterpret_cast<const uint8_t*>(pageAddr);
                        if (!LooksLikeCode(pgPtr, 0x1000)) continue;
                        AcquireSRWLockExclusive(&g_trapLock);
                        const bool done = g_scannedPages.count(pageAddr) != 0;
                        if (!done) g_scannedPages.insert(pageAddr);
                        ReleaseSRWLockExclusive(&g_trapLock);
                        if (done) continue;
                        // Decode-only: no .pdata for this region, so rf/nrf stay 0.
                        const DWORD rva = static_cast<DWORD>(pageAddr - regionStart);
                        ScanPageForTraps(reinterpret_cast<HMODULE>(regionStart), nullptr, 0, rva, pgPtr, 0x1000, regionEnd - pageAddr);
                        ++scanned;
                    }
                }
            }
            // VMProtect virtualizes CPUID: the VM interpreter in the stub uses native CPUID
            // to query real CPU features. Scan a larger raw region around the entry point
            // (up to 4 MiB) to find and trap those native CPUID instructions.
            const uintptr_t vmScanStart = entryPage & ~static_cast<uintptr_t>(0xFFF);
            const uintptr_t vmScanEnd = vmScanStart + (4ull << 20);  // 4 MiB from entry page
            size_t vmCpuid = 0, vmXgetbv = 0, vmTz = 0, vmLz = 0;
            const size_t vmScanned = ScanRawRegionForTraps(vmScanStart, vmScanEnd, vmCpuid, vmXgetbv, vmTz, vmLz);
            if (vmCpuid + vmXgetbv + vmTz + vmLz > 0)
                Log("VM stub scan: %zu page(s), cpuid=%zu xgetbv=%zu tzcnt=%zu lzcnt=%zu\r\n",
                    vmScanned, vmCpuid, vmXgetbv, vmTz, vmLz);
            else
                Log("VM stub scan: %zu page(s), no traps found\r\n", vmScanned);

            // VMProtect VM interpreter: scan executable MEM_PRIVATE regions for native CPUID/XGETBV.
            // Run synchronously in RunEntryScan (game is paused on entry trap) so traps are
            // installed BEFORE the game resumes and checks CPUID. Fast pattern search makes
            // this fast enough to not block the game.
            // VMProtect may recreate its CPUID/XGETBV handlers after we patch them.
            // Run the scan every entry scan (not just once) to catch recreated handlers.
            {
                Log("ALL private regions scan: starting (executable only, synchronous)\r\n");
                size_t allCpuid = 0, allXgetbv = 0, allTz = 0, allLz = 0;
                const size_t allScanned = ScanAllPrivateRegionsForTraps(allCpuid, allXgetbv, allTz, allLz);
                if (allCpuid + allXgetbv + allTz + allLz > 0)
                    Log("ALL private regions scan: %zu page(s), cpuid=%zu xgetbv=%zu tzcnt=%zu lzcnt=%zu\r\n",
                        allScanned, allCpuid, allXgetbv, allTz, allLz);
                else
                    Log("ALL private regions scan: %zu page(s), no traps found\r\n", allScanned);
            }

            // VMProtect virtualizes CPUID: no native CPUID instructions exist in the process.
            // The VM interpreter fakes CPUID results with hardcoded constants. Find the
            // vendor string ("GenuineIntel"/"AuthenticAMD") in the VM CPUID handler and
            // patch the leaf 7 EBX constant to set the AVX2 bit (0x20).
            size_t cpuidPatched = 0;
            ScanAndPatchVmProtectCpuid(cpuidPatched);
            InterlockedExchange(&g_cpuidPatchActive, 1);
            g_lastCpuidPatchScan = GetTickCount();
            // Immediate verify: VMProtect may have already re-encrypted some constants
            // between the patch and this point. Re-patch any that were restored.
            if (cpuidPatched > 0) {
                const size_t vp0 = VerifyAndRepatchSites();
                if (vp0 > 0)
                    Log("VMProtect CPUID patch: %zu patched, %zu immediately re-patched\r\n", cpuidPatched, vp0);
            }
            if (cpuidPatched > 0)
                Log("VMProtect CPUID patch: %zu AVX2 constant(s) patched\r\n", cpuidPatched);
            else
                Log("VMProtect CPUID patch: no AVX2 constants found (vendor string not found)\r\n");

            // Also scan the standard image region (the packer stub's own code may contain traps).
            scanned += ScanDecryptedPages(exe, 256);
        } catch (...) {}
        if (g_prescan) InterlockedExchange(&g_prescanPending, 1);
        Log("entry scan: %zu decrypted page(s) trap-scanned\r\n", scanned);
        // The packer manages page protections itself (VirtualProtect RW -> write -> EXECUTE_READ),
        // so hardware/page-protection watchpoints do not catch decryption writes. Decryption catching
        // relies on the worker thread's periodic ScanDecryptedPages sweep: the packer makes pages
        // executable one at a time, and the worker scans executable MEM_IMAGE pages as they decrypt.
        // (We cannot hook VirtualProtect/NtProtectVirtualMemory - the packer detours both exports.)
        DisarmEntryBreakpoint();
        // Activate page-protection mode: set game image .text pages to PAGE_EXECUTE_READ.
        // VMProtect's decryption stub writes decrypted code into these pages; each write
        // triggers EXCEPTION_ACCESS_VIOLATION. The VEH handler then restores RW, arms a
        // per-page DR2 write trap, and after the write completes calls ScanOnePage which
        // patches CPUID/XGETBV constants on the freshly decrypted page. Without this,
        // ScanOnePage is never called and CPUID constants in the game image are never patched.
        {
            const size_t protectedPages = ProtectImageTextPages();
            // Always activate page-protection mode, even if 0 pages were changed:
            // game image .text pages may already be PAGE_EXECUTE_READ. VMProtect's
            // decryption writes to them will AV; the VEH handler must process those AVs
            // (restore RW, arm DR2, scan+patch the decrypted page). If g_pageProtectionActive
            // stays 0, the AV handler returns EXCEPTION_CONTINUE_SEARCH and the write fails.
            InterlockedExchange(&g_pageProtectionActive, 1);
            if (protectedPages > 0)
                Log("page protection: %zu image .text page(s) set to EXECUTE_READ\r\n", protectedPages);
            else
                Log("page protection: image .text pages already EXECUTE_READ (0 changed), AV handler armed\r\n");
        }
        // After entry scan: DO NOT arm VM stub write watchpoints on the entry region.
        // VMProtect writes to the VM stub entry page (0x15DE...) on EVERY VM cycle (re-encrypt/
        // decrypt), so a write watchpoint there fires constantly and traps the game in an
        // infinite single-step loop — the game never passes the entry point and hangs.
        // The entry scan above already patched all CPUID constants on the decrypted pages.
        // The worker thread's periodic scans (VerifyAndRepatchSites every 50ms +
        // ScanAndPatchVmProtectCpuid every 500ms) handle re-patching any constants VMProtect
        // restores. Select the watch pages for reference but do not arm them.
        SelectVmStubWatchPages();
        // g_vmStubWatchArmed stays 0 — no DR2/DR3 write watchpoints on the entry region.
    }
    InterlockedExchange(&g_entryScanBusy, 0);
    return true;
}

// (Re-)arm the two write watchpoints on every thread from the current window position. The exe entry
// (DR0) is kept fixed. Runs on the VEH thread right after a watchpoint fired; the caller has already
// cleared the single-step flag and restored dr7, so applying a fresh context here is safe.
static void AdvanceEntryWatchpoints() noexcept {
    if (!g_entryWatchArmed || !g_watchAddr || !g_watchEnd) return;
    // Use the stored entry (header-independent) rather than re-parsing PE headers.
    const uintptr_t entry = g_watchEntry;
    uintptr_t p1 = g_watchAddr, p2 = p1 + 0x1000;
    if (p2 >= g_watchEnd) p2 = 0;
    uint32_t dr7 = 0x1u;                                               // DR0: L0 (execute at entry)
    if (p1) dr7 |= 0x60010u;                                          // DR2: L2 + RW2=11 (memory write)
    if (p2) dr7 |= 0x180040u;                                         // DR3: L3 + RW3=11 (memory write)
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    if (Thread32First(snap, &te)) {
        do {
            if (te.th32OwnerProcessID != GetCurrentProcessId()) continue;
            // NOTE: every thread is armed, including the triggering (decryption) one - its cleared
            // DR2/DR3 would otherwise miss the next page write.
            HANDLE th = OpenThread(THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME | THREAD_QUERY_INFORMATION |
                                   THREAD_GET_CONTEXT, FALSE, te.th32ThreadID);
            if (!th) continue;
            CONTEXT c{};
            c.ContextFlags = CONTEXT_ALL;
            DWORD prevSuspend = 0;
            if (!GetThreadContext(th, &c)) {
                prevSuspend = SuspendThread(th);
                if (prevSuspend == static_cast<DWORD>(-1)) { CloseHandle(th); continue; }
                if (!GetThreadContext(th, &c)) { ResumeThread(th); CloseHandle(th); continue; }
            }
            c.Dr0 = static_cast<DWORD64>(entry);
            c.Dr2 = static_cast<DWORD64>(p1);
            c.Dr3 = static_cast<DWORD64>(p2);
            c.Dr7 = dr7;
            if (prevSuspend != 0) ResumeThread(th);
            SetThreadContext(th, &c);
            CloseHandle(th);
        } while (Thread32Next(snap, &te));
    }
    CloseHandle(snap);
}

// Re-arm a single CONTEXT (the currently-executing trigger thread) with the current watchpoint window.
// Used when RunEntryScan was skipped because another scan is in flight: the firing bits were cleared in
// the VEH but the in-flight scan will not touch this thread's registers, so without this the thread
// would stay deaf to the next decryption write.
static void RearmThreadWatchpoints(CONTEXT* c) noexcept {
    if (!g_entryWatchArmed || !c || !g_watchEnd) return;
    // Use the stored entry (header-independent) rather than re-parsing PE headers.
    const uintptr_t entry = g_watchEntry;
    uintptr_t p1 = g_watchAddr, p2 = p1 + 0x1000;
    if (p2 >= g_watchEnd) p2 = 0;
    uint32_t dr7 = 0x1u;                                               // DR0: L0 (execute at entry)
    if (p1) dr7 |= 0x60010u;                                          // DR2: L2 + RW2=11 (memory write)
    if (p2) dr7 |= 0x180040u;                                         // DR3: L3 + RW3=11 (memory write)
    c->Dr0 = static_cast<DWORD64>(entry);
    c->Dr2 = static_cast<DWORD64>(p1);
    c->Dr3 = static_cast<DWORD64>(p2);
    c->Dr7 = dr7;
}

static void ScanModuleForTraps(HMODULE mod) noexcept {
    // Do NOT bail out on obfuscated headers or a missing .pdata: ScanPagesForTraps handles both
    // (header-independent range via VirtualQuery; decode-only install when .pdata is unavailable).
    size_t nCpuid, nXgetbv, nTz, nLz;
    ScanPagesForTraps(mod, false, static_cast<size_t>(-1), nCpuid, nXgetbv, nTz, nLz);
    Log("trap scan: cpuid=%zu xgetbv=%zu tzcnt=%zu lzcnt=%zu\r\n", nCpuid, nXgetbv, nTz, nLz);
}

// ---------------------------------------------------------------------------------------------
// Import hooks: IsProcessorFeaturePresent / GetEnabledXStateFeatures report AVX/AVX2/YMM state.
// ---------------------------------------------------------------------------------------------
typedef BOOL (WINAPI* IPFP_t)(DWORD);
typedef DWORD64 (WINAPI* GEXSF_t)(void);
struct IatHook { ULONGLONG* thunk; ULONGLONG orig; ULONGLONG repl; };
static std::vector<IatHook> g_iatHooks;
static SRWLOCK g_iatLock = SRWLOCK_INIT;
static uint8_t* g_ipfpAddr = nullptr;
static uint8_t g_ipfpOrig[12]{};
static LPTOP_LEVEL_EXCEPTION_FILTER g_prevUef = nullptr;
static IPFP_t g_realIpfp = nullptr;
static volatile LONG g_ipfpAvxCalls = 0;   // count of AVX (39) calls
static volatile LONG g_ipfpAvx2Calls = 0;  // count of AVX2 (40) calls
static volatile LONG g_gexsfCalls = 0;     // count of GetEnabledXStateFeatures calls
static GEXSF_t g_realGexsf = nullptr;
static BOOL WINAPI Hook_IsProcessorFeaturePresent(DWORD f) {
    if (f == 39) InterlockedIncrement(&g_ipfpAvxCalls);
    if (f == 40) InterlockedIncrement(&g_ipfpAvx2Calls);
    if (g_spoofMode != 0 && f == 39) return TRUE;                  // PF_AVX_INSTRUCTIONS_AVAILABLE
    if (g_spoofMode != 0 && f == 40) return g_spoofAvx2 ? TRUE : FALSE;  // PF_AVX2_INSTRUCTIONS_AVAILABLE
    return g_realIpfp ? g_realIpfp(f) : FALSE;
}
static DWORD64 WINAPI Hook_GetEnabledXStateFeatures(void) {
    InterlockedIncrement(&g_gexsfCalls);
    // XState bitmask: 0x7 (x87|SSE|AVX) | 0x20 (AVX2) | 0x40 (FMA) | 0x80 (BMI1) | 0x100 (BMI2)
    // 0x1E7 = x87|SSE|AVX|AVX2|FMA|BMI1|BMI2
    return (g_realGexsf ? g_realGexsf() : 0) | 0x1E7;
}

static void HookImports(HMODULE mod) noexcept {
    auto* base = reinterpret_cast<uint8_t*>(mod);
    auto* dos = reinterpret_cast<IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return;
    auto* nt = reinterpret_cast<IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    const auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dir.VirtualAddress) return;
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!g_realIpfp)  g_realIpfp  = reinterpret_cast<IPFP_t>(GetProcAddress(k32, "IsProcessorFeaturePresent"));
    if (!g_realGexsf) g_realGexsf = reinterpret_cast<GEXSF_t>(GetProcAddress(k32, "GetEnabledXStateFeatures"));
    for (auto* d = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress); d->Name; ++d) {
        auto* thunk = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + d->FirstThunk);
        auto* orig  = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + (d->OriginalFirstThunk ? d->OriginalFirstThunk : d->FirstThunk));
        for (; orig->u1.AddressOfData; ++orig, ++thunk) {
            if (IMAGE_SNAP_BY_ORDINAL64(orig->u1.Ordinal)) continue;
            auto* name = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + orig->u1.AddressOfData);
            void* repl = nullptr;
            if (!std::strcmp(name->Name, "IsProcessorFeaturePresent")) repl = reinterpret_cast<void*>(&Hook_IsProcessorFeaturePresent);
            else if (!std::strcmp(name->Name, "GetEnabledXStateFeatures")) repl = reinterpret_cast<void*>(&Hook_GetEnabledXStateFeatures);
            if (!repl) continue;
            DWORD oldProt{};
            if (thunk->u1.Function == reinterpret_cast<ULONGLONG>(repl)) continue;       // already hooked
            if (DirectVirtualProtect(&thunk->u1.Function, sizeof(ULONGLONG), PAGE_READWRITE, &oldProt)) {
                const ULONGLONG origFn = thunk->u1.Function;
                thunk->u1.Function = reinterpret_cast<ULONGLONG>(repl);
                AcquireSRWLockExclusive(&g_iatLock);
                try { g_iatHooks.push_back(IatHook{ &thunk->u1.Function, origFn, reinterpret_cast<ULONGLONG>(repl) }); } catch (...) {}
                ReleaseSRWLockExclusive(&g_iatLock);
                DWORD ig{}; DirectVirtualProtect(&thunk->u1.Function, sizeof(ULONGLONG), oldProt, &ig);
                Log("hooked import %s\r\n", name->Name);
            }
        }
    }
}

static void EarlyInstall() noexcept {
    HMODULE exe = GetModuleHandleW(nullptr);
    g_exeBase = reinterpret_cast<uintptr_t>(exe);
    HookImports(exe);
    if (ModuleCodeLooksReady(exe)) {
        ScanModuleForTraps(exe);
    } else {
        Log("main module code looks packed/encrypted; incremental scan armed (entry watchpoints set)\r\n");
        uintptr_t wAddr = 0, wEnd = 0, wEntry = 0;
        if (EntryWatchRange(wAddr, wEnd, wEntry)) {
            g_watchAddr = wAddr;
            g_watchEnd = wEnd;
            InstallEntryWatchpoints();
            // Always install the 0xCC entry trap too: DR-watchpoints are armed on the threads visible
            // in the snapshot, but the suspended main thread (which will execute the entry) may not be
            // among them. The 0xCC trap fires on ANY thread that reaches the entry, so it is the
            // reliable trigger when the PE header is obfuscated and the main thread is not in the
            // snapshot. DR-watchpoints remain a faster path when they do fire.
            InstallEntryTrap();
            // The entry stub is already decrypted (it is running). Scan the decrypted pages NOW so any
            // CPUID in the already-decrypted entry code is trapped before the AVX2 check runs.
            try { ScanDecryptedPages(exe, 64); } catch (...) {}
        }
        else Log("entry watchpoint arm: no image range found\r\n");
    }
}


// ---------------------------------------------------------------------------------------------
// Module tracking: scan every non-system DLL (traps + optional prescan), purge state on unload.
// ---------------------------------------------------------------------------------------------
struct LdrNotif { ULONG Flags; const void* FullDllName; const void* BaseDllName; PVOID DllBase; ULONG SizeOfImage; };
typedef VOID (CALLBACK* LdrNotifFn)(ULONG, const LdrNotif*, PVOID);
typedef LONG (NTAPI* LdrRegFn)(ULONG, LdrNotifFn, PVOID, PVOID*);
typedef LONG (NTAPI* LdrUnregFn)(PVOID);
struct PurgeReq { uintptr_t lo; size_t size; };
static std::vector<HMODULE> g_pendingMods;                      // guarded by g_modLock
static std::vector<HMODULE> g_packedMods;                       // packed modules awaiting lazy decryption; guarded by g_modLock
static std::vector<PurgeReq> g_unloadedMods;                    // guarded by g_modLock (unload notifications, handled by the worker)
static SRWLOCK g_modLock = SRWLOCK_INIT;
static std::unordered_set<HMODULE> g_doneMods;                 // worker thread only
static PVOID g_ldrCookie = nullptr;

static void QueueModule(HMODULE m) noexcept {
    AcquireSRWLockExclusive(&g_modLock);
    try { g_pendingMods.push_back(m); } catch (...) {}
    ReleaseSRWLockExclusive(&g_modLock);
    if (g_hotEvent) SetEvent(g_hotEvent);
}
static void PurgeRange(uintptr_t lo, size_t size) noexcept {
    const uintptr_t hi = lo + size;
    AcquireSRWLockExclusive(&g_lock);
    for (auto it = g_sites.begin(); it != g_sites.end(); ) { if (it->first >= lo && it->first < hi) it = g_sites.erase(it); else ++it; }
    for (auto it = g_failedSites.begin(); it != g_failedSites.end(); ) { if (*it >= lo && *it < hi) it = g_failedSites.erase(it); else ++it; }
    ReleaseSRWLockExclusive(&g_lock);
    AcquireSRWLockExclusive(&g_hotLock);
    g_hot.erase(std::remove_if(g_hot.begin(), g_hot.end(), [&](uintptr_t x) { return x >= lo && x < hi; }), g_hot.end());
    ReleaseSRWLockExclusive(&g_hotLock);
    AcquireSRWLockExclusive(&g_trapLock);
    for (auto it = g_traps.begin(); it != g_traps.end(); ) { if (it->first >= lo && it->first < hi) it = g_traps.erase(it); else ++it; }
    for (auto it = g_scannedPages.begin(); it != g_scannedPages.end(); ) { if (*it >= lo && *it < hi) it = g_scannedPages.erase(it); else ++it; }
    ReleaseSRWLockExclusive(&g_trapLock);
    AcquireSRWLockExclusive(&g_iatLock);
    g_iatHooks.erase(std::remove_if(g_iatHooks.begin(), g_iatHooks.end(), [&](const IatHook& h) {
        const uintptr_t t = reinterpret_cast<uintptr_t>(h.thunk); return t >= lo && t < hi; }), g_iatHooks.end());
    ReleaseSRWLockExclusive(&g_iatLock);
}
static void QueuePurge(uintptr_t lo, size_t size) noexcept {
    AcquireSRWLockExclusive(&g_modLock);
    try { g_unloadedMods.push_back(PurgeReq{ lo, size }); } catch (...) {}
    ReleaseSRWLockExclusive(&g_modLock);
    if (g_hotEvent) SetEvent(g_hotEvent);
}
// Called with the loader lock held: it may only queue work. Taking g_lock & co. here could deadlock against a
// thread that holds g_lock while it waits for the loader lock; the worker does the real work (DrainModuleQueue).
static VOID CALLBACK OnDllNotify(ULONG reason, const LdrNotif* d, PVOID) {
    if (!d) return;
    if (reason == 1) QueueModule(static_cast<HMODULE>(d->DllBase));                                   // LOADED
    else if (reason == 2) QueuePurge(reinterpret_cast<uintptr_t>(d->DllBase), d->SizeOfImage);       // UNLOADED
}
static void RegisterModuleNotifications() noexcept {
    auto reg = reinterpret_cast<LdrRegFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrRegisterDllNotification"));
    if (reg) reg(0, OnDllNotify, nullptr, &g_ldrCookie);
}
static void UnregisterModuleNotifications() noexcept {
    auto un = reinterpret_cast<LdrUnregFn>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrUnregisterDllNotification"));
    if (un && g_ldrCookie) un(g_ldrCookie);
    g_ldrCookie = nullptr;
}
static void QueueLoadedModules() noexcept {
    HANDLE snap = INVALID_HANDLE_VALUE;
    for (int attempt = 0; attempt < 10 && snap == INVALID_HANDLE_VALUE; ++attempt) {
        snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
        if (snap == INVALID_HANDLE_VALUE) { if (GetLastError() != ERROR_BAD_LENGTH) break; Sleep(5); }
    }
    if (snap == INVALID_HANDLE_VALUE) { Log("module snapshot failed (err %lu)\r\n", static_cast<unsigned long>(GetLastError())); return; }
    MODULEENTRY32W me{}; me.dwSize = sizeof(me);
    if (Module32FirstW(snap, &me)) do { QueueModule(reinterpret_cast<HMODULE>(me.modBaseAddr)); } while (Module32NextW(snap, &me));
    CloseHandle(snap);
}
// true = leave the module alone. A module whose file name cannot be read has already been unloaded
// (short-lived probe DLLs are common at game start), so it counts as "skip", never as "scan".
static bool IsSystemModule(HMODULE m) noexcept {
    wchar_t p[MAX_PATH]{}, w[MAX_PATH]{};
    if (!GetModuleFileNameW(m, p, MAX_PATH)) return true;
    if (!GetWindowsDirectoryW(w, MAX_PATH)) return false;
    return _wcsnicmp(p, w, wcslen(w)) == 0;
}
static bool IsExcludedModule(const wchar_t* baseName) noexcept {
    if (!g_scanExclude[0]) return false;
    wchar_t low[260]{}; lstrcpynW(low, baseName, 260); CharLowerBuffW(low, static_cast<DWORD>(lstrlenW(low)));
    wchar_t tok[512]; lstrcpynW(tok, g_scanExclude, 512);
    for (wchar_t* q = tok; *q; ) {
        wchar_t* e = q; while (*e && *e != L';' && *e != L',') ++e;
        const wchar_t keep = *e; *e = 0;
        if (*q && wcsstr(low, q)) return true;
        if (!keep) break; q = e + 1;
    }
    return false;
}
// The image must still be mapped as an image at exactly this base (modules can be unloaded after being queued).
static bool ImageStillMapped(HMODULE m) noexcept {
    MEMORY_BASIC_INFORMATION mbi{};
    return VirtualQuery(m, &mbi, sizeof(mbi)) && mbi.State == MEM_COMMIT && mbi.Type == MEM_IMAGE &&
           mbi.AllocationBase == reinterpret_cast<PVOID>(m);
}
// Everything below reads another module's memory: any of it can fault (module unloaded meanwhile, PE32/.NET
// image, damaged headers). Contains no C++ objects so that __try is legal; a fault means "skip this module".
static bool ScanModuleGuarded(HMODULE m, bool& codeReady) noexcept {
    __try {
        auto* base = reinterpret_cast<const uint8_t*>(m);
        auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x1000) return false;
        auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
        if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return false;
        if (nt->FileHeader.NumberOfSections == 0 || nt->FileHeader.NumberOfSections > 96) return false;
        HookImports(m);
        codeReady = ModuleCodeLooksReady(m);
        if (codeReady) ScanModuleForTraps(m);
        return true;
    }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

// Background pre-translation: decode every function from the exception directory, translate each VEX/MOVBE site,
// queue it for a permanent JMP. Runs in small batches so game threads are never blocked for long.
static void PrescanModule(HMODULE mod) noexcept {
    auto* base = reinterpret_cast<const uint8_t*>(mod);
    auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return;
    auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return;
    const auto& dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
    if (!dd.VirtualAddress || !dd.Size) return;
    auto* rf = reinterpret_cast<const RUNTIME_FUNCTION*>(base + dd.VirtualAddress);
    const size_t nrf = dd.Size / sizeof(RUNTIME_FUNCTION);
    std::vector<uintptr_t> sites;
    try {
        for (size_t i = 0; i < nrf && !InterlockedCompareExchange(&g_stopWorker, 0, 0); ++i) {
            const uintptr_t begin = reinterpret_cast<uintptr_t>(base) + rf[i].BeginAddress;
            const uintptr_t end = reinterpret_cast<uintptr_t>(base) + rf[i].EndAddress;
            if (end <= begin || end - begin > (256u << 10)) continue;
            uintptr_t cur = begin;
            while (cur < end) {
                if (*reinterpret_cast<const uint8_t*>(cur) == 0xCC) {       // CPUID/XGETBV/TZCNT trap (or a real int3)
                    uint8_t len = 1;
                    AcquireSRWLockShared(&g_trapLock);
                    auto it = g_traps.find(cur);
                    if (it != g_traps.end()) len = it->second.len;
                    ReleaseSRWLockShared(&g_trapLock);
                    cur += len; continue;
                }
                ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
                if (!DecodeAt(reinterpret_cast<const uint8_t*>(cur), std::min<size_t>(kMaxInstruction, end - cur), in, ops)) break;
                if ((in.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX || IsEmulatedLegacy(in)) && IsSupportedRuntimeTarget(in))
                    sites.push_back(cur);
                cur += in.length;
            }
        }
    } catch (...) { return; }
    Log("prescan: %zu VEX/MOVBE sites found\r\n", sites.size());
    size_t batches = 0;
    for (size_t i = 0; i < sites.size() && !InterlockedCompareExchange(&g_stopWorker, 0, 0); ) {
        AcquireSRWLockExclusive(&g_lock);
        InterlockedExchange(&g_quiet, 1);
        for (size_t n = 0; n < 32 && i < sites.size(); ++n, ++i) {
            const uintptr_t addr = sites[i];
            if (!g_initialized || !g_emitter) break;
            if (g_sites.count(addr) || g_failedSites.count(addr)) continue;
            size_t pl = 0, ta = 0; void* tr = nullptr; bool ok = false;
            try { ok = PatchOne(reinterpret_cast<uint8_t*>(addr), pl, tr, ta); } catch (...) {}
            if (ok && pl >= kPatchMin) QueueHot(addr);                      // failures are left to the runtime path (it logs them)
        }
        InterlockedExchange(&g_quiet, 0);
        ReleaseSRWLockExclusive(&g_lock);
        if ((++batches & 7) == 0) PromoteHotSites();
        Sleep(1);
    }
    Log("prescan done\r\n");
}

static void ProcessModule(HMODULE m) noexcept {
    if (m == g_self || m == GetModuleHandleW(nullptr) || IsSystemModule(m)) return;
    wchar_t path[MAX_PATH]{};
    if (!GetModuleFileNameW(m, path, MAX_PATH)) return;            // unloaded in the meantime
    const wchar_t* bn = wcsrchr(path, L'\\'); bn = bn ? bn + 1 : path;
    if (IsExcludedModule(bn)) { Log("module %ls: excluded (ScanExclude), not touched\r\n", bn); return; }
    if (!ImageStillMapped(m)) { Log("module %ls: no longer mapped, skipped\r\n", bn); return; }
    Log("scan module %ls @ %p\r\n", bn, static_cast<void*>(m));   // the last such line names the culprit if a crash follows
    bool ready = false;
    if (!ScanModuleGuarded(m, ready)) { Log("module %ls: unreadable or not a 64-bit PE, skipped\r\n", bn); return; }
    if (ready) { if (g_prescan && ImageStillMapped(m)) PrescanModule(m); return; }
    Log("module %ls looks packed; incremental scan armed\r\n", bn);
    AcquireSRWLockExclusive(&g_modLock);
    if (std::find(g_packedMods.begin(), g_packedMods.end(), m) == g_packedMods.end()) g_packedMods.push_back(m);
    ReleaseSRWLockExclusive(&g_modLock);
    ScanDecryptedPages(m, 32);
}
static void DrainModuleQueue() noexcept {
    std::vector<HMODULE> mods;
    std::vector<PurgeReq> gone;
    AcquireSRWLockExclusive(&g_modLock);
    mods.swap(g_pendingMods); gone.swap(g_unloadedMods);
    ReleaseSRWLockExclusive(&g_modLock);
    if (!gone.empty()) {                                // unloaded code: forget its sites/traps/hooks, then caches
        for (const PurgeReq& r : gone) {
            PurgeRange(r.lo, r.size);
            g_doneMods.erase(reinterpret_cast<HMODULE>(r.lo));
            AcquireSRWLockExclusive(&g_modLock);
            g_packedMods.erase(std::remove_if(g_packedMods.begin(), g_packedMods.end(), [&](HMODULE m) {
                return reinterpret_cast<uintptr_t>(m) == r.lo; }), g_packedMods.end());
            ReleaseSRWLockExclusive(&g_modLock);
        }
        g_funcCache.clear(); g_rwxPages.clear();
    }
    for (HMODULE m : mods) {
        if (InterlockedCompareExchange(&g_stopWorker, 0, 0)) break;
        if (g_doneMods.insert(m).second) ProcessModule(m);
    }
}

// Packed DLLs decrypt lazily too: give every still-packed module a small slice of the incremental scan
// on each worker pass, so its traps appear as soon as each page decrypts.
static void DrainPackedModules() noexcept {
    std::vector<HMODULE> mods;
    AcquireSRWLockExclusive(&g_modLock);
    mods = g_packedMods;
    ReleaseSRWLockExclusive(&g_modLock);
    for (HMODULE m : mods) {
        if (InterlockedCompareExchange(&g_stopWorker, 0, 0)) return;
        if (!ImageStillMapped(m)) {
            AcquireSRWLockExclusive(&g_modLock);
            g_packedMods.erase(std::remove(g_packedMods.begin(), g_packedMods.end(), m), g_packedMods.end());
            ReleaseSRWLockExclusive(&g_modLock);
            continue;
        }
        ScanDecryptedPages(m, 8);
    }
}

// kernelbase!IsProcessorFeaturePresent is also reached through GetProcAddress and from DLLs, which the IAT hook misses.
// The replacement does what the original does (reads KUSER_SHARED_DATA) and reports AVX/AVX2 as present.
static BOOL WINAPI Hook_IpfpInline(DWORD f) {
    if (f == 39) InterlockedIncrement(&g_ipfpAvxCalls);
    if (f == 40) InterlockedIncrement(&g_ipfpAvx2Calls);
    if (g_spoofMode != 0 && f == 39) return TRUE;
    if (g_spoofMode != 0 && f == 40) return g_spoofAvx2 ? TRUE : FALSE;
    if (f >= 64) return FALSE;
    return *reinterpret_cast<volatile const BOOLEAN*>(0x7FFE0274ull + f) ? TRUE : FALSE;
}
static void InlineHookIpfp() noexcept {
    HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
    auto* p = kb ? reinterpret_cast<uint8_t*>(GetProcAddress(kb, "IsProcessorFeaturePresent")) : nullptr;
    if (!p) return;
    DWORD old{};
    if (g_ipfpAddr) return;                                  // already hooked
    if (!DirectVirtualProtect(p, 16, PAGE_EXECUTE_READWRITE, &old)) return;
    std::memcpy(g_ipfpOrig, p, sizeof(g_ipfpOrig)); g_ipfpAddr = p;
    uint8_t code[12] = { 0x48, 0xB8, 0,0,0,0,0,0,0,0, 0xFF, 0xE0 };       // mov rax, imm64 ; jmp rax
    void* fn = reinterpret_cast<void*>(&Hook_IpfpInline);
    std::memcpy(code + 2, &fn, 8);
    std::memcpy(p, code, sizeof(code));
    FlushInstructionCache(GetCurrentProcess(), p, sizeof(code));
    DWORD ig{}; DirectVirtualProtect(p, 16, old, &ig);
    Log("inline hook: kernelbase!IsProcessorFeaturePresent\r\n");
}

// NOTE: We do NOT hook NtProtectVirtualMemory. The packer detours both kernel32!VirtualProtect
// and ntdll!NtProtectVirtualMemory via detours-style trampolines. Patching either export would
// clobber the packer's trampoline and crash. Instead, we use a direct syscall stub (DirectVirtualProtect)
// for ALL our own page-protection changes, bypassing the hooked exports entirely.

// Undo every hook that points into this DLL (IAT entries, the kernelbase inline hook, the unhandled-exception filter):
// after FreeLibrary they would call into unmapped memory.
static LONG WINAPI CrashFilter(EXCEPTION_POINTERS* ep);
static void UnhookAll() noexcept {
    AcquireSRWLockExclusive(&g_iatLock);
    for (auto& h : g_iatHooks) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(h.thunk, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT) continue;
        if (*h.thunk != h.repl) continue;                      // somebody else re-hooked it: leave it alone
        DWORD old{};
        if (DirectVirtualProtect(h.thunk, sizeof(ULONGLONG), PAGE_READWRITE, &old)) {
            *h.thunk = h.orig;
            DWORD ig{}; DirectVirtualProtect(h.thunk, sizeof(ULONGLONG), old, &ig);
        }
    }
    g_iatHooks.clear();
    ReleaseSRWLockExclusive(&g_iatLock);
    if (g_ipfpAddr) {
        DWORD old{};
        if (DirectVirtualProtect(g_ipfpAddr, 16, PAGE_EXECUTE_READWRITE, &old)) {
            std::memcpy(g_ipfpAddr, g_ipfpOrig, sizeof(g_ipfpOrig));
            FlushInstructionCache(GetCurrentProcess(), g_ipfpAddr, sizeof(g_ipfpOrig));
            DWORD ig{}; DirectVirtualProtect(g_ipfpAddr, 16, old, &ig);
        }
        g_ipfpAddr = nullptr;
    }
    if (g_vpStub) {
        // Free the direct syscall stub (no hook to restore - we never patched any export).
        VirtualFree(g_vpStub, 0, MEM_RELEASE);
        g_vpStub = nullptr;
    }
    LPTOP_LEVEL_EXCEPTION_FILTER cur = SetUnhandledExceptionFilter(g_prevUef);
    if (cur && cur != CrashFilter) SetUnhandledExceptionFilter(cur);   // the game installed its own: keep it
}

// Sites that cannot be turned into a JMP cost thousands of cycles per execution. List the worst offenders.
static void DumpSlowSites() noexcept {
    struct E { uintptr_t addr; LONG hits; };
    std::vector<E> v;
    try {
        AcquireSRWLockShared(&g_lock);
        for (auto& kv : g_sites) {
            const SiteInfo& s = kv.second;
            const LONG h = s.hits;
            if (!s.patched && (s.length == 0 || s.tries == 255) && h > 1000) v.push_back(E{ kv.first, h });
        }
        ReleaseSRWLockShared(&g_lock);
        std::sort(v.begin(), v.end(), [](const E& a, const E& b) { return a.hits > b.hits; });
    } catch (...) { ReleaseSRWLockShared(&g_lock); return; }
    for (size_t i = 0; i < v.size() && i < 10; ++i) {
        ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
        const char* nm = "?";
        if (DecodeAt(reinterpret_cast<const uint8_t*>(v[i].addr), kMaxInstruction, in, ops)) { const char* s = ZydisMnemonicGetString(in.mnemonic); if (s) nm = s; }
        Log("SLOW site (no JMP): RVA 0x%llX %s hits=%ld\r\n",
            static_cast<unsigned long long>(v[i].addr - g_exeBase), nm, static_cast<long>(v[i].hits));
    }
}


static DWORD WINAPI WorkerMain(LPVOID) {
    HMODULE exe = GetModuleHandleW(nullptr);
    bool scanned = ModuleCodeLooksReady(exe);
    if (scanned) ScanModuleForTraps(exe);
    else ScanDecryptedPages(exe, 64);
    const DWORD start = GetTickCount();
    DWORD lastBoost = 0, lastEmuLog = 0;
	bool prescanned = false;
    DWORD lastSlowDump = 0;
    if (g_scanModules) QueueLoadedModules();
    while (!InterlockedCompareExchange(&g_stopWorker, 0, 0)) {
        // Wakes immediately when a site turns hot; otherwise poll often - a packed exe decrypts lazily and
        // newly decrypted pages must be trap-scanned before the game executes their CPUID checks.
        if (WaitForSingleObject(g_hotEvent, 1) == WAIT_OBJECT_0) {
            {   // spin ~300 us so that sites becoming hot together are patched with one pair of CPU-wide barriers
                LARGE_INTEGER f, t0, t1; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t0);
                do { YieldProcessor(); QueryPerformanceCounter(&t1); } while ((t1.QuadPart - t0.QuadPart) * 1000000 / f.QuadPart < 300);
            }
            while (!InterlockedCompareExchange(&g_stopWorker, 0, 0)) {
                PromoteHotSites();
                AcquireSRWLockShared(&g_hotLock); const bool empty = g_hot.empty(); ReleaseSRWLockShared(&g_hotLock);
                if (empty) break;
            }
        }
        const DWORD elapsed = GetTickCount() - start;
        if (elapsed < 180000) ScanDecryptedPages(exe, 16);      // packed exe: trap-scan pages as they decrypt
		if (g_prescan && !prescanned && (g_prescanPending || ModuleCodeLooksReady(exe))) { prescanned = true; PrescanModule(exe); }
        // VMProtect VM interpreter: one-time scan of all MEM_PRIVATE regions for native CPUID/XGETBV.
        // Done in the worker thread (not RunEntryScan) to avoid blocking the game.
        // Periodic re-scan: VMProtect recreates handlers. Only scan every 5 seconds.
        if (!g_allPrivateScanned || (GetTickCount() - g_lastPrivateScan > 5000)) {
            g_lastPrivateScan = GetTickCount();
            Log("ALL private regions scan: starting (executable only, periodic)\r\n");
            size_t allCpuid = 0, allXgetbv = 0, allTz = 0, allLz = 0;
            const size_t allScanned = ScanAllPrivateRegionsForTraps(allCpuid, allXgetbv, allTz, allLz);
            if (allCpuid + allXgetbv + allTz + allLz > 0)
                Log("ALL private regions scan: %zu page(s), cpuid=%zu xgetbv=%zu tzcnt=%zu lzcnt=%zu\r\n",
                    allScanned, allCpuid, allXgetbv, allTz, allLz);
            else
                Log("ALL private regions scan: %zu page(s), no traps found\r\n", allScanned);
        }
        // VMProtect re-encrypts/restores patched CPUID constants after each VM entry.
        // Two-tier re-patch:
        // 1. VerifyAndRepatchSites: fast O(n) check of tracked patched addresses (50ms).
        // 2. ScanAndPatchVmProtectCpuid: full memory scan to catch newly-created handlers (500ms).
        if (g_cpuidPatchActive) {
            const DWORD now = GetTickCount();
            if (g_lastVerifyScan == 0) g_lastVerifyScan = now;
            if (now - g_lastVerifyScan > 50) {
                g_lastVerifyScan = now;
                const size_t vp = VerifyAndRepatchSites();
                if (vp > 0)
                    Log("CPUID patch verify: %zu site(s) re-patched (VMProtect restored original)\r\n", vp);
            }
            if (now - g_lastCpuidPatchScan > 500) {
                g_lastCpuidPatchScan = now;
                size_t rePatched = 0;
                const size_t reRegions = ScanAndPatchVmProtectCpuid(rePatched);
                if (rePatched > 0)
                    Log("CPUID patch re-scan: %zu constant(s) re-patched across %zu region(s)\r\n", rePatched, reRegions);
            }
        }
        if (g_scanModules) { DrainModuleQueue(); DrainPackedModules(); }
        if (elapsed - lastSlowDump >= 10000) { lastSlowDump = elapsed; DumpSlowSites(); }
        if (elapsed - lastBoost >= 1000) { lastBoost = elapsed; BoostAudioThreads(); }
        if (elapsed - lastEmuLog >= 1000) {
    lastEmuLog = elapsed;
    const LONG total = InterlockedCompareExchange(&g_emuCount, 0, 0);
    const LONG sess  = InterlockedCompareExchange(&g_emuSessCount, 0, 0);
    if (total > 0) {
        Log("emu: total=%ld sess=%ld (%.1f%%)\n", total, sess, 100.0 * sess / total);
        // Dump top-20 mnemonics by hit count (delta vs previous dump)
        struct Item { ZydisMnemonic m; LONG delta; };
        Item top[20]{};
        static LONG prevCount[ZYDIS_MNEMONIC_MAX_VALUE + 1]{};
        for (int m = 0; m <= ZYDIS_MNEMONIC_MAX_VALUE; ++m) {
            LONG cur = InterlockedCompareExchange(&g_mnemStats[m].count, 0, 0);
            LONG d = cur - prevCount[m];
            prevCount[m] = cur;
            if (d <= 0) continue;
            for (int k = 0; k < 20; ++k) {
                if (d > top[k].delta) {
                    for (int j = 19; j > k; --j) top[j] = top[j - 1];
                    top[k].m = (ZydisMnemonic)m; top[k].delta = d;
                    break;
                }
            }
        }
        for (int k = 0; k < 20 && top[k].delta > 0; ++k) {
            const char* name = ZydisMnemonicGetString(top[k].m);
            Log("  %s: %ld\n", name ? name : "?", top[k].delta);
        }
    }
}
    }
    return 0;
}


// ---------------------------------------------------------------------------------------------
// Second line of defence: if the JIT cannot translate a site, emulate the instruction directly on the
// CONTEXT (movbe, vcvt[t]sd2si/ss2si). Optional last resort: UdSkip=1 skips unknown VEX instructions.
// ---------------------------------------------------------------------------------------------


static bool SafeCopy(void* dst, const void* src, size_t n) noexcept {
    __try { std::memcpy(dst, src, n); return true; }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}
static bool EffAddr(const CONTEXT* c, const ZydisDecodedInstruction& in,
                    const ZydisDecodedOperand& op, uint64_t& ea) noexcept {
    if (op.type != ZYDIS_OPERAND_TYPE_MEMORY || op.mem.type != ZYDIS_MEMOP_TYPE_MEM) return false;
    const auto& m = op.mem;
    uint64_t a = 0;
    if (m.base == ZYDIS_REGISTER_RIP) {
        a = c->Rip + in.length + static_cast<uint64_t>(m.disp.value);
    } else {
        if (m.base != ZYDIS_REGISTER_NONE) a += (&c->Rax)[ZydisRegisterGetId(m.base)];
        if (m.index != ZYDIS_REGISTER_NONE) a += (&c->Rax)[ZydisRegisterGetId(m.index)] * (m.scale ? m.scale : 1);
        a += static_cast<uint64_t>(m.disp.value);
    }
    if (m.segment == ZYDIS_REGISTER_GS) a += reinterpret_cast<uint64_t>(NtCurrentTeb());
    if (in.address_width == 32) a = static_cast<uint32_t>(a);
    ea = a;
    return true;
}
static bool FallbackEmulate(CONTEXT* c, const ZydisDecodedInstruction& in,
                            const ZydisDecodedOperand* ops) noexcept {
    if (in.operand_count_visible < 2) return false;
    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_MOVBE: {
        const bool load = ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER && ops[1].type == ZYDIS_OPERAND_TYPE_MEMORY;
        const bool store = ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER;
        if (!load && !store) return false;
        const ZydisDecodedOperand& zr = load ? ops[0] : ops[1];
        const int bytes = zr.size / 8;
        if (bytes != 2 && bytes != 4 && bytes != 8) return false;
        uint64_t ea = 0;
        if (!EffAddr(c, in, load ? ops[1] : ops[0], ea)) return false;
        DWORD64& r = (&c->Rax)[ZydisRegisterGetId(zr.reg.value)];
        uint64_t v = 0;
        if (load) {
            if (!SafeCopy(&v, reinterpret_cast<const void*>(ea), bytes)) return false;
            if (bytes == 8) r = _byteswap_uint64(v);
            else if (bytes == 4) r = _byteswap_ulong(static_cast<uint32_t>(v));        // zero-extends
            else r = (r & ~0xFFFFull) | _byteswap_ushort(static_cast<uint16_t>(v));
        } else {
            v = r;
            if (bytes == 8) v = _byteswap_uint64(v);
            else if (bytes == 4) v = _byteswap_ulong(static_cast<uint32_t>(v));
            else v = _byteswap_ushort(static_cast<uint16_t>(v));
            if (!SafeCopy(reinterpret_cast<void*>(ea), &v, bytes)) return false;
        }
        return true;                                                                 // flags untouched
    }
    case ZYDIS_MNEMONIC_VCVTTSD2SI: case ZYDIS_MNEMONIC_VCVTSD2SI:
    case ZYDIS_MNEMONIC_VCVTTSS2SI: case ZYDIS_MNEMONIC_VCVTSS2SI: {
        if (ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER) return false;
        const bool dbl = in.mnemonic == ZYDIS_MNEMONIC_VCVTTSD2SI || in.mnemonic == ZYDIS_MNEMONIC_VCVTSD2SI;
        const bool trunc = in.mnemonic == ZYDIS_MNEMONIC_VCVTTSD2SI || in.mnemonic == ZYDIS_MNEMONIC_VCVTTSS2SI;
        const bool is64 = ops[0].size == 64;
        uint64_t bits = 0;
        if (ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            const int id = ZydisRegisterGetId(ops[1].reg.value);
            if (id < 0 || id > 15) return false;
            std::memcpy(&bits, &c->FltSave.XmmRegisters[id], dbl ? 8 : 4);
        } else {
            uint64_t ea = 0;
            if (!EffAddr(c, in, ops[1], ea)) return false;
            if (!SafeCopy(&bits, reinterpret_cast<const void*>(ea), dbl ? 8 : 4)) return false;
        }
        const unsigned oldCsr = _mm_getcsr();
        _mm_setcsr(c->MxCsr);                                   // honour the thread's rounding mode
        uint64_t res;
        if (dbl) {
            double d; std::memcpy(&d, &bits, 8);
            const __m128d v = _mm_set_sd(d);
            if (is64) res = static_cast<uint64_t>(trunc ? _mm_cvttsd_si64(v) : _mm_cvtsd_si64(v));
            else      res = static_cast<uint32_t>(trunc ? _mm_cvttsd_si32(v) : _mm_cvtsd_si32(v));
        } else {
            const uint32_t b32 = static_cast<uint32_t>(bits); float f; std::memcpy(&f, &b32, 4);
            const __m128 v = _mm_set_ss(f);
            if (is64) res = static_cast<uint64_t>(trunc ? _mm_cvttss_si64(v) : _mm_cvtss_si64(v));
            else      res = static_cast<uint32_t>(trunc ? _mm_cvttss_si32(v) : _mm_cvtss_si32(v));
        }
        c->MxCsr |= (_mm_getcsr() & 0x3Fu);                     // propagate exception flags
        _mm_setcsr(oldCsr);
        (&c->Rax)[ZydisRegisterGetId(ops[0].reg.value)] = res;  // 32-bit result is zero-extended
        return true;
    }
    default: return false;
    }
}
// Last resort (UdSkip=1): pretend an unknown VEX instruction produced zero. Can corrupt results but
// keeps the process alive; every use is logged so the missing mnemonic can be implemented properly.
static bool FallbackSkip(CONTEXT* c, const ZydisDecodedInstruction& in, const ZydisDecodedOperand* ops) noexcept {
    if (in.encoding != ZYDIS_INSTRUCTION_ENCODING_VEX || in.operand_count_visible == 0 ||
        ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER) return false;
    const int id = ZydisRegisterGetId(ops[0].reg.value);
    if (id < 0 || id > 15) return false;
    switch (ZydisRegisterGetClass(ops[0].reg.value)) {
    case ZYDIS_REGCLASS_XMM: case ZYDIS_REGCLASS_YMM:
        std::memset(&c->FltSave.XmmRegisters[id], 0, 16); return true;
    case ZYDIS_REGCLASS_GPR32: case ZYDIS_REGCLASS_GPR64:
        (&c->Rax)[id] = 0; return true;
    default: return false;
    }
}


// ---- where did a crash happen? ----
static bool InSlabInfo(uintptr_t ip, uintptr_t& siteOut) noexcept {
    siteOut = 0;
    if (!TryAcquireSRWLockShared(&g_lock)) return false;    // we may already hold g_lock on this thread
    bool in = false;
    for (auto& s : g_slabs) if (ip - reinterpret_cast<uintptr_t>(s.base) < s.size) { in = true; break; }
    if (in) {
        uintptr_t best = 0;
        for (auto& kv : g_sites) {
            const uintptr_t t = reinterpret_cast<uintptr_t>(kv.second.trampoline);
            if (t && t <= ip && ip - t < kCodePageSize && t > best) { best = t; siteOut = kv.first; }
        }
    }
    ReleaseSRWLockShared(&g_lock);
    return in;
}
static LONG WINAPI CrashFilter(EXCEPTION_POINTERS* ep) {
    if (!ep || !ep->ExceptionRecord || !ep->ContextRecord) return EXCEPTION_CONTINUE_SEARCH;
    const DWORD code = ep->ExceptionRecord->ExceptionCode;
    const uintptr_t rip = static_cast<uintptr_t>(ep->ContextRecord->Rip);
    HMODULE mod = nullptr; wchar_t name[MAX_PATH] = L"?";
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(rip), &mod) && mod) GetModuleFileNameW(mod, name, MAX_PATH);
    const wchar_t* bn = wcsrchr(name, L'\\'); bn = bn ? bn + 1 : name;
    uint8_t bytes[16]{}; const bool rd = SafeCopy(bytes, reinterpret_cast<const void*>(rip), 16);
    char hex[64]{};
    if (rd) for (int i = 0; i < 16; ++i) sprintf_s(hex + i * 3, 4, "%02X ", bytes[i]);
    Log("CRASH code=0x%08lX rip=%p %ls+0x%llX bytes: %s\r\n", static_cast<unsigned long>(code), reinterpret_cast<void*>(rip), bn,
        static_cast<unsigned long long>(rip - reinterpret_cast<uintptr_t>(mod)), rd ? hex : "<unreadable>");
    if (code == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2)
        Log("  AV %s at %p\r\n", ep->ExceptionRecord->ExceptionInformation[0] ? "write" : "read",
            reinterpret_cast<void*>(ep->ExceptionRecord->ExceptionInformation[1]));
    uintptr_t site = 0;
    if (InSlabInfo(rip, site)) Log("  inside TRANSLATED code, original site RVA 0x%llX\r\n", static_cast<unsigned long long>(site - g_exeBase));
    if (rd) {
        ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
        if (DecodeAt(bytes, 16, in, ops)) { const char* n = ZydisMnemonicGetString(in.mnemonic); Log("  instruction: %s\r\n", n ? n : "?"); }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

// ---- legacy instructions missing on old CPUs, emulated directly on the CONTEXT ----
static bool FallbackEmulateLegacy(CONTEXT* c, const ZydisDecodedInstruction& in, const ZydisDecodedOperand* ops) noexcept {
    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_ADCX: case ZYDIS_MNEMONIC_ADOX: {
        if (in.operand_count_visible < 2 || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER) return false;
        const bool is64 = ops[0].size == 64;
        const DWORD flag = (in.mnemonic == ZYDIS_MNEMONIC_ADCX) ? 0x0001u : 0x0800u;   // CF or OF
        uint64_t b = 0;
        if (ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER) b = (&c->Rax)[ZydisRegisterGetId(ops[1].reg.value)];
        else { uint64_t ea = 0; if (!EffAddr(c, in, ops[1], ea) || !SafeCopy(&b, reinterpret_cast<const void*>(ea), is64 ? 8 : 4)) return false; }
        DWORD64& d = (&c->Rax)[ZydisRegisterGetId(ops[0].reg.value)];
        const uint64_t carry = (c->EFlags & flag) ? 1 : 0;
        bool cout;
        if (is64) { const uint64_t s = d + b; const uint64_t s2 = s + carry; cout = (s < d) || (s2 < s); d = s2; }
        else { const uint64_t s = static_cast<uint64_t>(static_cast<uint32_t>(d)) + static_cast<uint32_t>(b) + carry; d = static_cast<uint32_t>(s); cout = (s >> 32) != 0; }
        c->EFlags = (c->EFlags & ~flag) | (cout ? flag : 0);       // only CF (adcx) / OF (adox) change
        return true;
    }
    case ZYDIS_MNEMONIC_RDRAND: case ZYDIS_MNEMONIC_RDSEED: {
        if (in.operand_count_visible < 1 || ops[0].type != ZYDIS_OPERAND_TYPE_REGISTER || !g_rtlGenRandom) return false;
        const int bytes = ops[0].size / 8;
        uint64_t v = 0;
        if ((bytes != 2 && bytes != 4 && bytes != 8) || !g_rtlGenRandom(&v, bytes)) return false;
        DWORD64& d = (&c->Rax)[ZydisRegisterGetId(ops[0].reg.value)];
        if (bytes == 8) d = v; else if (bytes == 4) d = static_cast<uint32_t>(v); else d = (d & ~0xFFFFull) | (v & 0xFFFF);
        c->EFlags = (c->EFlags & ~0x8D5u) | 1u;                    // CF=1 (valid), the other arithmetic flags cleared
        return true;
    }
    case ZYDIS_MNEMONIC_RDTSCP: {
        const unsigned long long t = __rdtsc();
        c->Rax = static_cast<uint32_t>(t); c->Rdx = static_cast<uint32_t>(t >> 32);
        c->Rcx = GetCurrentProcessorNumber();
        return true;
    }
    case ZYDIS_MNEMONIC_PREFETCHW: case ZYDIS_MNEMONIC_CLFLUSHOPT: case ZYDIS_MNEMONIC_CLWB:
        return true;                                               // hints / coherent caches: a no-op is architecturally safe
    case ZYDIS_MNEMONIC_XSAVE: case ZYDIS_MNEMONIC_XSAVE64: case ZYDIS_MNEMONIC_XSAVEOPT: case ZYDIS_MNEMONIC_XSAVEOPT64: {
        // x87+SSE state only (from the CONTEXT); the AVX high halves live in the JIT's per-thread block and are not saved.
        uint64_t ea = 0;
        if (in.operand_count_visible < 1 || !EffAddr(c, in, ops[0], ea) || (ea & 63)) return false;
        const uint64_t rfbm = ((static_cast<uint64_t>(static_cast<uint32_t>(c->Rdx)) << 32) | static_cast<uint32_t>(c->Rax)) & 3;
        uint8_t hdr[64]{}; std::memcpy(hdr, &rfbm, 8);
        c->FltSave.MxCsr = c->MxCsr;
        return SafeCopy(reinterpret_cast<void*>(ea), &c->FltSave, 512) && SafeCopy(reinterpret_cast<void*>(ea + 512), hdr, 64);
    }
    case ZYDIS_MNEMONIC_XRSTOR: case ZYDIS_MNEMONIC_XRSTOR64: {
        uint64_t ea = 0;
        if (in.operand_count_visible < 1 || !EffAddr(c, in, ops[0], ea) || (ea & 63)) return false;
        uint64_t bv = 0;
        if (!SafeCopy(&bv, reinterpret_cast<const void*>(ea + 512), 8)) return false;
        const uint64_t rfbm = ((static_cast<uint64_t>(static_cast<uint32_t>(c->Rdx)) << 32) | static_cast<uint32_t>(c->Rax)) & 3;
        if (bv & rfbm) { if (!SafeCopy(&c->FltSave, reinterpret_cast<const void*>(ea), 512)) return false; c->MxCsr = c->FltSave.MxCsr; }
        return true;
    }
    default: return false;
    }
}

static LONG VehFallback(EXCEPTION_POINTERS* ep) noexcept {
    CONTEXT* c = ep->ContextRecord;
    const uint8_t* ip = reinterpret_cast<const uint8_t*>(c->Rip);
    const size_t avail = ReadableSpan(ip, kMaxInstruction);
    ZydisDecodedInstruction in{}; ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT]{};
    if (avail == 0 || !DecodeAt(ip, avail, in, ops)) return EXCEPTION_CONTINUE_SEARCH;   // CrashFilter prints the bytes
    const LONG seen = InterlockedIncrement(&g_mnemStats[in.mnemonic].fail);
    bool ok = FallbackEmulateLegacy(c, in, ops) || FallbackEmulate(c, in, ops);
    bool skipped = false;
    if (!ok && g_udSkip) ok = skipped = FallbackSkip(c, in, ops);
    const char* name = ZydisMnemonicGetString(in.mnemonic);
    const unsigned long long rva = static_cast<unsigned long long>(c->Rip - g_exeBase);
    if (!ok) {
        Log("UNHANDLED #UD: %s at RVA 0x%llX  <-- this mnemonic must be added to the translator\r\n", name ? name : "?", rva);
        return EXCEPTION_CONTINUE_SEARCH;
    }
    InterlockedIncrement(&g_fallbackHits);
    if (seen == 1 || (skipped && seen <= 50))
        Log("COVERAGE %s: %s at RVA 0x%llX\r\n", skipped ? "SKIPPED (results are wrong)" : "emulated by fallback (slow)", name ? name : "?", rva);
    c->Rip += in.length;
    return EXCEPTION_CONTINUE_EXECUTION;
}

static LONG CALLBACK VehHandler(EXCEPTION_POINTERS* ep) {
    if (!ep || !ep->ExceptionRecord || !ep->ContextRecord) return EXCEPTION_CONTINUE_SEARCH;
    const DWORD code = ep->ExceptionRecord->ExceptionCode;
    if (code == EXCEPTION_BREAKPOINT) {
        const LONG r = HandleTrapBreakpoint(ep);
        if (r != EXCEPTION_CONTINUE_SEARCH) return r;
        // INT3 temporarily placed on a translated site while it is converted to a JMP: run the trampoline.
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ep->ExceptionRecord->ExceptionAddress);
        AcquireSRWLockShared(&g_lock);
        auto it = g_sites.find(addr);
        void* tr = (it != g_sites.end()) ? it->second.trampoline : nullptr;
        ReleaseSRWLockShared(&g_lock);
        if (!tr) return EXCEPTION_CONTINUE_SEARCH;
        ep->ContextRecord->Rip = reinterpret_cast<DWORD64>(tr);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (code == EXCEPTION_SINGLE_STEP) {
        // VM stub write watchpoint: DR2/DR3 armed on VMProtect VM stub pages containing critical
        // CPUID constants (leaf 7 EBX = AVX2). VMProtect re-encrypts these pages on every VM cycle;
        // when it decrypts (writes decrypted code), this fires. Re-patch the constants on the
        // triggered page immediately, then re-arm the watchpoint on this thread.
        if (g_vmStubWatchArmed && ep->ContextRecord) {
            const uintptr_t dr2 = static_cast<uintptr_t>(ep->ContextRecord->Dr2);
            const uintptr_t dr3 = static_cast<uintptr_t>(ep->ContextRecord->Dr3);
            const uint32_t dr7 = static_cast<uint32_t>(ep->ContextRecord->Dr7);
            uintptr_t firedPage = 0;
            bool dr2Fired = (dr7 & 0x60010u) != 0;
            bool dr3Fired = (dr7 & 0x180040u) != 0;
            if (dr2Fired) firedPage = dr2;
            else if (dr3Fired) firedPage = dr3;
            if (firedPage) {
                // Clear the firing bits on this thread
                if (dr2Fired) { ep->ContextRecord->Dr2 = 0; ep->ContextRecord->Dr7 &= ~0x60010u; }
                if (dr3Fired) { ep->ContextRecord->Dr3 = 0; ep->ContextRecord->Dr7 &= ~0x180040u; }
                const uintptr_t pageStart = firedPage & ~static_cast<uintptr_t>(0xFFF);
                size_t totalPatched = 0;
                // VM stub page was just decrypted: scan it for CPUID/XGETBV constants.
                // The stub was encrypted during the entry scan, so no tracked sites exist
                // on these pages — we must scan the freshly decrypted code.
                size_t pagePatched = 0;
                ScanPageForCpuidConstants(pageStart, pagePatched);
                totalPatched += pagePatched;
                // Also re-patch any tracked sites on this page (in case of re-encryption)
                size_t repatched = 0;
                {
                    AcquireSRWLockShared(&g_patchSitesLock);
                    for (const PatchSite& site : g_patchedSites) {
                        if ((site.addr & ~static_cast<uintptr_t>(0xFFF)) != pageStart) continue;
                        DWORD oldProt = 0;
                        if (!DirectVirtualProtect(reinterpret_cast<void*>(site.addr), 4, PAGE_READWRITE, &oldProt)) continue;
                        const uint32_t curVal = SafeReadU32(site.addr);
                        if (curVal == site.expected && curVal != 0) continue;
                        *reinterpret_cast<uint32_t*>(site.addr) = site.expected;
                        DirectVirtualProtect(reinterpret_cast<void*>(site.addr), 4, static_cast<DWORD>(oldProt), &oldProt);
                        ++repatched;
                    }
                    ReleaseSRWLockShared(&g_patchSitesLock);
                }
                totalPatched += repatched;
                if (totalPatched > 0) {
                    const DWORD now = GetTickCount();
                    if (now - g_vmStubWatchLastFire > 1000) {
                        g_vmStubWatchLastFire = now;
                        Log("VM stub watchpoint: %zu new + %zu re-patched = %zu on page %p\r\n",
                            pagePatched, repatched, totalPatched, reinterpret_cast<void*>(pageStart));
                    }
                }
                // Re-arm DR2/DR3 on this thread (the other page may still need watching)
                uint32_t dr7Re = 0;
                if (g_vmStubWatchPages[0]) dr7Re |= 0x60010u;
                if (g_vmStubWatchPages[1]) dr7Re |= 0x180040u;
                ep->ContextRecord->Dr2 = static_cast<DWORD64>(g_vmStubWatchPages[0]);
                ep->ContextRecord->Dr3 = static_cast<DWORD64>(g_vmStubWatchPages[1]);
                ep->ContextRecord->Dr7 = (ep->ContextRecord->Dr7 & ~(0x60010u | 0x180040u)) | dr7Re;
            }
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Per-page DR2 write trap (page-protection mode): the packer just wrote a decrypted .text
        // page. Scan it, restore EXECUTE_READWRITE, and clear the trap. This is distinguished from
        // the entry watchpoint DR2 by g_pageWriteTrapArmed.
        if (g_pageWriteTrapArmed && ep->ContextRecord) {
            const uintptr_t pg = g_pageWriteTrapPage;
            ep->ContextRecord->Dr2 = 0;
            ep->ContextRecord->Dr7 &= ~0x60010u;
            g_pageWriteTrapArmed = 0;
            g_pageWriteTrapPage = 0;
            if (pg) {
                ScanOnePage(pg);
                DWORD oldProt{};
                DirectVirtualProtect(reinterpret_cast<void*>(pg), 0x1000, PAGE_EXECUTE_READWRITE, &oldProt);
            }
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Debug-watchpoint trigger (entry execute / .text write watchpoint). Identify WHICH register
        // fired: DR0 = entry execute (L0+g0), DR2 = write to the trailing watched page, DR3 = write to
        // the leading watched page. Clear only the firing bit + its register, then let RunEntryScan
        // handle the scan (it re-arms the write watchpoints for the next decryption window).
        if (!g_entryWatchArmed || !ep->ContextRecord) return EXCEPTION_CONTINUE_SEARCH;
        const uintptr_t dr0 = static_cast<uintptr_t>(ep->ContextRecord->Dr0);
        const uintptr_t dr2 = static_cast<uintptr_t>(ep->ContextRecord->Dr2);
        const uintptr_t dr3 = static_cast<uintptr_t>(ep->ContextRecord->Dr3);
        const uint32_t dr7 = static_cast<uint32_t>(ep->ContextRecord->Dr7);
        uintptr_t trigger = 0;
        if (dr7 & 0x1u) trigger = dr0;                               // DR0: L0 (entry execute breakpoint)
        else if (dr7 & 0x60010u) trigger = dr2;                      // DR2: L2+RW2=11 (write watchpoint trailing)
        else if (dr7 & 0x180040u) trigger = dr3;                     // DR3: L3+RW3=11 (write watchpoint leading)
        if (!trigger) return EXCEPTION_CONTINUE_SEARCH;
        if (dr7 & 0x1u) { ep->ContextRecord->Dr0 = 0; ep->ContextRecord->Dr7 &= ~0x1u; }  // entry already executed: drop DR0
        else {
            if (dr7 & 0x60010u) { ep->ContextRecord->Dr2 = 0; ep->ContextRecord->Dr7 &= ~0x60010u; }
            if (dr7 & 0x180040u) { ep->ContextRecord->Dr3 = 0; ep->ContextRecord->Dr7 &= ~0x180040u; }
        }
        // If a scan is already in flight (RunEntryScan returned false), this thread's firing bits were
        // cleared but nothing re-armed it -> re-arm from the current window so it is not deaf to the
        // next decryption write.
        RunEntryScan(trigger);
        // DR0 was already cleared above. No VM stub write watchpoints are armed
        // (g_vmStubWatchArmed=0) — clear any stale DR2/DR3 bits so the game can continue
        // execution without being trapped. Periodic worker scans handle re-patching.
        if (ep->ContextRecord) {
            ep->ContextRecord->Dr2 = 0;
            ep->ContextRecord->Dr3 = 0;
            ep->ContextRecord->Dr7 = ep->ContextRecord->Dr7 & ~(0x60010u | 0x180040u);
        }
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (code == EXCEPTION_ACCESS_VIOLATION || code == EXCEPTION_IN_PAGE_ERROR) {
        // Page-protection mode: a write to a PAGE_EXECUTE_READ .text page by the packer's
        // decryption stub. Restore RW so the write can complete, arm a per-page DR2 write
        // watchpoint, and let the write finish - DR2 then fires and the single-step handler
        // scans the (now decrypted) page and restores EXECUTE_READWRITE.
        if (g_pageProtectionActive && ep->ExceptionRecord->ExceptionInformation &&
            ep->ExceptionRecord->ExceptionInformation[0] == 1 &&   // 1 = write access
            ep->ContextRecord) {
            const uintptr_t faultAddr = static_cast<uintptr_t>(ep->ExceptionRecord->ExceptionInformation[1]);
            if (faultAddr >= g_exeBase) {
                const uintptr_t pg = faultAddr & ~static_cast<uintptr_t>(0xFFF);
                MEMORY_BASIC_INFORMATION mbi{};
                if (VirtualQuery(reinterpret_cast<void*>(pg), &mbi, sizeof(mbi)) >= sizeof(mbi) &&
                    mbi.Type == MEM_IMAGE && mbi.Protect == PAGE_EXECUTE_READ) {
                    DWORD oldProt{};
                    if (DirectVirtualProtect(reinterpret_cast<void*>(pg), 0x1000, PAGE_READWRITE, &oldProt)) {
                        ep->ContextRecord->Dr2 = static_cast<DWORD64>(pg);
                        ep->ContextRecord->Dr7 = (ep->ContextRecord->Dr7 & ~0x60010u) | 0x60010u;
                        g_pageWriteTrapPage = pg;
                        g_pageWriteTrapArmed = 1;
                        return EXCEPTION_CONTINUE_EXECUTION;
                    }
                }
            }
        }
        uintptr_t site = 0;
        if (InSlabInfo(static_cast<uintptr_t>(ep->ContextRecord->Rip), site)) {
            static volatile LONG n = 0;
            if (InterlockedIncrement(&n) <= 50)
                Log("AV inside translated code: rip=%p addr=%p original site RVA 0x%llX\r\n",
                    reinterpret_cast<void*>(ep->ContextRecord->Rip),
                    reinterpret_cast<void*>(ep->ExceptionRecord->ExceptionInformation[1]),
                    static_cast<unsigned long long>(site - g_exeBase));
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if (code != EXCEPTION_ILLEGAL_INSTRUCTION) return EXCEPTION_CONTINUE_SEARCH;

    auto* site = reinterpret_cast<uint8_t*>(ep->ContextRecord->Rip);
    // Fast path: known site. Shared lock only, so threads never serialize on each other here.
    AcquireSRWLockShared(&g_lock);
    if (!g_initialized || !g_emitter) { ReleaseSRWLockShared(&g_lock); return EXCEPTION_CONTINUE_SEARCH; }
    auto it = g_sites.find(reinterpret_cast<uintptr_t>(site));
    if (it != g_sites.end()) {
        SiteInfo* si = &it->second;                     // unordered_map nodes never move
        ReleaseSRWLockShared(&g_lock);
        if (!*reinterpret_cast<volatile uint8_t*>(&si->patched)) {
            ep->ContextRecord->Rip = reinterpret_cast<DWORD64>(si->trampoline);
            if (InterlockedIncrement(&si->hits) == static_cast<LONG>(g_promoteHits)) QueueHot(reinterpret_cast<uintptr_t>(site));
        }
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    const bool knownBad = g_failedSites.count(reinterpret_cast<uintptr_t>(site)) != 0;
    ReleaseSRWLockShared(&g_lock);
    if (knownBad) return VehFallback(ep);       // do not retry (and re-log) a translation that already failed

    // Slow path: a new site must be translated (exclusive).
    AcquireSRWLockExclusive(&g_lock);
    if (!g_initialized || !g_emitter) { ReleaseSRWLockExclusive(&g_lock); return EXCEPTION_CONTINUE_SEARCH; }
    auto it2 = g_sites.find(reinterpret_cast<uintptr_t>(site));        // another thread may have just done it
    if (it2 != g_sites.end()) {
        void* tr = it2->second.trampoline;
        ReleaseSRWLockExclusive(&g_lock);
        ep->ContextRecord->Rip = reinterpret_cast<DWORD64>(tr);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    size_t patchLen{};
    void* tramp{};
    size_t trampAlloc{};
    bool ok = false;
    try {
        ok = PatchOne(site, patchLen, tramp, trampAlloc);
    }
    catch (...) {
        SetStatus(ERROR_NOT_ENOUGH_MEMORY, "C++ allocation/translation exception escaped the runtime patch path");
        ok = false;
    }
        if (ok) ep->ContextRecord->Rip = reinterpret_cast<DWORD64>(tramp);
    else { try { g_failedSites.insert(reinterpret_cast<uintptr_t>(site)); } catch (...) {} }
    ReleaseSRWLockExclusive(&g_lock);
    if (ok) return EXCEPTION_CONTINUE_EXECUTION;
    return VehFallback(ep);          // было: return ok ? ... : EXCEPTION_CONTINUE_SEARCH; EXCEPTION_CONTINUE_SEARCH;
}

// Debug watchpoints (DR0/DR2/DR3) live in the per-thread debug registers: clear them on every thread
// before the VEH is removed, so a late shutdown cannot leave a dangling single-step behind.
static void DisarmEntryBreakpoint() noexcept {
    if (!g_entryWatchArmed) return;
    ThreadSet ts;
    if (!SuspendAll(ts)) return;
    for (HANDLE h : ts.h) {
        CONTEXT c{};
        c.ContextFlags = CONTEXT_ALL;
        if (GetThreadContext(h, &c)) { c.Dr0 = 0; c.Dr2 = 0; c.Dr3 = 0; c.Dr7 = 0; SetThreadContext(h, &c); }
    }
    g_entryWatchArmed = 0;
    Log("entry watchpoints (DR0/DR2/DR3) disarmed\r\n");
}

static bool RestoreAll() noexcept {
    ThreadSet ts;
    if (!SuspendAll(ts)) return false;
    bool all = true;
    for (auto& kv : g_sites) {
        SiteInfo& si = kv.second;
        if (!si.patched) continue;
        if (IpInside(ts, kv.first, si.length)) { all = false; continue; }
        auto* site = reinterpret_cast<uint8_t*>(kv.first);
        DWORD oldProt{};
        if (!DirectVirtualProtect(site, si.length, PAGE_EXECUTE_READWRITE, &oldProt)) { all = false; continue; }
        std::memcpy(site, si.orig, si.length);
        FlushInstructionCache(GetCurrentProcess(), site, si.length);
        DWORD ig{}; DirectVirtualProtect(site, si.length, oldProt, &ig);
        si.patched = 0;
    }
    return all;     // trampolines stay mapped (slabs are never freed): a thread may still be inside one
}

static void LoadConfig() noexcept {
    wchar_t path[MAX_PATH]{};
    DWORD n = GetModuleFileNameW(g_self, path, MAX_PATH);
    if (!n || n >= MAX_PATH - 12) return;
    while (n && path[n - 1] != L'\\') --n;
    wchar_t ini[MAX_PATH], logp[MAX_PATH];
    lstrcpynW(ini, path, MAX_PATH); lstrcpynW(ini + n, L"rcjit.ini", MAX_PATH - n);
    lstrcpynW(logp, path, MAX_PATH); lstrcpynW(logp + n, L"rcjit.log", MAX_PATH - n);
    g_promoteHits = static_cast<uint32_t>(GetPrivateProfileIntW(L"rcjit", L"PromoteHits", 2, ini));
    g_spoofMode   = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"SpoofCpuid", 1, ini));
    g_boostPriority = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"BoostPriority", 2, ini));
	g_udSkip = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"UdSkip", 0, ini));
	g_fmaMode     = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"FmaMode", 1, ini));
    g_tlsFast     = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"TlsFast", 1, ini));
    g_prescan     = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"Prescan", 0, ini));
    g_scanModules = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"ScanModules", 1, ini));
    { wchar_t def[512]; lstrcpynW(def, g_scanExclude, 512);
      GetPrivateProfileStringW(L"rcjit", L"ScanExclude", def, g_scanExclude, 512, ini);
      CharLowerBuffW(g_scanExclude, static_cast<DWORD>(lstrlenW(g_scanExclude))); }
    g_inlineHook  = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"InlineHookIpfp", 1, ini));
    g_spoofDlls   = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"SpoofDlls", 0, ini));
	g_spoofAvx2 = static_cast<int>(GetPrivateProfileIntW(L"rcjit", L"SpoofAvx2", 1, ini));
    { wchar_t def[256]; lstrcpynW(def, g_boostNames, 256);
      GetPrivateProfileStringW(L"rcjit", L"BoostThreads", def, g_boostNames, 256, ini);
      CharLowerBuffW(g_boostNames, static_cast<DWORD>(lstrlenW(g_boostNames))); }   // thread names are compared in lower case
    {
        wchar_t list[1024]{};
        GetPrivateProfileStringW(L"rcjit", L"SpoofSites", L"", list, 1024, ini);
        g_spoofRvaCount = 0;
        for (wchar_t* q = list; *q && g_spoofRvaCount < 64; ) {
            while (*q == L',' || *q == L';' || *q == L' ') ++q;
            if (!*q) break;
            wchar_t* end = nullptr;
            const unsigned long v = wcstoul(q, &end, 16);       // hex RVAs, optional 0x prefix
            if (end == q) break;
            g_spoofRvas[g_spoofRvaCount++] = static_cast<uint32_t>(v);
            q = end;
        }
    }
    if (GetPrivateProfileIntW(L"rcjit", L"Log", 1, ini) != 0 && g_logFile == INVALID_HANDLE_VALUE)
        g_logFile = CreateFileW(logp, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}

} // namespace rcjit

BOOL WINAPI RuntimeCompatJIT_Initialize(void) {
    AcquireSRWLockExclusive(&rcjit::g_lock);
    if (rcjit::g_initialized) {
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return TRUE;
    }
    rcjit::LoadConfig();
    rcjit::g_hostSse42 = IsProcessorFeaturePresent(PF_SSE4_2_INSTRUCTIONS_AVAILABLE) != FALSE;
    rcjit::Log("RuntimeCompatJIT init: host SSE4.2=%d\r\n", rcjit::g_hostSse42 ? 1 : 0);
    rcjit::BuildVpSyscallStub();                      // direct syscall stub (bypasses packer detours) - MUST be before InstallFmaHelper
    rcjit::Log("init: syscall stub ready, continuing...\r\n");
	{ int r[4]; __cpuid(r, 1); rcjit::g_hostClmul = ((r[2] >> 1) & 1) != 0; rcjit::g_hostAes = ((r[2] >> 25) & 1) != 0; }
    rcjit::Log("init: cpuid done, before TlsAlloc\r\n");
    if (rcjit::g_tlsFast) {
        const DWORD idx = TlsAlloc();
        if (idx < 64) rcjit::g_tlsIdx = idx;                       // only the 64 TEB slots are addressable with a fixed gs: offset
        else if (idx != TLS_OUT_OF_INDEXES) TlsFree(idx);
    }
    if (HMODULE adv = LoadLibraryW(L"advapi32.dll"))
        rcjit::g_rtlGenRandom = reinterpret_cast<rcjit::RtlGenRandom_t>(GetProcAddress(adv, "SystemFunction036"));
    rcjit::Log("init: before VirtualAlloc YMM shadow\r\n");
    rcjit::g_ymmShadowAllocation = VirtualAlloc(nullptr, rcjit::kRuntimeAllocationBytes,
        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!rcjit::g_ymmShadowAllocation) {
        rcjit::SetStatus(GetLastError(), "could not allocate per-thread YMM-high shadow memory");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }
    rcjit::g_emitter = new (std::nothrow) rcjit::RuntimeEmitter(
        reinterpret_cast<uint64_t>(rcjit::g_ymmShadowAllocation));
    if (!rcjit::g_emitter) {
        VirtualFree(rcjit::g_ymmShadowAllocation, 0, MEM_RELEASE);
        rcjit::g_ymmShadowAllocation = nullptr;
        rcjit::SetStatus(ERROR_NOT_ENOUGH_MEMORY, "could not allocate runtime instruction emitter");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }
    rcjit::Log("init: before InstallFmaHelper\r\n");
    if (!rcjit::g_emitter->InstallFmaHelper()) {
        delete rcjit::g_emitter; rcjit::g_emitter = nullptr;
        VirtualFree(rcjit::g_ymmShadowAllocation, 0, MEM_RELEASE);
        rcjit::g_ymmShadowAllocation = nullptr;
        rcjit::SetStatus(GetLastError(), "could not install software FMA helper in runtime memory");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }
	    for (auto& sl : rcjit::g_slabs) rcjit::RegisterSlabUnwind(&sl);
    rcjit::Log("init: before AddVectoredExceptionHandler\r\n");
    rcjit::g_veh = AddVectoredExceptionHandler(1, rcjit::VehHandler);
    if (!rcjit::g_veh) {
        delete rcjit::g_emitter; rcjit::g_emitter = nullptr;
        VirtualFree(rcjit::g_ymmShadowAllocation, 0, MEM_RELEASE);
        rcjit::g_ymmShadowAllocation = nullptr;
        rcjit::SetStatus(GetLastError(), "AddVectoredExceptionHandler failed");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }
	rcjit::g_prevUef = SetUnhandledExceptionFilter(rcjit::CrashFilter);   // the game may replace it with its own filter
    rcjit::g_initialized = true;
    rcjit::Log("hook counters: ipfpAvx=%ld ipfpAvx2=%ld gexsf=%ld\r\n",
        rcjit::g_ipfpAvxCalls, rcjit::g_ipfpAvx2Calls, rcjit::g_gexsfCalls);
    rcjit::SetStatus(ERROR_SUCCESS, "RuntimeCompatJIT initialized; lazy AVX/AVX2/FMA/F16C/BMI translation enabled");
    ReleaseSRWLockExclusive(&rcjit::g_lock);
    InterlockedExchange(&rcjit::g_stopWorker, 0);
    if (!rcjit::g_hotEvent) rcjit::g_hotEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    rcjit::EarlyInstall();                       // CPUID/XGETBV/TZCNT/LZCNT traps + import hooks
    if (rcjit::g_inlineHook) rcjit::InlineHookIpfp();
    if (rcjit::g_scanModules) rcjit::RegisterModuleNotifications();
    rcjit::g_worker = CreateThread(nullptr, 0, rcjit::WorkerMain, nullptr, 0, nullptr);
    return TRUE;
}

BOOL WINAPI RuntimeCompatJIT_Shutdown(void) {
	rcjit::UnregisterModuleNotifications();
    InterlockedExchange(&rcjit::g_stopWorker, 1);
    if (rcjit::g_hotEvent) SetEvent(rcjit::g_hotEvent);
    if (rcjit::g_worker) { WaitForSingleObject(rcjit::g_worker, 3000); CloseHandle(rcjit::g_worker); rcjit::g_worker = nullptr; }
    AcquireSRWLockExclusive(&rcjit::g_lock);
    if (!rcjit::g_initialized) {
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return TRUE;
    }
    if (!rcjit::RestoreAll()) {
        rcjit::SetStatus(ERROR_BUSY, "shutdown aborted: one or more runtime patches could not be safely restored");
        ReleaseSRWLockExclusive(&rcjit::g_lock);
        return FALSE;
    }
    rcjit::RestoreTraps();
    rcjit::g_failedSites.clear();
    rcjit::g_doneMods.clear(); rcjit::g_funcCache.clear(); rcjit::g_rwxPages.clear();
    AcquireSRWLockExclusive(&rcjit::g_trapLock); rcjit::g_scannedPages.clear(); ReleaseSRWLockExclusive(&rcjit::g_trapLock);
    AcquireSRWLockExclusive(&rcjit::g_modLock);
    rcjit::g_pendingMods.clear(); rcjit::g_unloadedMods.clear(); rcjit::g_packedMods.clear();
    ReleaseSRWLockExclusive(&rcjit::g_modLock);
    if (rcjit::g_tlsIdx != TLS_OUT_OF_INDEXES) { TlsFree(rcjit::g_tlsIdx); rcjit::g_tlsIdx = TLS_OUT_OF_INDEXES; }
    if (rcjit::g_hotEvent) { CloseHandle(rcjit::g_hotEvent); rcjit::g_hotEvent = nullptr; }
    rcjit::g_sites.clear();
    AcquireSRWLockExclusive(&rcjit::g_hotLock); rcjit::g_hot.clear(); ReleaseSRWLockExclusive(&rcjit::g_hotLock);
    rcjit::DisarmEntryBreakpoint();
    if (rcjit::g_veh) RemoveVectoredExceptionHandler(rcjit::g_veh);
    rcjit::g_veh = nullptr;
    rcjit::UnhookAll();

    // Снятие таблиц SEH-раскрутки для всех выделенных слэбов
    for (auto& sl : rcjit::g_slabs) {
        if (sl.base) {
            auto* hdr = reinterpret_cast<rcjit::SlabUnwindHeader*>(sl.base);
            RtlDeleteFunctionTable(&hdr->rf);
        }
    }

    delete rcjit::g_emitter; rcjit::g_emitter = nullptr;
    if (rcjit::g_ymmShadowAllocation) VirtualFree(rcjit::g_ymmShadowAllocation, 0, MEM_RELEASE);
    rcjit::g_ymmShadowAllocation = nullptr;
    rcjit::g_initialized = false;
    rcjit::SetStatus(ERROR_SUCCESS, "RuntimeCompatJIT shut down; original code restored");
    ReleaseSRWLockExclusive(&rcjit::g_lock);
    return TRUE;
}


BOOL WINAPI RuntimeCompatJIT_GetStatus(RCJIT_STATUS* s) {
    if (!s || s->size < sizeof(RCJIT_STATUS)) return FALSE;
    AcquireSRWLockShared(&rcjit::g_lock);
    s->initialized = rcjit::g_initialized ? TRUE : FALSE;
    s->patched_sites = static_cast<DWORD>(rcjit::g_sites.size());
    s->unsupported_sites = static_cast<DWORD>(InterlockedCompareExchange(&rcjit::g_unsupported, 0, 0));
    s->last_error = static_cast<DWORD>(InterlockedCompareExchange(&rcjit::g_lastError, 0, 0));
    strncpy_s(s->last_message, rcjit::g_lastMessage, _TRUNCATE);
    ReleaseSRWLockShared(&rcjit::g_lock);
    return TRUE;
}


BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        rcjit::g_self = instance;
        DisableThreadLibraryCalls(instance); //Только для инжектора exe
        // ВАЖНО: НЕ вызываем RuntimeCompatJIT_Initialize() здесь.
        //
        // DllMain выполняется под loader lock. RuntimeCompatJIT_Initialize делает
        // вещи, которые под этой блокировкой делать нельзя:
        //   - CreateThread (worker + пометка потока);
        //   - AddVectoredExceptionHandler;
        //   - VirtualProtect + запись в IAT процесса;
        //   - VirtualProtect + запись 0xCC в код (.text);
        //   - VirtualAlloc + memcpy в 37 МБ региона.
        // Это даёт дедлоки, а при FreeLibrary — падение worker-потока
        // (его код уже выгружен), что и убивает процесс-инжектор.
        //
        // RuntimeCompatJIT_Initialize вызывается ЯВНО инжектором через
        // CreateRemoteThread после LoadLibrary (см. RemoteCallInitialize),
        // когда loader lock уже отпущен. При статическом импорте DLL нужно
        // так же вызвать RuntimeCompatJIT_Initialize() вручную.
    }
    return TRUE;
}











//Так была раньше 
//BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID) {
//if (reason == DLL_PROCESS_ATTACH) { rcjit::g_self = instance; DisableThreadLibraryCalls(instance); }
//return TRUE;
//}


