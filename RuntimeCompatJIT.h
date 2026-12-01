#pragma once
#include <Windows.h>

#ifdef RUNTIMECOMPATJIT_EXPORTS
#  define RCJIT_API extern "C" __declspec(dllexport)
#else
#  define RCJIT_API extern "C" __declspec(dllimport)
#endif


struct RCJIT_STATUS {
    DWORD size;
    BOOL initialized;
    DWORD patched_sites;
    DWORD unsupported_sites;
    DWORD last_error;
    char last_message[256];
};

// Call after LoadLibrary, from a normal application thread (never from DllMain).
RCJIT_API BOOL WINAPI RuntimeCompatJIT_Initialize(void);

// Restores patched bytes and removes the VEH. Fails safely if a patch cannot be restored.
RCJIT_API BOOL WINAPI RuntimeCompatJIT_Shutdown(void);

RCJIT_API BOOL WINAPI RuntimeCompatJIT_GetStatus(RCJIT_STATUS* status);
