cmake_minimum_required(VERSION 3.20)

project(RuntimeCompatJIT LANGUAGES C CXX RC)

# ============================================================
# Опции
# ============================================================
# Если git не установлен (или нет интернета), положите зависимости сами:
#   <RCJIT_DEPS_DIR>/asmjit   - исходники AsmJit (коммит 1da9e4d)
#   <RCJIT_DEPS_DIR>/zydis    - исходники Zydis v4.1.1,
#                               а в zydis/dependencies/zycore - Zycore v1.5.0
# и запустите:  cmake -B build -A x64 -DRCJIT_DEPS_DIR=E:/deps
set(RCJIT_DEPS_DIR "" CACHE PATH "Папка с готовыми исходниками asmjit/ и zydis/ (без git)")

# Версии зависимостей (проверены с этим кодом)
set(RCJIT_ASMJIT_TAG "1da9e4d"  CACHE STRING "Коммит AsmJit (нужен API camelCase, src/asmjit/)")
set(RCJIT_ZYDIS_TAG  "v4.1.1"   CACHE STRING "Тег Zydis (нужна ветка 4.x, не master!)")

# 1 = version.dll запускает JIT прямо из DllMain (раньше всех, нет гонки с ранним AVX-кодом игры)
# 0 = запуск из отдельного потока (безопаснее для loader lock, но возможна гонка при старте)
option(RCJIT_INIT_IN_DLLMAIN "Инициализировать JIT из DllMain прокси version.dll" ON)

# ============================================================
# Компилятор
# ============================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Статический рантайм MSVC (/MT, /MTd) - DLL не требует vcruntime у игры
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# ВАЖНО: DLL не должна сама использовать AVX/AVX2/FMA/BMI - на x64 MSVC по
# умолчанию генерирует SSE2, поэтому флаг /arch НЕ задаём (/arch:SSE2 на x64
# не существует и даёт предупреждение D9002).
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)

if(MSVC)
    # Только для C/C++ (не для rc.exe!)
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/MP> $<$<COMPILE_LANGUAGE:C,CXX>:/fp:precise>
                        $<$<COMPILE_LANGUAGE:C,CXX>:/GL-> $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    # version.rc сохранён в UTF-8 (русские комментарии)
    set(CMAKE_RC_FLAGS "${CMAKE_RC_FLAGS} /c65001")
endif()

# ============================================================
# Зависимости
# ============================================================
include(FetchContent)

set(FETCHCONTENT_UPDATES_DISCONNECTED ON)

if(RCJIT_DEPS_DIR)
    # Режим без git: берём локальные исходники
    if(NOT EXISTS "${RCJIT_DEPS_DIR}/asmjit/src/asmjit/asmjit.h")
        message(FATAL_ERROR "Нет ${RCJIT_DEPS_DIR}/asmjit/src/asmjit/asmjit.h (нужен AsmJit коммит ${RCJIT_ASMJIT_TAG})")
    endif()
    if(NOT EXISTS "${RCJIT_DEPS_DIR}/zydis/include/Zydis/Zydis.h")
        message(FATAL_ERROR "Нет ${RCJIT_DEPS_DIR}/zydis/include/Zydis/Zydis.h (нужен Zydis ${RCJIT_ZYDIS_TAG})")
    endif()
    if(NOT EXISTS "${RCJIT_DEPS_DIR}/zydis/dependencies/zycore/include/Zycore/Defines.h")
        message(FATAL_ERROR "Нет ${RCJIT_DEPS_DIR}/zydis/dependencies/zycore - положите туда Zycore v1.5.0 (zycore-c)")
    endif()
    set(FETCHCONTENT_FULLY_DISCONNECTED ON)
    set(FETCHCONTENT_SOURCE_DIR_ASMJIT "${RCJIT_DEPS_DIR}/asmjit")
    set(FETCHCONTENT_SOURCE_DIR_ZYDIS  "${RCJIT_DEPS_DIR}/zydis")
else()
    find_package(Git QUIET)
    if(NOT GIT_FOUND)
        message(FATAL_ERROR
            "Не найден git, а он нужен, чтобы скачать AsmJit и Zydis.\n"
            "  1) Установите Git for Windows (https://git-scm.com/download/win), "
            "перезапустите терминал и удалите папку build; ИЛИ\n"
            "  2) Скачайте исходники вручную и укажите -DRCJIT_DEPS_DIR=<папка> "
            "(см. комментарий в начале CMakeLists.txt).")
    endif()
    set(FETCHCONTENT_FULLY_DISCONNECTED OFF)
endif()

# --- AsmJit ---------------------------------------------------
set(ASMJIT_STATIC ON  CACHE BOOL "" FORCE)
set(ASMJIT_TEST   OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    asmjit
    GIT_REPOSITORY https://github.com/asmjit/asmjit.git
    GIT_TAG        ${RCJIT_ASMJIT_TAG}
    GIT_SHALLOW    FALSE
)

# --- Zydis (Zycore подтягивается как подмодуль Zydis) ---------
set(ZYDIS_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_TOOLS      OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_TESTS      OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_DOXYGEN    OFF CACHE BOOL "" FORCE)
set(ZYDIS_FEATURE_ENCODER  OFF CACHE BOOL "" FORCE)   # нужен только декодер
set(ZYCORE_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    zydis
    GIT_REPOSITORY https://github.com/zyantific/zydis.git
    GIT_TAG        ${RCJIT_ZYDIS_TAG}
    GIT_SHALLOW    FALSE
    GIT_SUBMODULES_RECURSE TRUE
)

FetchContent_MakeAvailable(asmjit zydis)

if(NOT EXISTS "${asmjit_SOURCE_DIR}/src/asmjit/asmjit.h")
    message(FATAL_ERROR
        "AsmJit: нет ${asmjit_SOURCE_DIR}/src/asmjit/asmjit.h - неверная версия AsmJit "
        "(нужен коммит ${RCJIT_ASMJIT_TAG}).")
endif()
if(NOT EXISTS "${zydis_SOURCE_DIR}/dependencies/zycore/include/Zycore/Defines.h")
    message(FATAL_ERROR
        "Zydis: не загрузился подмодуль Zycore (${zydis_SOURCE_DIR}/dependencies/zycore).")
endif()

message(STATUS "AsmJit: ${asmjit_SOURCE_DIR}")
message(STATUS "Zydis : ${zydis_SOURCE_DIR}")

# ============================================================
# RuntimeCompatJIT.dll
# ============================================================
add_library(RuntimeCompatJIT SHARED
    RuntimeCompatJIT.cpp
    RuntimeCompatJIT.h
    version.rc
)

target_link_libraries(RuntimeCompatJIT PRIVATE
    asmjit::asmjit
    Zydis
)

target_include_directories(RuntimeCompatJIT PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${asmjit_SOURCE_DIR}/src"
    "${zydis_SOURCE_DIR}/include"
    "${zydis_SOURCE_DIR}/dependencies/zycore/include"
)

# NOMINMAX, WIN32_LEAN_AND_MEAN и RUNTIMECOMPATJIT_EXPORTS уже определены
# в первых строках RuntimeCompatJIT.cpp - здесь их не дублируем (warning C4005).
target_compile_definitions(RuntimeCompatJIT PRIVATE
    ASMJIT_STATIC
    ZYDIS_STATIC_BUILD
    ZYCORE_STATIC_BUILD
)

target_compile_options(RuntimeCompatJIT PRIVATE
    $<$<CONFIG:Release>:/O2>
    /EHsc
    /W3
)

target_link_libraries(RuntimeCompatJIT PRIVATE advapi32)

set_target_properties(RuntimeCompatJIT PROPERTIES
    PREFIX ""
    OUTPUT_NAME "RuntimeCompatJIT"
)

# ============================================================
# version.dll proxy
# ============================================================
add_library(version SHARED
    version_proxy.cpp
    version.def
)

target_compile_options(version PRIVATE
    $<$<CONFIG:Release>:/O2>
    /EHsc
    /W3
)

if(RCJIT_INIT_IN_DLLMAIN)
    target_compile_definitions(version PRIVATE RCJIT_INIT_IN_DLLMAIN=1)
else()
    target_compile_definitions(version PRIVATE RCJIT_INIT_IN_DLLMAIN=0)
endif()

set_target_properties(version PROPERTIES
    PREFIX ""
    OUTPUT_NAME "version"
)

# ============================================================
# Выходные папки (+ копия rcjit.ini, если лежит рядом)
# ============================================================
set_target_properties(RuntimeCompatJIT version PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/rcjit.ini")
    add_custom_command(TARGET RuntimeCompatJIT POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/rcjit.ini"
                "$<TARGET_FILE_DIR:RuntimeCompatJIT>/rcjit.ini")
endif()
