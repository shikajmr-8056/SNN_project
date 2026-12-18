cmake_minimum_required(VERSION 3.13)

set(PICO_BOARD pico2_w CACHE STRING "Target Raspberry Pi Pico 2 W (RP2350)")
set(PICO_PLATFORM rp2350-arm-s CACHE STRING "RP2350 ARM Cortex-M33")
set(AUDIO_SAMPLE_RATE "16000" CACHE STRING "Native 4-ch I2S capture sample rate (16000 or 32000 Hz)")

if(NOT DEFINED ENV{PICO_SDK_PATH})
    if(EXISTS "$ENV{USERPROFILE}/.pico-sdk/sdk/2.3.1")
        set(ENV{PICO_SDK_PATH} "$ENV{USERPROFILE}/.pico-sdk/sdk/2.3.1")
    endif()
endif()

include("$ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake")

project(snn_pico_i2s C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

pico_sdk_init()

add_executable(snn_pico_i2s
    src/main.c
)

pico_generate_pio_header(snn_pico_i2s ${CMAKE_CURRENT_LIST_DIR}/src/pio/i2s_4ch.pio)

target_include_directories(snn_pico_i2s PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/include
)

target_link_libraries(snn_pico_i2s PRIVATE
    pico_stdlib
    hardware_pio
    hardware_dma
    hardware_clocks
)

# USB CDC binary audio streaming only (disable UART stdio and newline mangling)
pico_enable_stdio_usb(snn_pico_i2s 1)
pico_enable_stdio_uart(snn_pico_i2s 0)
target_compile_definitions(snn_pico_i2s PRIVATE
    AUDIO_SAMPLE_RATE=${AUDIO_SAMPLE_RATE}u
    PICO_STDIO_USB_ENABLE_RESET_VIA_BAUD_RATE=1
    PICO_STDIO_USB_STDOUT_TIMEOUT_US=20000
    PICO_STDIO_USB_DEFAULT_CRLF=0
)

pico_add_extra_outputs(snn_pico_i2s)
