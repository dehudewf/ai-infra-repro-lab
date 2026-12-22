cmake_minimum_required(VERSION 3.16)
project(ascendc_softplus_runner LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

option(ASCENDC_RUNNER_BUILD "Enable linking against Huawei CANN AclNN libraries" OFF)
add_executable(aclnn_runner op_runner/aclnn_runner.cpp)

if(ASCENDC_RUNNER_BUILD)
    target_compile_definitions(aclnn_runner PRIVATE ASCENDC_RUNNER_BUILD)
    # Set $ASCEND_HOME_PATH (e.g. /usr/local/Ascend/ascend-toolkit/latest) on Atlas 200I DK A2.
    target_include_directories(aclnn_runner PRIVATE "$ENV{ASCEND_HOME_PATH}/include")
    target_link_directories(aclnn_runner PRIVATE "$ENV{ASCEND_HOME_PATH}/lib64")
    target_link_libraries(aclnn_runner PRIVATE ascendcl nnopbase cust_opapi)
endif()
