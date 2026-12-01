# fcc-mlpf Key4hep components: the [T] track finder as a Gaudi algorithm (README.md).
# Built against a Key4hep environment, which provides every dependency.
cmake_minimum_required(VERSION 3.23)
project(fccmlpf_k4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_FLAGS "-fPIC -Wall -Wextra -Wpedantic -Wshadow ${CMAKE_CXX_FLAGS}")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

find_package(Gaudi REQUIRED)
find_package(k4FWCore REQUIRED)
find_package(podio REQUIRED)
find_package(EDM4HEP REQUIRED)
find_package(onnxruntime 1.16.0 REQUIRED)

include(GNUInstallDirs)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

gaudi_add_module(FccMlpfTracking
  SOURCES components/TrackFormerTrackFinder.cpp
  LINK
  Gaudi::GaudiKernel
  k4FWCore::k4FWCore
  EDM4HEP::edm4hep
  onnxruntime::onnxruntime
)
