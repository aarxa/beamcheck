CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pthread
BUILD = ../build

all: $(BUILD)/raycast_cpu $(BUILD)/carve_cpu

$(BUILD)/raycast_cpu: src/raycast_cpu.cpp src/bvh.cpp src/*.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ src/raycast_cpu.cpp src/bvh.cpp

$(BUILD)/carve_cpu: src/carve_cpu.cpp src/bvh.cpp src/*.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ src/carve_cpu.cpp src/bvh.cpp

clean:
	rm -f $(BUILD)/raycast_cpu $(BUILD)/carve_cpu

.PHONY: all clean
