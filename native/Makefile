CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pthread
BUILD = ../build

all: $(BUILD)/raycast_cpu

$(BUILD)/raycast_cpu: src/raycast_cpu.cpp src/bvh.cpp src/*.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ src/raycast_cpu.cpp src/bvh.cpp

clean:
	rm -f $(BUILD)/raycast_cpu

.PHONY: all clean
