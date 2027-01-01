CXX      ?= g++
ARCH     ?= native
EXE      ?= dokkaebi
HL       ?= 512
KB       ?= 1
NET      ?= nets/default.nnue
CXXFLAGS := -std=c++20 -O3 -march=$(ARCH) -flto -DNDEBUG -DHL_SIZE=$(HL) -DKING_BUCKETS=$(KB) -Wall -Wextra -DNET_FILE='"$(NET)"'
LDFLAGS  := -pthread
SRC      := $(wildcard src/*.cpp)

ifeq ($(OS),Windows_NT)
LDFLAGS += -static
# MinGW does not keep the stack 32-byte aligned (GCC bug 54412)
CXXFLAGS += -Wa,-muse-unaligned-vector-move
endif

$(EXE): $(SRC) $(wildcard src/*.h) $(NET)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC) $(LDFLAGS)

trainer: tools/trainer.cpp src/arch.h src/datagen.h src/types.h
	$(CXX) -std=c++20 -O3 -march=$(ARCH) -ffast-math -DHL_SIZE=$(HL) -DKING_BUCKETS=$(KB) -Wall -Wextra -o $@ tools/trainer.cpp -pthread

test: $(EXE)
	./$(EXE) test

clean:
	rm -f $(EXE) trainer
.PHONY: test clean
