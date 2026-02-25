CXX ?= g++
CXXFLAGS ?= -std=c++17 -g
LDFLAGS ?= -static
RISCV_BIN ?= /opt/riscv/bin

SRC_O0 = main.cc
SRC_O3 = cpu_util.cc cpu_baseline.cc cpu_mapper.cc cli_util.cc
OBJ = $(SRC_O0:.cc=.o) $(SRC_O3:.cc=.o)
OBJ := $(OBJ:.cc=.o)
EXE = bench

# Optional cross compiler selection
ifeq ($(arch),arm)
	CXX := aarch64-none-linux-gnu-g++
else ifeq ($(arch),riscv)
	ifneq ($(wildcard $(RISCV_BIN)/riscv64-unknown-linux-gnu-g++),)
		CXX := $(RISCV_BIN)/riscv64-unknown-linux-gnu-g++
	else
		CXX := riscv64-unknown-linux-gnu-g++
	endif
endif

all: $(EXE)

$(EXE): $(OBJ)
	$(CXX) $(CXXFLAGS) $(OBJ) -o $@ $(LDFLAGS)

$(SRC_O0:.cc=.o): $(SRC_O0)
	$(CXX) $(CXXFLAGS) -O0 -c $< -o $@

%.o: %.cc
	$(CXX) $(CXXFLAGS) -O3 -c $< -o $@

clean:
	rm -f $(OBJ) $(EXE)
