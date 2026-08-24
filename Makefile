CC ?= gcc
CFLAGS ?= -O3 -march=native -std=c11 -Wall -Wextra -Wpedantic

MKLROOT ?= /opt/intel/oneapi/mkl/latest
MKL_CPPFLAGS := -I$(MKLROOT)/include
MKL_LDFLAGS := -L$(MKLROOT)/lib -Wl,-rpath,$(MKLROOT)/lib
MKL_LIBS := -lmkl_rt -lpthread -lm -ldl

AOCLROOT ?= $(AOCL_ROOT)
ifeq ($(strip $(AOCLROOT)),)
AOCLROOT := /opt/aocl/gcc/ST
endif
AOCL_CPPFLAGS ?= -I$(AOCLROOT)/include_LP64
AOCL_LDFLAGS ?= -L$(AOCLROOT)/lib_LP64 -Wl,-rpath,$(AOCLROOT)/lib_LP64
AOCL_LIBS ?= -Wl,--no-as-needed -lrng_amd -lamdsecrng -lamdlibm -lblis -Wl,--as-needed -lgfortran -lpthread -lm

OPENRNGROOT ?= $(OPENRNG_ROOT)
ifeq ($(strip $(OPENRNGROOT)),)
OPENRNGROOT := third_party/openrng
endif
OPENRNG_CPPFLAGS ?= -I$(OPENRNGROOT)/include
OPENRNG_LDFLAGS ?= -L$(OPENRNGROOT)/lib -L$(AOCLROOT)/lib -Wl,-rpath,'$$ORIGIN/../third_party/openrng/lib' -Wl,-rpath,$(AOCLROOT)/lib
OPENRNG_LIBS ?= -lopenrng -lalm -lm

PABLERIC_DIR := third_party/pableric
PABLERIC_CPPFLAGS := -I$(PABLERIC_DIR)
PABLERIC_LDFLAGS := -L$(PABLERIC_DIR) -Wl,-rpath,'$$ORIGIN/../third_party/pableric'
PABLERIC_LIBS := -lsobol

NAGROOT ?= /opt/NAG/nll6i311bl
NAG_CPPFLAGS ?= -I$(NAGROOT)/lp64/include
NAG_LDFLAGS ?= -L$(NAGROOT)/lp64/lib -Wl,-rpath,$(NAGROOT)/lp64/lib
NAG_LIBS ?= -lnag_nag -lstdc++ -lpthread -lm -ldl

.PHONY: all intel amd openrng openrng-coordinate scheduled pableric nag check clean gaussian-configure gaussian gaussian-check

all: intel amd openrng scheduled pableric

intel: bin/sobol_bench_intel

amd: bin/sobol_bench_amd

openrng: bin/sobol_bench_openrng

openrng-coordinate: bin/openrng_coordinate_bench

scheduled: bin/sobol_scheduled_bench

pableric: bin/sobol_bench_pableric

# NAG is proprietary and licence-managed, so keep it out of the default build.
nag: bin/sobol_bench_nag

GAUSSIAN_BUILD ?= benchmarks/gaussian/build

gaussian-configure:
	cmake -S benchmarks/gaussian -B $(GAUSSIAN_BUILD) -DCMAKE_BUILD_TYPE=Release -DMKL_ROOT=$(MKLROOT) -DOPENRNG_ROOT=$(OPENRNGROOT) -DAOCL_ROOT=$(AOCLROOT)

gaussian: gaussian-configure
	cmake --build $(GAUSSIAN_BUILD) -j

gaussian-check: gaussian
	ctest --test-dir $(GAUSSIAN_BUILD) --output-on-failure

bin/sobol_bench_intel: src/sobol_bench.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -DUSE_MKL $(MKL_CPPFLAGS) $< -o $@ $(MKL_LDFLAGS) $(MKL_LIBS)

bin/sobol_bench_amd: src/sobol_bench.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -DUSE_AOCL $(AOCL_CPPFLAGS) $< -o $@ $(AOCL_LDFLAGS) $(AOCL_LIBS)

bin/sobol_bench_openrng: src/sobol_bench.c $(OPENRNGROOT)/include/openrng.h $(OPENRNGROOT)/lib/libopenrng.so
	@mkdir -p bin
	$(CC) $(CFLAGS) -DUSE_OPENRNG $(OPENRNG_CPPFLAGS) $< -o $@ $(OPENRNG_LDFLAGS) $(OPENRNG_LIBS)

bin/openrng_coordinate_bench: src/openrng_coordinate_bench.cpp $(OPENRNGROOT)/include/openrng.h $(OPENRNGROOT)/lib/libopenrng.so
	@mkdir -p bin
	$(CXX) -O3 -march=native -std=c++20 -Wall -Wextra -Wpedantic $(OPENRNG_CPPFLAGS) $< -o $@ $(OPENRNG_LDFLAGS) $(OPENRNG_LIBS)

bin/sobol_scheduled_bench: src/sobol_scheduled_bench.cpp src/sobol_scheduled.cpp src/sobol_scheduled.hpp $(OPENRNGROOT)/include/openrng.h $(OPENRNGROOT)/lib/libopenrng.so
	@mkdir -p bin
	$(CXX) -O3 -mavx2 -std=c++20 -Wall -Wextra -Wpedantic $(OPENRNG_CPPFLAGS) src/sobol_scheduled_bench.cpp src/sobol_scheduled.cpp -o $@ $(OPENRNG_LDFLAGS) $(OPENRNG_LIBS)

bin/sobol_bench_pableric: src/sobol_bench.c $(PABLERIC_DIR)/sobol.h $(PABLERIC_DIR)/libsobol.so
	@mkdir -p bin
	$(CC) $(CFLAGS) -DUSE_PABLERIC $(PABLERIC_CPPFLAGS) $< -o $@ $(PABLERIC_LDFLAGS) $(PABLERIC_LIBS) -lm

bin/sobol_bench_nag: src/sobol_bench.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -DUSE_NAG $(NAG_CPPFLAGS) $< -o $@ $(NAG_LDFLAGS) $(NAG_LIBS)

check: all
	MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 ./bin/sobol_bench_intel --quick --trials 1
	OMP_NUM_THREADS=1 ./bin/sobol_bench_amd --quick --trials 1
	OMP_NUM_THREADS=1 ./bin/sobol_bench_openrng --quick --trials 1
	OMP_NUM_THREADS=1 ./bin/sobol_scheduled_bench --quick --trials 1 >/dev/null
	./bin/sobol_bench_pableric --quick --trials 1

clean:
	rm -f bin/sobol_bench_intel bin/sobol_bench_amd bin/sobol_bench_openrng bin/openrng_coordinate_bench bin/sobol_scheduled_bench bin/sobol_bench_pableric bin/sobol_bench_nag
