CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -fopenmp
TARGET    = phi

$(TARGET): src/main.cpp $(wildcard src/*.h)
	$(CXX) $(CXXFLAGS) src/main.cpp -o $(TARGET)

# Usage: ./phi N            (exact Phi(N), high part recovered from 3N^2/pi^2)
#        ./phi --rmod N     (Phi(N) mod 2^128 only)
#        ./phi --threads T N
#        ./phi N 6 U        (explicit middle bound U; default U = cbrt(N)^2/12)
clean:
	rm -f $(TARGET) $(TARGET).exe

.PHONY: clean
