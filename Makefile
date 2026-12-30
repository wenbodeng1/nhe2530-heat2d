CC     = mpicc
CFLAGS = -Wall -Wextra -O2 -fopenmp
LDFLAGS = -lm

all: heat2d

heat2d: heat2d.c
	$(CC) $(CFLAGS) -o heat2d heat2d.c $(LDFLAGS)

clean:
	rm -f heat2d

.PHONY: all clean
