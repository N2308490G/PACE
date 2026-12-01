CC ?= cc
CFLAGS ?= -O3

tools/ewr: tools/ewr.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c99 -D_POSIX_C_SOURCE=200809L $< $(LDFLAGS) $(LDLIBS) -o $@

.PHONY: clean
clean:
	$(RM) tools/ewr
