CC := gcc
SOURCES := main.c IDXFile.c Image.c Vector.c MLP.c
TARGET_EXEC := mlp

all: build

build: $(TARGET_EXEC)

$(TARGET_EXEC): $(SOURCES)
	$(COMPILER) $(SOURCES) -o $(TARGET_EXEC)

clean:
	rm mlp

.PHONY: all clean
