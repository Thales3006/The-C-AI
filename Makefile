CC := gcc
SOURCES := main.c IDXFile.c Image.c Vector.c MLP.c ActivationFunction.c
TARGET_EXEC := mlp

all: build

build: $(TARGET_EXEC)

$(TARGET_EXEC): $(SOURCES)
	$(CC) $(SOURCES) -lm -o $(TARGET_EXEC)

clean:
	rm mlp

.PHONY: all clean
