# MLP in C

A **Multi-Layer Perceptron** neural network written from scratch in C,
without any machine learning library,
trained to recognize handwritten digits from the **MNIST** dataset.

> The code was written 100% by humans, without AI.

Since it is pure C, every function, memory management structures (vectors and files),
classes (structs and related functions, since there are no classes in C)
were implemented from scratch. A class was created

A good example is the `Vector` class, which was created to
make dynamic memory allocation easier for any kind of
structured data.

## What was implemented

- **Configurable MLP**: layers, sizes, learning rate, epochs and weight initialization
- **Backpropagation** and gradient descent
- **Sigmoid activation function**, ready to accept others
- **IDX file reader**, the binary format of MNIST
- **Image visualization** in the terminal

## How to run

For normal use you can run via [nix](https://nixos.org) with flakes enabled.

```sh
nix run github:Thales3006/The-C-AI
```

For development, it requires `gcc` and `make`
(all provided in `nix develop`):

```sh
make
./mlp
```

The program trains the network, prints the loss of each epoch and, at the end,
shows an image from the dataset with the expected label and the network's output.

## Configuration

The network is assembled in `main.c`:

```c
MLP mlp = MLP_construct(
    28 * 28,        // input: image pixels
    (Layer[]){ ... }, // layers (size + activation)
    4,              // number of layers
    3,              // epochs
    0.1,            // learning rate
    random_init     // weight initialization
);
```
