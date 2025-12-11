# ECE 5545: Machine Learning Hardware and Systems

This repository contains the assignments and projects for the ECE 5545 course, focusing on the intersection of machine learning algorithms and hardware systems. The assignments cover topics from hardware benchmarking and TinyML to deep learning compilers and efficient primitive implementations.

## Assignments Overview

### [Assignment 0: Know Your Design Tools](./a0)
Introduction to the essential tools used throughout the course, including Google Colab and GitHub Classroom.
*   **Topics**: Google Colab, GitHub Classroom, Basic MNIST Training on GPU.

### [Assignment 1: Roofline Plots and Hardware Benchmarking](./a1)
Focuses on understanding computation and memory capabilities of various chips and benchmarking Deep Neural Networks (DNNs).
*   **Topics**: Roofline Analysis, FLOPs/s & Memory Bandwidth, DNN Performance Benchmarking (Latency, Throughput), Operational Intensity.

### [Assignment 2: Keyword Spotting with MicroControllers](./a2)
Training and deploying a Keyword Spotting model on an Arduino Nano 33 BLE using TinyML techniques.
*   **Topics**: Audio Preprocessing (MFCC, Spectrograms), Model Size Estimation, Model Training, Optimization (Quantization, Pruning), Deployment on Microcontrollers.

### [Assignment 3: Compiling DNNs with TVM](./a3)
Using Apache TVM to optimize deep learning primitives on different hardware targets.
*   **Topics**: TVM Compiler, Primitive Optimization (1D Conv, GEMM, Depthwise Conv), Hardware Targets (CPU, GPU, FPGA), Schedule Primitives.

### [Assignment 4: Implementations and Approximations of DNN Primitives](./a4)
Exploration of efficient algorithms for convolution and matrix multiplication, and their impact on accuracy and speed.
*   **Topics**: Alternative Convolutions (Winograd, FFT, im2col), Approximate Matrix Multiplication (SVD, LogMatMul), Numerical Precision Analysis, Low-Rank Approximation.
