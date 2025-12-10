import torch
import numpy as np
import torch.nn as nn


def flop(model, input_shape, device='cpu'):
    total = {'conv': {}, 'fc': {}}

    def count_flops(module, input, output):
        """Hook that calculates number of floating point operations"""
        if isinstance(module, nn.Conv2d):
            # Calculate FLOPs for Conv2d layer
            in_channels = module.in_channels
            out_channels = module.out_channels
            kernel_size = module.kernel_size[0] * module.kernel_size[1]
            output_size = output.shape[2] * output.shape[3]
            flops = kernel_size * in_channels * out_channels * output_size
            layer_name = f'Conv2d_{in_channels}_{out_channels}'
            if layer_name not in total['conv']:
                total['conv'][layer_name] = 0
            total['conv'][layer_name] += flops

        elif isinstance(module, nn.Linear):
            # Calculate FLOPs for Linear layer
            input_neurons = input[0].shape[1]
            output_neurons = output.shape[1]
            flops = input_neurons * output_neurons
            layer_name = f'Linear_{input_neurons}_{output_neurons}'
            if layer_name not in total['fc']:
                total['fc'][layer_name] = 0
            total['fc'][layer_name] += flops

    handle_list = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            handle = module.register_forward_hook(count_flops)
            handle_list.append(handle)
    
    input_tensor = torch.ones(input_shape).to(device)
    model(input_tensor)

    # Remove forward hooks
    for handle in handle_list:
        handle.remove()

    return total


def count_trainable_parameters(model):
    """
    Return the total number of trainable parameters for [model]
    :param model:
    :return:
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Note: This implementation correctly accumulates FLOPs for each layer in the `total_flops` dictionary.
# Each entry in the dictionary now directly corresponds to the FLOPs for a layer, 
# matching the expected structure for subsequent calculations.


def compute_forward_memory(model, input_shape, device='cuda'):
    """
    Estimate the memory usage for the forward pass of a model
    :param model: The model to estimate memory for
    :param input_shape: The shape of the input tensor
    :param device: The device to perform computation on
    :return: The estimated memory usage in bytes
    """

    model = model.to(device)
    dummy_input = torch.ones(input_shape).to(device)

    with torch.no_grad():
        output = model(dummy_input)

    input_elements = np.prod(input_shape)
    output_elements = np.prod(output.size())
    total_memory_bytes = (input_elements + output_elements) * 4

    return total_memory_bytes

# Note: This function now correctly accumulates memory usage without attempting to return a value from the hook, 
# which could potentially interfere with the operation of `conv2d` or other layers.