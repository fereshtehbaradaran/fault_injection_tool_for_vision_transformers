from struct import pack,unpack
import random
from math import prod
from pytorchfi import *


# Helper functions

def bitflip(x):
    """
    Flip a random bit in the binary representation of a given float number x.
    Assumes that the float is a 32-bit single-precision number.
    
    Parameters:
    x (float): The input float number
    
    Returns:
    float: The float number after flipping one bit
    """
    
    if x != x:  # Check for NaN
        return x
    
    if x in [float("inf"), float("-inf")]:  # Check for Infinity
        return x
    
    
    numberOfBits = 32
    pos = random.randint(0, numberOfBits - 1)
    
    fs = pack('f',x)  # Convert the float to its byte representation
    bval = list(unpack('BBBB',fs))
    [q,r] = divmod(pos,8) # Determine which byte and which bit within that byte to flip
    
    bval[q] ^= 1 << r # Flip the selected bit
    fs = pack('BBBB', *bval)
    fnew=unpack('f',fs)
    
    return fnew[0] 



def calculateNumberOfAllBits(model):
    """
    Calculate the total number of bits in a PyTorch model.
    Assumes each parameter is a 32-bit float.
    
    Parameters:
    model (torch.nn.Module): The input PyTorch model
    
    Returns:
    int: The total number of bits in the model
    """
    
    numberOfAllParams = 0
    
    for name, param in model.named_parameters():
        numberOfAllParams += prod(param.size())
    
    total_bits = numberOfAllParams * 32
    
    return total_bits
        


def random_weight_location(pfi, layer=-1):
    if layer == -1:
        layer = random.randint(0, 2)
        
    if layer == 0:
        pass
    elif layer == 1:
        pass
    else:
        pass


def random_weight_inj(pfi, corrupt_layer=-1):
    """
    Inject a single fault into a given PyTorch model at a random weight location.
    
    Parameters:
    pfi (PyTorchFi model): The model to corrupt.
    corrupt_layer (int): The index of the layer to corrupt. Default is -1, which means any layer.
    
    Returns:
    PyTorch faulty model: The corrupted model.
    """
    
    layer, k, c_in, kH, kW = random_weight_location(pfi, corrupt_layer)  ##TODO: must be changed
    
    origVal = pfi.get_original_value(layer, k, c_in, kH, kW)
    
    if not isinstance(origVal, float):
        raise TypeError("Expected a float for the original value.")
    
    faulty_val = bitflip(origVal)
    
    model = pfi.declare_weight_fi(
        layer_num=layer, k=k, dim1=c_in, dim2=kH, dim3=kW, value=faulty_val
    )
    
    return model


def random_weight_inj_BER (pfi, ber, corrupt_layer=-1):
    """
    Inject faults into a PyTorch model according to a specific Bit Error Rate (BER).
    
    Parameters:
    pfi (PyTorchFi model): The model to corrupt.
    ber (float): The Bit Error Rate, should be between 0 and 1.
    corrupt_layer (int): The index of the layer to corrupt. Default is -1, which means any layer.
    
    Returns:
    PyTorch faulty model: The corrupted model.
    """
    
    # Ensure BER is between 0 and 1
    if ber < 0 or ber > 1:
        raise ValueError("BER should be between 0 and 1.")
    
    allBits = calculateNumberOfAllBits(pfi.get_original_model())
    corruptedBits = int(allBits * ber)
    
    for i in range(corruptedBits):
        model = random_weight_inj(pfi, corrupt_layer)
        pfi.change_original_model(model)
        
    return pfi.get_corrupted_model()